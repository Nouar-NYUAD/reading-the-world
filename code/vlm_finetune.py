"""Fine-tune a VLM (Qwen3-VL) as a STATE ENCODER for model-based control.

Input: a game frame (96x96 upscaled to --size) and a fixed short prompt. Output: the rich driving state
(common.RICH_NAMES: offset, heading, angles to the road 3/6/12/20 track points ahead, forward speed, yaw rate,
on grass) read by a small regression head from the last-layer hidden state of the final token.
Trained: LoRA adapters (text attention + vision attention) and the head; the base weights stay frozen.
Labels: the simulator's rich state (data collection only; at test time only the frame is used).
Baseline in the same script (--arch cnn): the World Models conv encoder + the same head, trained from scratch on the
same labels and frames; architecture, resolution and training budget also differ.

Data: frames96 of data/rollouts_v2 (standard colours only) with labels data/states_truerich_v2.npz; episodes
0..169 train, 170..199 validation. Optional extra evaluation set with unseen colours (--eval_dr: rollouts collected
with domain_randomize + their rich labels).
Outputs (out_dir): adapter/ + head.pt (vlm) or cnn.pt, norm.npz (target mean / std), metrics.json (R^2 per field on
validation and on the unseen-colour set).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import common as C           # noqa: E402

PROMPT = "Car racing game frame. Read the car's driving state."
TARGET_RE = r".*(self_attn\.(q_proj|k_proj|v_proj|o_proj)|attn\.qkv|attn\.proj)$"   # not the Conv3d patch embed
TARGET_RE_TEXT = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)$"                      # language model only (vision frozen)
# Gemma 4 (google/gemma-4-E2B-it): attention of the language model and of the vision encoder (not the audio tower)
GEMMA_RE = (r".*(language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
            r"|vision_tower\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear)$")
GEMMA_RE_TEXT = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"


def load_set(rollouts, labels):
    paths = sorted(glob.glob(os.path.join(rollouts, "ep_*.npz")))
    d = np.load(labels)
    n = d["n_act"]
    Z = np.split(d["z"], np.cumsum(n + 1)[:-1])
    assert len(Z) == len(paths), (len(Z), len(paths))
    F = [np.load(p)["frames96"] for p in paths]
    for f, z in zip(F, Z):
        assert len(f) == len(z), (len(f), len(z))
    return F, Z


ANG = [1, 2, 3, 4, 5]          # heading, ang3, ang6, ang12, ang20 (radians, wrap at +-pi)
LIN = [0, 6, 7, 8] + list(range(9, len(C.RICH_NAMES)))   # offset, fwd_speed, yaw_rate, on_grass (+ obs_fwd, obs_lat)


def n_out(mode):
    return len(C.RICH_NAMES) if mode == "raw" else len(LIN) + 2 * len(ANG)


def to_target(Z, mu, sd, mode):
    """rich state (N,9) -> network target. raw: z-scored. sincos: z-scored LIN fields, then sin and cos of the ANG fields."""
    if mode == "raw":
        return (Z - mu) / sd
    return np.concatenate([(Z[:, LIN] - mu[LIN]) / sd[LIN], np.sin(Z[:, ANG]), np.cos(Z[:, ANG])], 1)


def decode(Y, mu, sd, mode):
    """network output -> rich state (N,9); inverse of to_target (angles via atan2)."""
    if mode == "raw":
        return Y * sd + mu
    k = len(LIN); a = len(ANG)
    out = np.zeros((len(Y), len(C.RICH_NAMES)), dtype=np.float64)
    out[:, LIN] = Y[:, :k] * sd[LIN] + mu[LIN]
    out[:, ANG] = np.arctan2(Y[:, k:k + a], Y[:, k + a:k + 2 * a])
    return out


def on_road(Z):
    """frames where the geometry is observable and matters for driving: on the road, facing forward."""
    return (Z[:, 8] < 0.5) & (np.abs(Z[:, 1]) < np.pi / 2)


def r2(pred, y):
    """R^2 per column; NaN for a column that does not vary in y (e.g. on_grass on on-road frames)."""
    out = []
    for j in range(y.shape[1]):
        ss = ((y[:, j] - y[:, j].mean()) ** 2).sum()
        out.append(float(1 - ((pred[:, j] - y[:, j]) ** 2).sum() / ss) if ss > 1e-9 * max(len(y), 1) else float("nan"))
    return out


class VLMReader:
    """Qwen3-VL + LoRA + regression head. forward(frames uint8 (B,96,96,3)) -> (B, len(RICH_NAMES)) normalised."""
    def __init__(self, repo, size, dev, lora_r=16, train=True, n_out=len(C.RICH_NAMES), lora_scope="all", soft_tokens=70):
        import torch
        import torch.nn as nn
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch, self.size, self.dev = torch, size, dev
        dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
        forced = os.environ.get("CR_VLM_DTYPE")            # "bf16" / "fp32": override (e.g. bf16 on CPU = training precision)
        if forced:
            dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[forced]
        gemma = "gemma" in repo.lower()
        cls = AutoModelForImageTextToText if gemma else Qwen3VLForConditionalGeneration
        base = cls.from_pretrained(repo, dtype=dt).to(dev)
        self.proc = AutoProcessor.from_pretrained(repo)
        self.proc.tokenizer.padding_side = "left"
        if gemma:   # Gemma 4 default budget (280 soft tokens) upsamples a 224px frame to 2520 patches; 70 gives 64 image
            self.proc.image_processor.max_soft_tokens = soft_tokens  # tokens, as Qwen3-VL has for 224px (fits in memory)
        if train:
            tre = (GEMMA_RE if lora_scope == "all" else GEMMA_RE_TEXT) if gemma else \
                  (TARGET_RE if lora_scope == "all" else TARGET_RE_TEXT)
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules=tre)
            self.model = get_peft_model(base, cfg)
        else:
            self.model = base
        hid = base.config.text_config.hidden_size
        self.head = nn.Sequential(nn.Linear(hid, 256), nn.SiLU(), nn.Linear(256, n_out)).to(dev).float()
        self.dt = dt

    def inputs(self, frames):
        from PIL import Image
        imgs = [Image.fromarray(f).resize((self.size, self.size), Image.BICUBIC) for f in frames]
        msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
                for im in imgs]
        return self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt", padding=True).to(self.dev)

    def forward(self, frames):
        out = self.model(**self.inputs(frames), output_hidden_states=True)
        h = out.hidden_states[-1][:, -1, :].float()          # last token (left padding -> real last token)
        return self.head(h)


class CNNReader:
    """World Models conv encoder (from scratch) + the same head; input 64x64 frames (common.to_frame)."""
    def __init__(self, dev, n_out=len(C.RICH_NAMES)):
        import torch
        import torch.nn as nn
        self.torch, self.dev = torch, dev
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 128, 4, 2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 256), nn.SiLU(),
            nn.Linear(256, n_out)).to(dev)

    def forward(self, frames):
        f64 = np.stack([C.to_frame(f) for f in frames])
        return self.net(C.frames_to_tensor(f64, self.dev))


def predict(reader, F, batch):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(F), batch):
            out.append(reader.forward(F[i:i + batch]).float().cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="vlm", choices=["vlm", "cnn", "dino", "resnet"])
    p.add_argument("--repo", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--rollouts", default="data/rollouts_v2")
    p.add_argument("--labels", default="data/states_truerich_v2.npz")
    p.add_argument("--eval_dr", nargs=2, default=None, metavar=("ROLLOUTS", "LABELS"))
    p.add_argument("--extra", nargs=2, action="append", default=[], metavar=("ROLLOUTS", "LABELS"),
                   help="additional TRAINING episodes (all of them), e.g. data/rollouts_fast data/states_truerich_fast.npz")
    p.add_argument("--n_train_eps", type=int, default=170)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    p.add_argument("--sched", default="const", choices=["const", "onecycle"], help="learning-rate schedule")
    p.add_argument("--target", default="raw", choices=["raw", "sincos"])
    p.add_argument("--loss", default="mse", choices=["mse", "huber"])
    p.add_argument("--p_rc", type=float, default=0.0,
                   help="probability that a training frame is region-wise recoloured (make_recoloured.recolour; uses only "
                        "the factor structure of the randomisation, never a randomised frame)")
    p.add_argument("--w_grass", type=float, default=1.0,
                   help="loss weight of frames with the car on grass (label on_grass > 0.5); the reader must stay accurate "
                        "off the road so that the planner can steer back")
    p.add_argument("--lora_scope", default="all", choices=["all", "text"], help="text: vision encoder frozen")
    p.add_argument("--p_noise", type=float, default=0.0, help="probability of Gaussian pixel noise on a training frame")
    p.add_argument("--train_frac", type=float, default=1.0, help="fraction of the n_train_eps training episodes used")
    p.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    p.add_argument("--seed", type=int, default=0, help="training seed (init, batch order, augmentation); 0 = original runs")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = C.DEVICE
    os.makedirs(a.out, exist_ok=True)
    F, Z = load_set(a.rollouts, a.labels)
    ntr = max(1, int(round(a.train_frac * a.n_train_eps)))          # label-efficiency runs: first ntr training episodes
    Ftr, Ztr = np.concatenate(F[:ntr]), np.concatenate(Z[:ntr])
    for ro, la in a.extra:                                 # extra training episodes (validation stays the v2 episodes)
        Fx, Zx = load_set(ro, la)
        Ftr, Ztr = np.concatenate([Ftr] + Fx), np.concatenate([Ztr] + Zx)
        print(f"extra training set {ro}: {len(Fx)} episodes", flush=True)
    Fva, Zva = np.concatenate(F[a.n_train_eps:]), np.concatenate(Z[a.n_train_eps:])
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    np.savez(os.path.join(a.out, "norm.npz"), mu=mu, sd=sd, names=np.array(C.RICH_NAMES))
    json.dump(dict(arch=a.arch, repo=a.repo, size=a.size, target=a.target, p_rc=a.p_rc, lora_scope=a.lora_scope,
                   w_grass=a.w_grass, lr=a.lr, epochs=a.epochs, batch=a.batch, clip=a.clip, sched=a.sched),
              open(os.path.join(a.out, "reader.json"), "w"))
    print(f"train {len(Ftr)} frames, val {len(Fva)} frames, arch {a.arch}", flush=True)
    if a.arch == "vlm":
        rd = VLMReader(a.repo, a.size, dev, n_out=n_out(a.target), lora_scope=a.lora_scope)
        params = [{"params": [q for q in rd.model.parameters() if q.requires_grad], "lr": a.lr},
                  {"params": rd.head.parameters(), "lr": a.lr_head}]
        n_lora = sum(q.numel() for q in rd.model.parameters() if q.requires_grad)
        print(f"LoRA trainable params: {n_lora}", flush=True)
    elif a.arch == "dino":                      # DINOv2-base + LoRA, same recipe as the VLM (code/dino_reader.py)
        import dino_reader as DR
        rd = DR.DINOReader(dev, n_out(a.target), size=(a.size, a.size))
        params = rd.params(a.lr, a.lr_head)
        rd.train_mode(True)
    elif a.arch == "resnet":
        from resnet_reader import ResNetReader
        rd=ResNetReader(dev,n_out(a.target),size=a.size)
        params=rd.params(a.lr,a.lr_head)
        rd.train_mode(True)
    else:
        rd = CNNReader(dev, n_out=n_out(a.target))
        params = [{"params": rd.net.parameters(), "lr": a.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4)
    sched = None
    if a.sched == "onecycle":     # random-init sweep only (default "const": constant lr, as in every other run): warm-up
        n_tot = a.epochs * ((len(Ftr) + a.batch - 1) // a.batch)    # then cosine decay, as the games' reader trainer
        n_tot = min(n_tot, a.max_steps) if a.max_steps else n_tot
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=n_tot,
                                                    pct_start=max(0.05, 3.0 / n_tot))
    Yt = to_target(Ztr, mu, sd, a.target).astype(np.float32)
    import make_recoloured as MR
    rng_rc = np.random.default_rng(1 + 1000 * a.seed)                 # seed 0: the original stream (1)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        perm = np.random.permutation(len(Ftr))
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            fb = Ftr[b]
            if a.p_rc > 0:
                fb = fb.copy()
                for q in np.nonzero(rng_rc.random(len(b)) < a.p_rc)[0]:
                    fb[q] = MR.recolour(fb[q], rng_rc)
            if a.p_noise > 0:                               # pixel-noise augmentation: Gaussian noise, sd ~ U(0, 35)
                fb = fb.copy()
                for q in np.nonzero(rng_rc.random(len(b)) < a.p_noise)[0]:
                    fb[q] = np.clip(fb[q] + rng_rc.normal(0, rng_rc.uniform(0, 35), fb[q].shape), 0, 255).astype(np.uint8)
            pred = rd.forward(fb)
            yb = torch.as_tensor(Yt[b], device=dev, dtype=torch.float32)
            per = (torch.nn.functional.smooth_l1_loss(pred, yb, beta=1.0, reduction="none") if a.loss == "huber"
                   else (pred - yb) ** 2).mean(1)                       # per-frame loss
            w = torch.as_tensor(np.where(Ztr[b, 8] > 0.5, a.w_grass, 1.0), device=dev, dtype=torch.float32)
            loss = (w * per).sum() / w.sum()
            opt.zero_grad(); loss.backward()
            if a.clip > 0:                # gradient-norm clipping (random-init sweep only; 0 = off, as in every other run)
                torch.nn.utils.clip_grad_norm_([q for g_ in opt.param_groups for q in g_["params"]], a.clip)
            opt.step(); step += 1
            if sched is not None:
                sched.step()
            if step % 100 == 0:
                print(f"epoch {ep} step {step}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
    if a.arch == "vlm":
        rd.model.eval(); rd.model.save_pretrained(os.path.join(a.out, "adapter"))
        torch.save(rd.head.state_dict(), os.path.join(a.out, "head.pt"))
    elif a.arch in ("dino", "resnet"):
        rd.train_mode(False); rd.save(a.out)
    else:
        rd.net.eval(); torch.save(rd.net.state_dict(), os.path.join(a.out, "cnn.pt"))
    met = dict(arch=a.arch, steps=step, train_secs=time.time() - t0)
    pv = decode(predict(rd, Fva, a.batch), mu, sd, a.target)
    met["val_r2"] = dict(zip(C.RICH_NAMES, r2(pv, Zva)))
    m = on_road(Zva); met["val_onroad_frac"] = float(m.mean())
    met["val_onroad_r2"] = dict(zip(C.RICH_NAMES, r2(pv[m], Zva[m])))
    if a.eval_dr:
        Fd, Zd = load_set(*a.eval_dr)
        Fd, Zd = np.concatenate(Fd), np.concatenate(Zd)
        pdr = decode(predict(rd, Fd, a.batch), mu, sd, a.target)
        met["dr_r2"] = dict(zip(C.RICH_NAMES, r2(pdr, Zd)))
        m = on_road(Zd); met["dr_onroad_r2"] = dict(zip(C.RICH_NAMES, r2(pdr[m], Zd[m])))
    t1 = time.time(); predict(rd, Fva[:64], 1); met["s_per_frame_batch1"] = (time.time() - t1) / 64
    json.dump(met, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: (np.round(list(v.values()), 3).tolist() if isinstance(v, dict) else v) for k, v in met.items()}),
          flush=True)
