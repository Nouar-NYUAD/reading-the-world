"""Fine-tuned state readers for LunarLander: frames side by side -> 8 state variables (ll_common.STATE_NAMES).
v1: (previous | current frame). v2 (--nf 3 --gap 2): frames t-4, t-2, t (decisions), so motion over 8 physics steps is
visible (v1 could not read velocities: vx R2 .74, angvel .31, and the planner needs them, see results/lunar/diag).
VLM: Qwen3-VL-2B + LoRA (text and vision attention) + regression head (code/vlm_finetune.VLMReader with a LunarLander
prompt and a non-square image). CNN: from scratch, 6-channel input (both frames), same head size, same data / loss.
Training uses the standard colours only; --p_rc applies region-wise recolouring to a fraction of training pairs.

python lunar/ll_reader.py --arch vlm --data data/lunar/train --val_rc data/lunar/val_rc --out results/lunar/readers/vlm
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import importlib
L = importlib.import_module(os.environ.get("GAME", "ll_common"))   # ll_common | rc_common

PROMPT = ("A lunar lander game. Left: the previous frame, right: the current frame. Where is the lander, how fast "
          "does it move, how is it tilted and do its legs touch the ground?")
PROMPT_K = ("A lunar lander game. {k} frames from left (oldest) to right (current), equally spaced in time. Where is the "
            "lander, how fast does it move and turn, how is it tilted and do its legs touch the ground?")
QWEN = "Qwen/Qwen3-VL-2B-Instruct"
FRAME_W = 288                        # VLM pixels per frame panel (v1: pair -> 576 x 192)


def history_index(T, nf, gap):
    """(T, nf) frame indices: for frame t the frames t - (nf-1)*gap, ..., t - gap, t (clipped at 0)."""
    t = np.arange(T)[:, None]
    return np.maximum(t - gap * np.arange(nf - 1, -1, -1)[None], 0)


def load_dir(d, n=None, nf=2, gap=1):
    """all frames F (N_frames, H, W, 3), stack index I (N, nf) into F, states Y (N, 8), episode id E (N,).
    d: one directory or several, comma-separated (episode ids continue across directories)."""
    paths = []
    for dd in d.split(","):
        paths += sorted(glob.glob(os.path.join(dd, "ep_[0-9][0-9][0-9][0-9].npz")))[:n]
    F, I, Y, E, off = [], [], [], [], 0
    for k, p in enumerate(paths):
        z = np.load(p)
        f, s = z["frames"], z["states"]
        F.append(f); I.append(off + history_index(len(f), nf, gap)); Y.append(s); E.append(np.full(len(s), k))
        off += len(f)
    return np.concatenate(F), np.concatenate(I), np.concatenate(Y).astype(np.float64), np.concatenate(E)


def stacks(F, I):
    """frames side by side: (B, H, nf*W, 3)"""
    return np.concatenate([F[I[:, j]] for j in range(I.shape[1])], 2)


def recolour_pairs(P, rng):
    out = P.copy()
    for i in range(len(P)):
        cols = L.recolour_colours(int(rng.integers(1 << 30)))
        out[i] = L.recolour(P[i], cols)
    return out


def r2(pred, y):
    out = []
    for j in range(y.shape[1]):
        ss = ((y[:, j] - y[:, j].mean()) ** 2).sum()
        out.append(float(1 - ((pred[:, j] - y[:, j]) ** 2).sum() / ss) if ss > 1e-9 * len(y) else float("nan"))
    return out


class VLM:
    def __init__(self, dev, train=True, lora_scope="all", nf=2, repo=QWEN):
        self.nf = nf
        pw, ph = getattr(L, "VLM_PANEL", (FRAME_W, 192))           # per-frame panel size of the game
        self.img = (pw * nf, ph)
        self.prompt = PROMPT if nf == 2 else getattr(L, "PROMPT_K", PROMPT_K).format(k=nf)
        import vlm_finetune as VF
        # Gemma 4: 140 soft tokens for the multi-frame panel (Qwen3-VL gives it ~150 tokens at 32 px per token)
        self.m = VF.VLMReader(repo, 224, dev, train=train, n_out=len(L.STATE_NAMES), lora_scope=lora_scope,
                              soft_tokens=140 if nf > 1 else 70)
        self.m.inputs = self.inputs
        self.torch = self.m.torch

    def inputs(self, pairs):
        from PIL import Image
        imgs = [Image.fromarray(f).resize(self.img, Image.BICUBIC) for f in pairs]
        msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": self.prompt}]}]
                for im in imgs]
        return self.m.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt", padding=True).to(self.m.dev)

    def forward(self, pairs):
        return self.m.forward(pairs)

    def params(self, lr, lr_head):
        return [{"params": [p for p in self.m.model.parameters() if p.requires_grad], "lr": lr},
                {"params": self.m.head.parameters(), "lr": lr_head}]

    def train_mode(self, on):
        self.m.model.train(on); self.m.head.train(on)

    def save(self, d):
        self.m.model.save_pretrained(os.path.join(d, "adapter"))
        self.torch.save(self.m.head.state_dict(), os.path.join(d, "head.pt"))

    def load(self, d):
        from peft import PeftModel
        self.m.model = PeftModel.from_pretrained(self.m.model, os.path.join(d, "adapter")).eval()
        self.m.head.load_state_dict(self.torch.load(os.path.join(d, "head.pt"), map_location=self.m.dev))


class CNN:
    def __init__(self, dev, nf=2, **_):
        import torch
        import torch.nn as nn
        self.torch, self.dev, self.nf = torch, dev, nf
        self.net = nn.Sequential(
            nn.Conv2d(3 * nf, 32, 4, 2), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 128, 4, 2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(), nn.Linear(1536, 256),
            nn.SiLU(), nn.Linear(256, len(L.STATE_NAMES))).to(dev)

    def forward(self, pairs):
        x = self.torch.as_tensor(np.asarray(pairs), device=self.dev).float() / 255.0      # (B, H, nf*W, 3)
        x = self.torch.cat([x[:, :, j * L.W:(j + 1) * L.W] for j in range(self.nf)], -1).permute(0, 3, 1, 2)  # (B, 3nf, H, W)
        return self.net(x)

    def params(self, lr, lr_head):
        return [{"params": self.net.parameters(), "lr": lr}]

    def train_mode(self, on):
        self.net.train(on)

    def save(self, d):
        self.torch.save(self.net.state_dict(), os.path.join(d, "cnn.pt"))

    def load(self, d):
        self.net.load_state_dict(self.torch.load(os.path.join(d, "cnn.pt"), map_location=self.dev)); self.net.eval()


class DINO:
    """DINOv2-base + LoRA + head (code/dino_reader.py): the frames side by side at the VLM's panel size."""
    def __init__(self, dev, nf=2, train=True, **_):
        import dino_reader as DR
        pw, ph = getattr(L, "VLM_PANEL", (FRAME_W, 192))
        self.m = DR.DINOReader(dev, len(L.STATE_NAMES), size=(pw * nf, ph), train=train)
        self.torch, self.nf = self.m.torch, nf

    def forward(self, pairs):
        return self.m.forward(pairs)

    def params(self, lr, lr_head):
        return self.m.params(lr, lr_head)

    def train_mode(self, on):
        self.m.train_mode(on)

    def save(self, d):
        self.m.save(d)

    def load(self, d):
        self.m.load(d)


def make_model(arch, dev, train=True, lora_scope="all", nf=2, repo=QWEN):
    if arch == "vlm":
        return VLM(dev, train=train, lora_scope=lora_scope, nf=nf, repo=repo)
    if arch == "dino":
        return DINO(dev, nf=nf, train=train)
    if arch == "resnet":
        from resnet_reader import ResNetReader
        return ResNetReader(dev,len(L.STATE_NAMES),nf=nf,train=train)
    return CNN(dev, nf=nf)


def predict(model, F, I, batch=64):
    out = []
    with model.torch.no_grad():
        for i in range(0, len(I), batch):
            out.append(model.forward(stacks(F, I[i:i + batch])).float().cpu().numpy())
    return np.concatenate(out)


class Reader:
    """Test-time reader: reset(first_frame), then step(frame) -> state (8,) from the frame history (as in training:
    frames t - (nf-1)*gap, ..., t, the first frame repeated at the start of an episode)."""
    def __init__(self, d, dev=None):
        import torch
        dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = json.load(open(os.path.join(d, "reader.json")))
        self.nf, self.gap = cfg.get("nf", 2), cfg.get("gap", 1)
        self.model = make_model(cfg["arch"], dev, train=False, nf=self.nf, repo=cfg.get("repo", QWEN))
        self.model.load(d)
        nz = np.load(os.path.join(d, "norm.npz")); self.mu, self.sd = nz["mu"], nz["sd"]
        self.hist = []

    def reset(self, f):
        self.hist = [f]

    def step(self, f):
        self.hist.append(f)
        self.hist = self.hist[-((self.nf - 1) * self.gap + 1):]
        H = np.asarray(self.hist)
        idx = history_index((self.nf - 1) * self.gap + 1, self.nf, self.gap)[-1] - ((self.nf - 1) * self.gap + 1 - len(H))
        x = np.concatenate([H[max(i, 0)] for i in idx], 1)[None]
        with self.model.torch.no_grad():
            y = self.model.forward(x).float().cpu().numpy()[0]
        return (y * self.sd + self.mu).astype(np.float32)


def main(a):
    import torch
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    F, I, Y, E = load_dir(a.data, nf=a.nf, gap=a.gap)
    n_first = len(glob.glob(os.path.join(a.data.split(",")[0], "ep_[0-9][0-9][0-9][0-9].npz")))
    va = (E >= n_first - a.n_val_eps) & (E < n_first)          # last episodes of the FIRST directory held out
    Itr, Ytr, Iva, Yva = I[~va], Y[~va], I[va], Y[va]
    mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-6
    np.savez(os.path.join(a.out, "norm.npz"), mu=mu, sd=sd, names=np.array(L.STATE_NAMES))
    json.dump({"arch": a.arch, "lora_scope": a.lora_scope, "p_rc": a.p_rc, "nf": a.nf, "gap": a.gap, "data": a.data,
               "repo": a.repo, "aug": a.aug or None, "aug_frac": a.aug_frac if a.aug else None,
               "lr": a.lr, "epochs": a.epochs, "batch": a.batch, "clip": a.clip},
              open(os.path.join(a.out, "reader.json"), "w"))
    model = make_model(a.arch, dev, lora_scope=a.lora_scope, nf=a.nf, repo=a.repo)
    opt = torch.optim.AdamW(model.params(a.lr, a.lr_head), weight_decay=0.0)
    T = torch.as_tensor((Ytr - mu) / sd, dtype=torch.float32, device=dev)
    rng = np.random.default_rng(a.seed)
    if a.aug:      # moved-scene augmentation (cf_reader.py collect on TRAINING episodes): the moved frame stacks and the
        za = np.load(a.aug)  # simulator's state of the moved scene (an object moved in every frame, velocities unchanged)
        AX, AT = za["FB"], torch.as_tensor((za["SB"] - mu) / sd, dtype=torch.float32, device=dev)
        print(f"moved-scene augmentation: {len(AX)} stacks from {a.aug}, {a.aug_frac:.2f} of every batch", flush=True)
    n_steps = a.epochs * (len(Itr) // a.batch)
    if a.max_steps:
        n_steps = min(n_steps, a.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=n_steps,
                                                pct_start=max(0.05, 3.0 / n_steps))   # >= 3 warm-up steps
    print(f"{a.arch}: {len(Itr)} train stacks, {len(Iva)} val stacks (nf {a.nf}, gap {a.gap}), {n_steps} steps", flush=True)
    model.train_mode(True)
    step, t0 = 0, time.time()
    while step < n_steps:
        for idx in np.array_split(rng.permutation(len(Itr)), len(Itr) // a.batch):
            if step >= n_steps:
                break
            x = stacks(F, Itr[idx])
            y = T[idx]
            if a.aug:
                k = int(round(a.aug_frac * len(x)))
                j = rng.integers(0, len(AX), k)
                x = x.copy(); x[:k] = AX[j]
                y = y.clone(); y[:k] = AT[j]
            if a.p_rc > 0:
                m = rng.random(len(x)) < a.p_rc
                if m.any():
                    x = x.copy(); x[m] = recolour_pairs(x[m], rng)
            out = model.forward(x).float()
            loss = torch.nn.functional.huber_loss(out, y, delta=1.0)
            opt.zero_grad(); loss.backward()
            if a.clip > 0:                # gradient-norm clipping (random-init sweep only; 0 = off, as in every other run)
                torch.nn.utils.clip_grad_norm_([q for g_ in opt.param_groups for q in g_["params"]], a.clip)
            opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                print(f"step {step}/{n_steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    model.train_mode(False)
    model.save(a.out)
    met = {}
    t1 = time.time()
    pv = predict(model, F, Iva) * sd + mu
    met["s_per_pair"] = (time.time() - t1) / len(Iva)
    met["val_r2"] = dict(zip(L.STATE_NAMES, r2(pv, Yva)))
    if a.val_rc:
        Fr, Ir, Yr, _ = load_dir(a.val_rc, nf=a.nf, gap=a.gap)
        met["rc_r2"] = dict(zip(L.STATE_NAMES, r2(predict(model, Fr, Ir) * sd + mu, Yr)))
    json.dump(met, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(met), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="vlm", choices=["vlm", "cnn", "dino", "resnet"])
    p.add_argument("--data", default="data/lunar/train")
    p.add_argument("--val_rc", default=None)
    p.add_argument("--n_val_eps", type=int, default=30)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    p.add_argument("--p_rc", type=float, default=0.5)
    p.add_argument("--lora_scope", default="all", choices=["all", "text"])
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--nf", type=int, default=2, help="frames per input")
    p.add_argument("--gap", type=int, default=1, help="decisions between the frames")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0, help="training seed; 0 = original runs")
    p.add_argument("--aug", default="", help="moved-scene augmentation pairs (cf_reader.py collect on training episodes)")
    p.add_argument("--aug_frac", type=float, default=0.25, help="share of every batch taken from the augmentation")
    p.add_argument("--repo", default=QWEN, help="VLM backbone (e.g. google/gemma-4-E2B-it)")
    main(p.parse_args())
