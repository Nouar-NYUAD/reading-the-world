"""State encoders for driving and for encoding the data pool (persistent: models load once).

Every encoder maps a 96x96x3 frame (and, for the 'true' encoder only, the simulator state) to a fixed-
length float vector s. NaN entries from a failed VLM parse are replaced by the previous valid value of
that entry (online) or by the pool column mean (offline, see encode_pool.py), so downstream models never
see NaN.

  vae        : World Models ConvVAE posterior mean, 32-d                      (trained on CarRacing)
  true       : simulator state [offset, heading, curv_ahead, fwd_speed, yaw_rate, steer, on_grass]  (upper bound)
  florence2-*: Florence-2 road segmentation -> 8x8 road-fraction grid, 64-d    (frozen, no training)
  qwen3vl-*  : Qwen3-VL prompted JSON [offset, heading_deg, curve_deg, speed, on_grass], 5-d (frozen)
"""
import json
import os

import numpy as np

import common as C
import vlm_screen as V
from vlm_screen import F_DTYPE, V_DTYPE

TRUE_COLS = ["offset", "heading", "curv_ahead", "fwd_speed", "yaw_rate", "steer", "on_grass"]
TRUE_IDX = [C.STATE_NAMES.index(c) for c in TRUE_COLS]


class Encoder:
    dim = None
    def encode_batch(self, frames96, states):           # (n,96,96,3), (n, len(STATE_NAMES)) -> (n, dim)
        raise NotImplementedError
    def encode(self, frame96, state):
        s = self.encode_batch(frame96[None], state[None])[0]
        if not hasattr(self, "_last"):
            # first frame of an episode: same fallback as the pool encoding (pool column mean, set by the
            # caller as .fallback), zeros if none was set
            self._last = np.asarray(getattr(self, "fallback", np.zeros(self.dim)), np.float32)
        s = np.where(np.isfinite(s), s, self._last).astype(np.float32)
        self._last = s
        return s
    def reset(self):
        if hasattr(self, "_last"):
            del self._last


class VAEEnc(Encoder):
    dim = C.Z_DIM
    def __init__(self, path="models/vae.pt"):
        import torch
        self.torch = torch
        self.vae = C.build_vae().to(C.DEVICE)
        self.vae.load_state_dict(torch.load(path, map_location=C.DEVICE)); self.vae.eval()
    def encode_batch(self, F, S):
        f64 = np.stack([C.to_frame(f) for f in F])
        with self.torch.no_grad():
            return np.concatenate([self.vae.encode(C.frames_to_tensor(f64[i:i + 256], C.DEVICE))[0].cpu().numpy()
                                   for i in range(0, len(f64), 256)]).astype(np.float32)


class TrueEnc(Encoder):
    dim = len(TRUE_COLS)
    def encode_batch(self, F, S):
        return np.asarray(S)[:, TRUE_IDX].astype(np.float32)


class TrueRichEnc(Encoder):
    """Rich simulator state (common.RICH_NAMES; upper bound / VLM training target). Needs the env (track geometry):
    mpc_drive.run_episode calls set_env after every reset. encode_batch is offline-only via add_rich.py."""
    dim = len(C.RICH_NAMES)
    def set_env(self, env):
        self.env = env
    def encode(self, frame96, state):
        return C.rich_state(self.env)
    def encode_batch(self, F, S):
        raise NotImplementedError("use add_rich.py for offline rich states")


class ReaderEnc(Encoder):
    """Fine-tuned state reader (vlm_finetune.py): frame -> rich driving state (common.RICH_NAMES, de-normalised).
    name 'vlmstate:<dir>' (Qwen3-VL + LoRA adapter + head) or 'cnnstate:<dir>' (CNN baseline)."""
    dim = len(C.RICH_NAMES)
    def __init__(self, name):
        import torch
        import vlm_finetune as VF
        kind, d = name.split(":", 1)
        nz = np.load(os.path.join(d, "norm.npz")); self.mu, self.sd = nz["mu"], nz["sd"]
        self.torch = torch
        cfg = json.load(open(os.path.join(d, "reader.json")))
        self.mode = cfg.get("target", "raw")
        if kind == "resnetstate":
            from resnet_reader import ResNetReader
            rd=ResNetReader(C.DEVICE,VF.n_out(self.mode),size=cfg["size"],train=False)
            rd.load(d)
        elif kind == "dinostate":                            # DINOv2 + LoRA reader (code/dino_reader.py)
            import dino_reader as DR
            rd = DR.DINOReader(C.DEVICE, VF.n_out(self.mode), size=(cfg["size"], cfg["size"]), train=False)
            rd.load(d)
        elif kind == "vlmstate":
            from peft import PeftModel
            rd = VF.VLMReader(cfg["repo"], cfg["size"], C.DEVICE, train=False, n_out=VF.n_out(self.mode))
            rd.model = PeftModel.from_pretrained(rd.model, os.path.join(d, "adapter")).to(C.DEVICE).eval()
            rd.head.load_state_dict(torch.load(os.path.join(d, "head.pt"), map_location=C.DEVICE)); rd.head.eval()
        else:
            rd = VF.CNNReader(C.DEVICE, n_out=VF.n_out(self.mode))
            rd.net.load_state_dict(torch.load(os.path.join(d, "cnn.pt"), map_location=C.DEVICE)); rd.net.eval()
        self.rd = rd
    def encode_batch(self, F, S, batch=32):
        import vlm_finetune as VF
        return VF.decode(VF.predict(self.rd, np.asarray(F), batch), self.mu, self.sd, self.mode).astype(np.float32)


class FlorenceEnc(Encoder):
    dim = 64
    def __init__(self, name, size=384):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        repo = {"florence2-base": "florence-community/Florence-2-base",
                "florence2-large": "florence-community/Florence-2-large"}[name]
        self.torch, self.size = torch, size
        self.model = Florence2ForConditionalGeneration.from_pretrained(repo, dtype=F_DTYPE(torch)).to(C.DEVICE).eval()
        self.proc = AutoProcessor.from_pretrained(repo)
        self.task = "<REFERRING_EXPRESSION_SEGMENTATION>"
    def encode_batch(self, F, S, batch=16):
        out = []
        for i in range(0, len(F), batch):
            imgs = [V.upscale(f, self.size) for f in F[i:i + batch]]
            inp = self.proc(text=[self.task + V.FLORENCE_TEXT] * len(imgs), images=imgs,
                            return_tensors="pt").to(C.DEVICE, F_DTYPE(self.torch))
            with self.torch.no_grad():
                ids = self.model.generate(**inp, max_new_tokens=1024, num_beams=1, do_sample=False)
            for t in self.proc.batch_decode(ids, skip_special_tokens=False):
                try:
                    res = self.proc.post_process_generation(t, task=self.task, image_size=(self.size, self.size))
                    out.append(V.polygons_to_grid(res[self.task]["polygons"], self.size, self.size))
                except Exception:
                    out.append(np.full(self.dim, np.nan))
        return np.asarray(out, np.float32)


class QwenEnc(Encoder):
    dim = len(V.QWEN_FIELDS)
    def __init__(self, name, size=384):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.qual = name.endswith("-qual")
        self.prompt = V.QWEN_QUAL_PROMPT if self.qual else V.QWEN_PROMPT
        repo = {"qwen3vl-2b": "Qwen/Qwen3-VL-2B-Instruct", "qwen3vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
                "qwen3vl-8b": "Qwen/Qwen3-VL-8B-Instruct"}[name.replace("-qual", "")]
        self.torch, self.size = torch, size
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(repo, dtype=V_DTYPE(torch)).to(C.DEVICE).eval()
        self.proc = AutoProcessor.from_pretrained(repo)
        self.proc.tokenizer.padding_side = "left"
    def encode_batch(self, F, S, batch=16):
        out = []
        for i in range(0, len(F), batch):
            msgs = [[{"role": "user", "content": [{"type": "image", "image": V.upscale(f, self.size)},
                                                  {"type": "text", "text": self.prompt}]}] for f in F[i:i + batch]]
            inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                return_tensors="pt", padding=True).to(C.DEVICE)
            with self.torch.no_grad():
                ids = self.model.generate(**inp, max_new_tokens=120, do_sample=False)
            for t in self.proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True):
                v = V.parse_json(t, self.qual)
                out.append(v if v is not None else [np.nan] * self.dim)
        return np.asarray(out, np.float32)


def make_encoder(name, vae_path="models/vae.pt"):
    if name == "vae":
        return VAEEnc(vae_path)
    if name == "vae_aug":                                # colour-canonicalising VAE (train_vae.py --augment)
        return VAEEnc("models/vae_aug.pt")
    if name == "vae_dr":                                 # region-wise recolouring VAE (train_vae.py --recoloured)
        return VAEEnc("models/vae_dr.pt")
    if name.startswith("vae:"):                          # any VAE checkpoint: vae:models/vae_v2.pt
        return VAEEnc(name[4:])
    if name == "true":
        return TrueEnc()
    if name == "truerich":
        return TrueRichEnc()
    if name.startswith(("vlmstate:", "cnnstate:", "dinostate:", "resnetstate:")):
        return ReaderEnc(name)
    if name.startswith("florence2"):
        return FlorenceEnc(name)
    if name.startswith("qwen3vl"):
        return QwenEnc(name)
    raise ValueError(name)
