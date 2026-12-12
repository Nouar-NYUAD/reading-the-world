"""Screen frozen encoders (VLMs and baselines) as state extractors for CarRacing.

Frames: n_pairs consecutive pairs (t-1, t) sampled from the collected rollouts (96x96 frames + true
simulator states, see collect.py). Every encoder maps a frame to a feature vector; nothing is trained
on CarRacing except the VAE baseline and the linear read-out used for scoring.

Encoders
  pixels8      : 8x8x3 average-pooled RGB (64*3 numbers)                          [baseline]
  roadmask8    : hand-made grey-road colour threshold -> 8x8 road fraction        [hand-crafted baseline;
                 colour-based, so expected to break under domain randomisation]
  vae          : World Models ConvVAE posterior mean (models/vae.pt, 32-d)         [trained baseline]
  florence2-*  : Florence-2 <REFERRING_EXPRESSION_SEGMENTATION> "the road" -> polygon mask -> 8x8 grid
                 (prompts name no colours, so they stay valid on colour-randomised tracks)
  qwen3vl-*    : Qwen3-VL prompted for JSON numbers (offset, heading, curve, speed, on_grass) and,
                 from the same prompt, the last-layer hidden state of the final prompt token

Scores (results/vlm_screen/<encoder>.json)
  r2[target]   : 5-fold cross-validated R^2 of a ridge read-out from the features to each true quantity
                 (offset, heading, curv_ahead, fwd_speed, on_grass); alpha chosen inside each fold
  direct[...]  : for Qwen JSON fields only: Pearson r and MAE against the truth (no read-out at all)
  jitter_ratio : feature change between consecutive frames relative to the feature spread, divided by
                 the same ratio for the true state (1 = as smooth as the truth; >> 1 = noisy encoder)
  s_per_frame  : wall time per frame including pre/post-processing (batched); for Qwen this includes the
                 extra hidden-state forward pass, s_per_frame_json_only is the JSON generation alone
  direct MAE is in the truth units: meaningful for offset (half-widths) and heading (rad) only; for
  curve and speed the VLM scale differs from the simulator scale, so use the Pearson r there
  fail_rate    : fraction of frames whose output could not be parsed (NaN features)
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np

import common as C

def V_DTYPE(torch):
    """Qwen dtype: bf16 where supported (A100/H100), fp16 on older GPUs (V100), fp32 on CPU."""
    if C.DEVICE == "cpu" or not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def F_DTYPE(torch):
    """Florence-2 dtype: fp16 on GPU, fp32 on CPU."""
    return torch.float32 if (C.DEVICE == "cpu" or not torch.cuda.is_available()) else torch.float16


TARGETS = ["offset", "heading", "curv_ahead", "fwd_speed", "on_grass"]
TI = [C.STATE_NAMES.index(t) for t in TARGETS]
PRINT_KEYS = ("encoder", "dim", "s_per_frame", "fail_rate", "r2", "r2_nl", "r2_road", "r2_nl_road", "jitter_ratio")

QWEN_PROMPT = (
    "This is a top-down view from a 2D car racing game. The red car is at the bottom centre of the image, "
    "pointing up; the camera rotates with the car. The road is the smooth band of uniform colour; the area "
    "around it is grass. The black bar at the bottom "
    "shows indicators; the white vertical bar on its left is the speed.\n"
    "Answer ONLY with one JSON object, no other text:\n"
    '{"offset": <number, lateral position of the car on the road: 0 = centre, -1 = left edge, +1 = right edge, '
    'beyond 1 = off the road>, '
    '"heading_deg": <number, angle between the car direction and the road direction in degrees, positive if '
    'the car points to the left of the road>, '
    '"curve_deg": <number, how much the road ahead turns in degrees, positive = turns left, negative = turns '
    'right, 0 = straight>, '
    '"speed": <number between 0 and 1 read from the speed bar>, '
    '"on_grass": <true or false>}'
)
# Qualitative variant (encoder names qwen3vl-*-qual): categories are easier for small VLMs than measurements
# (the 2B model answered every frame with the same default numbers). Categories map to numbers with the
# sign conventions of the true state (offset > 0 = right of centre; heading > 0 = car points left of the
# road; curvature > 0 = road turns left).
QWEN_QUAL_PROMPT = (
    "This is a top-down view from a 2D car racing game. The red car is at the bottom centre of the image, "
    "pointing up; the camera rotates with the car. The road is the smooth band of uniform colour; the area "
    "around it is grass. The black bar at the bottom shows indicators; the white vertical bar on its left is "
    "the speed.\nLook carefully at the image and answer ONLY with one JSON object, no other text:\n"
    '{"offset": one of "off_left", "left", "centre", "right", "off_right" (where the car is across the road), '
    '"heading_deg": one of "left", "along", "right" (does the car point to the left of the road direction, '
    'along it, or to the right of it), '
    '"curve_deg": one of "left", "straight", "right" (where the road ahead of the car goes), '
    '"speed": one of "stopped", "slow", "medium", "fast" (length of the speed bar), '
    '"on_grass": true or false}'
)
QUAL_MAP = {"offset": {"off_left": -2.0, "left": -0.5, "centre": 0.0, "center": 0.0, "right": 0.5, "off_right": 2.0},
            "heading_deg": {"left": 1.0, "along": 0.0, "right": -1.0},
            "curve_deg": {"left": 1.0, "straight": 0.0, "right": -1.0},
            "speed": {"stopped": 0.0, "slow": 1 / 3, "medium": 2 / 3, "fast": 1.0}}
FLORENCE_TEXT = "the road"
QWEN_FIELDS = ["offset", "heading_deg", "curve_deg", "speed", "on_grass"]
QWEN_TRUTH = {"offset": "offset", "heading_deg": "heading", "curve_deg": "curv_ahead", "speed": "fwd_speed",
              "on_grass": "on_grass"}
QWEN_SCALE = {"heading_deg": np.pi / 180, "curve_deg": np.pi / 180}      # degrees -> radians for MAE


# ----------------------------------------------------------------------------- data
def sample_pairs(rollouts, n_pairs, seed, key="frames96"):
    """key = frames96 (96x96 observations) or frames_hi (400x600 renders, collect.py --hires)."""
    paths = sorted(glob.glob(os.path.join(rollouts, "ep_*.npz")))
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n_pairs / len(paths)))
    F, S, G = [], [], []                                 # F: (2n, H, W, 3) ordered [prev_0, cur_0, ...]
    for gi, pth in enumerate(rng.permutation(paths)):
        d = np.load(pth)
        f96, st = d[key], d["states"]
        ts = rng.choice(np.arange(1, len(f96)), size=min(per, len(f96) - 1), replace=False)
        for t in ts:
            F += [f96[t - 1], f96[t]]; S += [st[t - 1], st[t]]; G += [gi, gi]
        if len(F) >= 2 * n_pairs:
            break
    return np.asarray(F[:2 * n_pairs]), np.asarray(S[:2 * n_pairs]), np.asarray(G[:2 * n_pairs])


def upscale(frame, size):
    """size > 0: square bicubic resize (96x96 observations); size <= 0: keep the frame as it is (hires renders)."""
    from PIL import Image
    img = Image.fromarray(frame)
    return img if size <= 0 else img.resize((size, size), Image.BICUBIC)


# ----------------------------------------------------------------------------- encoders
def enc_pixels8(F, _a):
    x = F.reshape(len(F), 8, 12, 8, 12, 3).mean((2, 4))
    return x.reshape(len(F), -1) / 255.0, {}


ROAD_RGB = np.array([102, 102, 102])                     # default CarRacing road colour (approx.)


def enc_roadmask8(F, _a):
    road = (np.abs(F.astype(int) - ROAD_RGB).max(-1) < 30).astype(float)       # (n, 96, 96)
    return road.reshape(len(F), 8, 12, 8, 12).mean((2, 4)).reshape(len(F), -1), {}


def enc_vae(F, a):
    import torch
    vae = C.build_vae().to(C.DEVICE)
    vae.load_state_dict(torch.load(a.vae, map_location=C.DEVICE)); vae.eval()
    f64 = np.stack([C.to_frame(f) for f in F])
    with torch.no_grad():
        z = np.concatenate([vae.encode(C.frames_to_tensor(f64[i:i + 256], C.DEVICE))[0].cpu().numpy()
                            for i in range(0, len(f64), 256)])
    return z, {}


def polygons_to_grid(polys, w, h, g=8):
    """Florence polygons (pixel coordinates of a w x h image) -> g x g grid of road fractions."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for inst in polys:
        for poly in inst:
            if len(poly) >= 6:
                dr.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=1)
    m = np.asarray(img, dtype=float)                     # (h, w)
    kh, kw = h // g, w // g
    return m[:kh * g, :kw * g].reshape(g, kh, g, kw).mean((1, 3)).reshape(-1)


def enc_florence(F, a, name):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    repo = {"florence2-base": "florence-community/Florence-2-base",
            "florence2-large": "florence-community/Florence-2-large"}[name]
    model = Florence2ForConditionalGeneration.from_pretrained(repo, dtype=F_DTYPE(torch)).to(C.DEVICE).eval()
    proc = AutoProcessor.from_pretrained(repo)
    task, size, out, fails, raw = "<REFERRING_EXPRESSION_SEGMENTATION>", a.size, [], 0, []
    t0 = time.time()                                     # inference time only (model already loaded)
    for i in range(0, len(F), a.batch):
        imgs = [upscale(f, size) for f in F[i:i + a.batch]]
        inp = proc(text=[task + FLORENCE_TEXT] * len(imgs), images=imgs, return_tensors="pt").to(
            C.DEVICE, F_DTYPE(torch))
        with torch.no_grad():
            ids = model.generate(**inp, max_new_tokens=1024, num_beams=1, do_sample=False)
        texts = proc.batch_decode(ids, skip_special_tokens=False)
        W, H = imgs[0].size
        for t in texts:
            try:
                res = proc.post_process_generation(t, task=task, image_size=(W, H))[task]
                out.append(polygons_to_grid(res["polygons"], W, H)); raw.append(len(res["polygons"]))
            except Exception:
                out.append(np.full(64, np.nan)); fails += 1; raw.append(-1)
    return np.asarray(out), dict(fails=fails, n_instances=raw, s_per_frame=(time.time() - t0) / len(F))


def parse_json(text, qual=False):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        # tolerant fallback for malformed objects (small models copy the option list into the object):
        # take the FIRST "key": value pair of every expected field
        d = {}
        for k, v in re.findall(r'"(\w+)"\s*:\s*("[^"]*"|true|false|-?\d+(?:\.\d+)?)', m.group(0)):
            if k in QWEN_FIELDS and k not in d:
                d[k] = v.strip('"') if v.startswith('"') else (v == "true" if v in ("true", "false") else float(v))
        if not d:
            return None
    vals = []
    for k in QWEN_FIELDS:
        v = d.get(k)
        if isinstance(v, bool):
            v = float(v)
        elif isinstance(v, str) and v.strip().lower() in ("true", "false"):
            v = float(v.strip().lower() == "true")
        elif qual and isinstance(v, str) and k in QUAL_MAP:
            v = QUAL_MAP[k].get(v.strip().lower().replace(" ", "_").replace("-", "_"), np.nan)
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            vals.append(np.nan)
    return vals


def enc_qwen(F, a, name):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    qual = name.endswith("-qual")
    prompt = QWEN_QUAL_PROMPT if qual else QWEN_PROMPT
    repo = {"qwen3vl-2b": "Qwen/Qwen3-VL-2B-Instruct", "qwen3vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
            "qwen3vl-8b": "Qwen/Qwen3-VL-8B-Instruct"}[name.replace("-qual", "")]
    model = Qwen3VLForConditionalGeneration.from_pretrained(repo, dtype=V_DTYPE(torch)).to(C.DEVICE).eval()
    proc = AutoProcessor.from_pretrained(repo)
    proc.tokenizer.padding_side = "left"                 # batched generation needs left padding
    J, Hs, texts_all, fails, t_gen = [], [], [], 0, 0.0
    t0 = time.time()                                     # inference time only (model already loaded)
    for i in range(0, len(F), a.batch):
        msgs = [[{"role": "user", "content": [{"type": "image", "image": upscale(f, a.size)},
                                              {"type": "text", "text": prompt}]}] for f in F[i:i + a.batch]]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt", padding=True).to(C.DEVICE)
        with torch.no_grad():
            hid = model(**inp, output_hidden_states=True).hidden_states[-1][:, -1, :]   # last prompt token
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tg = time.time()
            ids = model.generate(**inp, max_new_tokens=120, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_gen += time.time() - tg
        Hs.append(hid.float().cpu().numpy())
        texts = proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for t in texts:
            v = parse_json(t, qual)
            if v is None:
                v = [np.nan] * len(QWEN_FIELDS); fails += 1
            J.append(v); texts_all.append(t)
    return (np.asarray(J, float), np.concatenate(Hs)), dict(fails=fails, texts=texts_all[:20], all_texts=texts_all,
                                                           s_per_frame_json_only=t_gen / len(F),
                                                           s_per_frame=(time.time() - t0) / len(F))


# ----------------------------------------------------------------------------- scoring
def cv_r2(X, y, groups, k=5, method="ridge"):
    """5-fold CV R^2 of a ridge read-out, folds split BY EPISODE (consecutive frames of a pair are nearly
    identical, so a random split would leak); NaN feature entries imputed with the training-fold mean,
    plus one missing-indicator column per feature that has NaNs."""
    from sklearn.model_selection import GroupKFold
    X = np.asarray(X, float)
    miss = np.isnan(X)
    if miss.any():
        X = np.hstack([X, miss[:, miss.any(0)].astype(float)])
    if np.std(y) == 0 or len(np.unique(groups)) < k:
        return float("nan")                             # constant target / too few episodes: R^2 undefined
    pred = np.empty_like(y, dtype=float)
    for tr, te in GroupKFold(k).split(X, y, groups):
        mu = np.nanmean(X[tr], 0); mu = np.where(np.isfinite(mu), mu, 0.0)
        Xtr, Xte = np.where(np.isnan(X[tr]), mu, X[tr]), np.where(np.isnan(X[te]), mu, X[te])
        m, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        pred[te] = fit_predict((Xtr - m) / sd, y[tr], groups[tr], (Xte - m) / sd, method)
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fit_predict(Xtr, ytr, gtr, Xte, method):
    """ridge: alpha chosen by an INNER by-episode CV (sklearn RidgeCV uses leave-one-out, which leaks the
    near-identical frames of a pair and picks too little regularisation); hgb: gradient-boosted trees
    (nonlinear read-out, fixed small-data settings)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    if method == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=10, random_state=0).fit(Xtr, ytr).predict(Xte)
    alphas = np.logspace(-2, 5, 15)
    inner = GroupKFold(min(3, len(np.unique(gtr))))
    err = np.zeros(len(alphas))
    for itr, iva in inner.split(Xtr, ytr, gtr):
        for j, al in enumerate(alphas):
            err[j] += ((Ridge(alpha=al).fit(Xtr[itr], ytr[itr]).predict(Xtr[iva]) - ytr[iva]) ** 2).sum()
    return Ridge(alpha=alphas[int(np.argmin(err))]).fit(Xtr, ytr).predict(Xte)


def jitter(X):
    """Median over feature dims of mean |x_t - x_{t-1}| / std(x), on the (prev, cur) pairs."""
    X = np.asarray(X, float)
    d = np.nanmean(np.abs(X[1::2] - X[0::2]), 0)
    s = np.nanstd(X, 0)
    ok = s > 1e-8
    return float(np.nanmedian(d[ok] / s[ok])) if ok.any() else float("nan")


def score(name, X, S, G, secs, info):
    road = S[:, C.STATE_NAMES.index("on_grass")] == 0
    r = dict(encoder=name, dim=int(X.shape[1]), s_per_frame=secs,
             fail_rate=float(np.isnan(X).any(1).mean()),
             r2={t: cv_r2(X, S[:, i], G) for t, i in zip(TARGETS, TI)},                 # linear read-out
             r2_nl={t: cv_r2(X, S[:, i], G, method="hgb") for t, i in zip(TARGETS, TI)},  # nonlinear
             # on-road frames only (where precise readings matter for control); on_grass is constant there
             r2_road={t: cv_r2(X[road], S[road, i], G[road]) for t, i in zip(TARGETS, TI) if t != "on_grass"},
             r2_nl_road={t: cv_r2(X[road], S[road, i], G[road], method="hgb")
                         for t, i in zip(TARGETS, TI) if t != "on_grass"},
             jitter_ratio=jitter(X) / jitter(S[:, TI]))
    r.update({k: v for k, v in info.items() if k not in ("texts", "all_texts")})
    if "texts" in info:
        r["example_outputs"] = info["texts"]
    return r


def direct_scores(J, S):
    out = {}
    for j, f in enumerate(QWEN_FIELDS):
        truth = S[:, C.STATE_NAMES.index(QWEN_TRUTH[f])]
        v = J[:, j] * QWEN_SCALE.get(f, 1.0)
        ok = np.isfinite(v)
        if ok.sum() < 3 or np.std(v[ok]) == 0:
            out[f] = dict(pearson=float("nan"), mae=float("nan"), n=int(ok.sum())); continue
        out[f] = dict(pearson=float(np.corrcoef(v[ok], truth[ok])[0, 1]),
                      mae=float(np.abs(v[ok] - truth[ok]).mean()), n=int(ok.sum()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rollouts", default="data/rollouts")
    p.add_argument("--n_pairs", type=int, default=250)
    p.add_argument("--encoders", nargs="+",
                   default=["pixels8", "roadmask8", "vae", "florence2-base", "florence2-large", "qwen3vl-2b",
                            "qwen3vl-4b", "qwen3vl-8b"])
    p.add_argument("--vae", default="models/vae.pt")
    p.add_argument("--size", type=int, default=384, help="VLM input size (frames are upscaled from 96)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/vlm_screen")
    p.add_argument("--hires", action="store_true",
                   help="use the 400x600 renders (frames_hi, collect.py --hires) at native size; VLM encoders only")
    a = p.parse_args()
    if a.hires:
        a.size = 0                                       # no resize
    os.makedirs(a.out, exist_ok=True)
    F, S, G = sample_pairs(a.rollouts, a.n_pairs, a.seed, "frames_hi" if a.hires else "frames96")
    np.savez_compressed(os.path.join(a.out, "frames.npz"), frames=F, states=S, groups=G)
    print(f"{len(F)} frames {F.shape[1:]} ({a.n_pairs} pairs), on grass "
          f"{S[:, C.STATE_NAMES.index('on_grass')].mean():.2f}", flush=True)
    for name in a.encoders:
        if a.hires and name in ("pixels8", "roadmask8", "vae"):
            print(json.dumps(dict(encoder=name, error="96x96-only encoder skipped with --hires")), flush=True)
            continue
        try:
            t0 = time.time()
            if name.startswith("florence2"):
                X, info = enc_florence(F, a, name)
            elif name.startswith("qwen3vl"):
                (J, H), info = enc_qwen(F, a, name)
            else:
                X, info = {"pixels8": enc_pixels8, "roadmask8": enc_roadmask8, "vae": enc_vae}[name](F, a)
            secs = info.pop("s_per_frame", (time.time() - t0) / len(F))
            if name.startswith("qwen3vl"):
                for sub, Xs in (("json", J), ("hidden", H)):
                    r = score(f"{name}-{sub}", Xs, S, G, secs, info)
                    if sub == "json":
                        r["direct"] = direct_scores(J, S)
                    json.dump(r, open(os.path.join(a.out, f"{name}-{sub}.json"), "w"), indent=1)
                    print(json.dumps({k: r[k] for k in PRINT_KEYS}), flush=True)
                np.savez_compressed(os.path.join(a.out, f"{name}_features.npz"), json=J, hidden=H,
                                    texts=np.array(info.get("all_texts", [])))   # raw answers, for re-parsing
            else:
                r = score(name, X, S, G, secs, info)
                json.dump(r, open(os.path.join(a.out, f"{name}.json"), "w"), indent=1)
                np.savez_compressed(os.path.join(a.out, f"{name}_features.npz"), X=X)
                print(json.dumps({k: r[k] for k in PRINT_KEYS}), flush=True)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print(json.dumps(dict(encoder=name, error=repr(ex)[:400])), flush=True)
