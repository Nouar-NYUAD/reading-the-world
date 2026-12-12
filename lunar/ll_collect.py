"""Offline LunarLander data: one npz per episode with frames (T+1, H, W, 3) uint8, states (T+1, 8), actions (T, 2),
rewards (T,). Behaviour mixture (by episode index k): expert with noise 0.1 (50%), 0.3 (20%), 0.6 (15%), 1.0 (15%).
--recolour: frames rendered in the episode's random colours (for evaluating readers in unseen colours).

python lunar/ll_collect.py --out data/lunar/train --seeds 0 1 2 ... [--seed0 4000000] [--recolour]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
L = importlib.import_module(os.environ.get("GAME", "ll_common"))   # ll_common | rc_common


def noise_for(k):
    u = (k * 0.6180339887) % 1.0                  # deterministic, well spread over episode indices
    return 0.1 if u < 0.5 else 0.3 if u < 0.7 else 0.6 if u < 0.85 else 1.0


def episode(seed, noise, recolour, max_dec=500):
    env = L.make_env()
    rng = np.random.default_rng(seed)
    s, _ = env.reset(seed=seed)
    cols = L.recolour_colours(seed) if recolour else None
    ex = L.Expert(env, rng, noise)
    F, S, A, R = [L.frame(env, cols)], [s], [], []
    done = False
    while not done and len(A) < max_dec:
        a = ex(s)
        s, r, done = L.step(env, a)
        F.append(L.frame(env, cols)); S.append(s); A.append(a); R.append(r)
    env.close()
    return np.asarray(F, np.uint8), np.asarray(S, np.float32), np.asarray(A, np.float32), np.asarray(R, np.float32)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--seed0", type=int, default=4_000_000)
    p.add_argument("--recolour", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for k in a.seeds:
        out = os.path.join(a.out, f"ep_{k:04d}.npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        F, S, A, R = episode(a.seed0 + k, noise_for(k), a.recolour)
        tmp = out + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, frames=F, states=S, actions=A, rewards=R, seed=a.seed0 + k, noise=noise_for(k))
        os.replace(tmp, out)
        print(f"ep {k}: noise {noise_for(k)}, {len(A)} decisions, return {R.sum():.1f}, {time.time() - t0:.0f}s", flush=True)
