"""Ball-in-Cup offline data in two stages (the cluster has no CPU OpenGL; the expert is CPU-heavy, rendering needs a GPU):
  expert: CPU, no frames. Behaviour = simulator-CEM expert (bic_common.Expert) with AR(1) noise by episode index
          (as lunar/ll_collect.py: 0.1 / 0.3 / 0.6 / 1.0) -> <acts>/ep_k.npz (states, actions, rewards, seed, noise)
  render: GPU (MUJOCO_GL=egl). Replays the saved actions from the same reset seed, renders every frame (optionally in the
          episode's unseen colours), checks that the replayed states equal the saved ones, and writes the
          lunar/ll_collect.py format <out>/ep_k.npz (frames, states, actions, rewards, seed, noise).
python lunar/bic_data.py expert --acts data/bic/acts_train --seeds 0 1 ... [--seed0 4000000]
python lunar/bic_data.py render --acts data/bic/acts_train --out data/bic/train [--recolour]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bic_common as L
from ll_collect import noise_for


def expert(a):
    os.makedirs(a.acts, exist_ok=True)
    for k in a.seeds:
        out = os.path.join(a.acts, f"ep_{k:04d}.npz")
        if os.path.exists(out):
            continue
        t0, seed, noise = time.time(), a.seed0 + k, noise_for(k)
        env = L.make_env()
        s, _ = env.reset(seed=seed)
        ex = L.Expert(env, np.random.default_rng(seed), noise, P=10, n_cand=32, n_iter=2)
        S, A, R, done = [s], [], [], False
        while not done:
            act = ex(s)
            s, r, done = L.step(env, act)
            S.append(s); A.append(act); R.append(r)
        tmp = out + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, states=np.asarray(S, np.float32), actions=np.asarray(A, np.float32),
                            rewards=np.asarray(R, np.float32), seed=seed, noise=noise)
        os.replace(tmp, out)
        print(f"ep {k}: noise {noise}, {len(A)} decisions, return {sum(R):.0f}, caught {L.success(env, True)}, "
              f"{time.time() - t0:.0f}s", flush=True)


def render(a):
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.acts, "ep_*.npz"))):
        out = os.path.join(a.out, os.path.basename(f))
        if os.path.exists(out):
            continue
        z = np.load(f)
        seed = int(z["seed"])
        env = L.make_env()
        s, _ = env.reset(seed=seed)
        cols = L.recolour_colours(seed) if a.recolour else None
        F, S = [L.frame(env, cols)], [s]
        for act in z["actions"]:
            s, _, _ = L.step(env, act)
            F.append(L.frame(env, cols)); S.append(s)
        err = float(np.abs(np.asarray(S) - z["states"]).max())
        assert err < 1e-4, (f, err)
        tmp = out + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, frames=np.asarray(F, np.uint8), states=z["states"], actions=z["actions"],
                            rewards=z["rewards"], seed=seed, noise=z["noise"])
        os.replace(tmp, out)
        print(f"{os.path.basename(f)}: {len(F)} frames, replay error {err:.1e}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["expert", "render"])
    p.add_argument("--acts", required=True)
    p.add_argument("--out")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--seed0", type=int, default=4_000_000)
    p.add_argument("--recolour", action="store_true")
    a = p.parse_args()
    expert(a) if a.mode == "expert" else render(a)
