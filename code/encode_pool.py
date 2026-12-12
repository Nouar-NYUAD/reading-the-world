"""Encode the first n_eps collected episodes with one encoder -> data/states_<encoder>.npz.

Same format as data/latents.npz (keys z, actions, rewards, n_act, paths), so common.load_latents and
build_transitions work for every encoder. NaN entries (failed VLM parses) are replaced by the pool column
mean, and the number replaced is stored (n_nan).
"""
import argparse
import glob
import os
import time

import numpy as np

import encoders as E

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--rollouts", default="data/rollouts")
    p.add_argument("--n_eps", type=int, default=40)
    p.add_argument("--vae", default="models/vae.pt")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or f"data/states_{a.encoder}.npz"
    paths = sorted(glob.glob(os.path.join(a.rollouts, "ep_*.npz")))[: a.n_eps]
    enc = E.make_encoder(a.encoder, a.vae)
    Z, A, R, t0, nf = [], [], [], time.time(), 0
    for i, pth in enumerate(paths):
        d = np.load(pth)
        Z.append(enc.encode_batch(d["frames96"], d["states"])); A.append(d["actions"]); R.append(d["rewards"])
        nf += len(d["frames96"])
        if i % 10 == 0:
            print(f"{i + 1}/{len(paths)} episodes, {(time.time() - t0) / nf:.3f} s/frame", flush=True)
    Zc = np.concatenate(Z)
    bad = ~np.isfinite(Zc)
    col_mean = np.nanmean(np.where(bad, np.nan, Zc), 0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    Zc = np.where(bad, col_mean, Zc).astype(np.float32)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, z=Zc, actions=np.concatenate(A), rewards=np.concatenate(R),
                        n_act=np.array([len(x) for x in A]), paths=np.array(paths), n_nan=int(bad.sum()),
                        s_per_frame=(time.time() - t0) / nf)
    print(f"saved {out}: {Zc.shape}, NaN replaced {int(bad.sum())}, {(time.time() - t0) / nf:.3f} s/frame", flush=True)
