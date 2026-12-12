"""Moved-scene training data for the CarRacing-with-obstacles readers (the CarRacing counterpart of lunar/cf_reader.py
collect --> ll_reader.py --aug): on TRAINING tracks (collect.py seeds 6,000,000 + k, k < 270; the reader's held-out
episodes are k >= 270, the what-if test uses test tracks 1,000,000 + 10..29) a centre-line pursuit driver drives and, at
every decision with a block ahead, the frame is rendered with every block mirrored to the other side of the road
(cf_reader_obst.mirrored: render only, physics untouched) and labelled with the simulator's rich state of that mirrored
scene. Saved in the reader's rollout format (one ep_XXXX.npz per track with frames96, labels npz with z and n_act), so
vlm_finetune.py takes it with --extra ROLLOUTS LABELS. --n_frames subsamples (fixed seed) to that many frames in total.
python code/obst_moved.py --tracks 0-269 --n_frames 24000 --workers 30 --out data/rollouts_obst_moved --labels data/states_obst_moved.npz
"""
import argparse
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CR_OBST", "1")
SEED0 = 6_000_000            # collect.py --seed0 of data/rollouts_obst


def one(k):
    import cf_reader_obst as R
    _, FB, _, SB = R.paired_frames(SEED0 + k, 237)
    if not FB:
        return k, np.zeros((0, 96, 96, 3), np.uint8), np.zeros((0, 0), np.float32)
    return k, np.asarray(FB, np.uint8), np.asarray(SB, np.float32)


def main(a):
    lo, hi = map(int, a.tracks.split("-"))
    assert hi < 270, "training tracks only (270-299 are the readers' held-out episodes)"
    with Pool(a.workers) as p:
        res = sorted(p.map(one, range(lo, hi + 1)), key=lambda r: r[0])
    n = sum(len(f) for _, f, _ in res)
    print(f"{len(res)} tracks, {n} mirrored frames with a block ahead", flush=True)
    ref = np.load(a.ref_labels)["z"]
    dims = [s.shape[1] for _, f, s in res if len(f)]
    assert dims and all(d == ref.shape[1] for d in dims), (dims[:3], ref.shape)
    keep = np.zeros(n, bool)
    keep[np.random.default_rng(0).choice(n, min(n, a.n_frames), replace=False)] = True
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    Z, NA, i, e = [], [], 0, 0
    for k, f, s in res:
        m = keep[i:i + len(f)]; i += len(f)
        if m.sum() < 2:
            continue
        np.savez_compressed(os.path.join(a.out, f"ep_{e:04d}.npz"), frames96=f[m], track=SEED0 + k)
        Z.append(s[m]); NA.append(int(m.sum()) - 1); e += 1
    np.savez(a.labels, z=np.concatenate(Z), n_act=np.asarray(NA))
    print(f"saved {e} episodes, {sum(NA) + e} frames -> {a.out}, {a.labels}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", default="0-269")
    p.add_argument("--n_frames", type=int, default=24000)
    p.add_argument("--workers", type=int, default=30)
    p.add_argument("--ref_labels", default="data/states_truerich_obst.npz")
    p.add_argument("--out", default="data/rollouts_obst_moved")
    p.add_argument("--labels", default="data/states_obst_moved.npz")
    main(p.parse_args())
