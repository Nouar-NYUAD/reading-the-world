"""Velocity fusion for a reader (GAME=bic_common | ll_common | rc_common): the reader reads positions almost exactly (R^2 ~0.99) but velocities
less well (0.63-0.78). fit: run the reader over the episodes it did NOT train on (the last n_val episodes of its training
directory, standard colours), and fit a ridge regression per velocity variable from the reader's outputs at decisions
t, t-1, t-2 (all variables: positions -> finite differences, velocities -> the reader's own estimate) to the true velocity.
Scored on the held-out recoloured episodes (data/<root>/val_rc) against the reader's own velocities.
apply (ll_plan --fuse <npz>): StateSource replaces the reader's velocities by the fitted combination.

python lunar/vel_fuse.py --reader results/bic/readers/vlm --out results/bic/readers/vlm/vel_fuse.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ll_reader as LR  # noqa: E402

L = LR.L
VEL = {"bic_common": [4, 5, 6, 7], "ll_common": [2, 3, 5], "rc_common": [6, 7]}   # the velocity variables


def features(P, E):
    """P (N, D) reader outputs in episode order, E (N,) episode ids -> (N, 3D + 1): outputs at t, t-1, t-2 (repeated at
    the start of an episode), and a constant."""
    out = []
    for e in np.unique(E):
        p = P[E == e]
        p1 = np.concatenate([p[:1], p[:-1]]); p2 = np.concatenate([p1[:1], p1[:-1]])
        out.append(np.concatenate([p, p1, p2, np.ones((len(p), 1))], 1))
    return np.concatenate(out)


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def main(a):
    rd = LR.Reader(a.reader)
    cfg = json.load(open(os.path.join(a.reader, "reader.json")))
    vel = VEL[os.environ.get("GAME", "ll_common")]
    first = cfg["data"].split(",")[0]
    n_first = len([f for f in os.listdir(first) if f.startswith("ep_")])
    F, I, Y, E = LR.load_dir(first, nf=rd.nf, gap=rd.gap)
    keep = E >= n_first - a.n_val                         # held out from the reader's training
    I, Y, E = I[keep], Y[keep], E[keep]
    P = LR.predict(rd.model, F, I) * rd.sd + rd.mu
    X = features(P, E)
    sx = X.std(0) + 1e-9; sx[-1] = 1.0
    W = []
    for v in vel:                                          # ridge on standardised features
        Xs = X / sx
        A = Xs.T @ Xs + a.ridge * len(Xs) * np.eye(Xs.shape[1]); A[-1, -1] -= a.ridge * len(Xs)
        W.append(np.linalg.solve(A, Xs.T @ Y[:, v]) / sx)
    W = np.asarray(W)                                      # (n_vel, 3D + 1)
    Fr, Ir, Yr, Er = LR.load_dir(a.val, nf=rd.nf, gap=rd.gap)
    Pr = LR.predict(rd.model, Fr, Ir) * rd.sd + rd.mu
    Xr = features(Pr, Er)
    met = {"fit_eps": int(a.n_val), "val": a.val,
           "reader_r2": dict(zip([L.STATE_NAMES[v] for v in vel], np.round(r2(Pr[:, vel], Yr[:, vel]), 4).tolist())),
           "fused_r2": dict(zip([L.STATE_NAMES[v] for v in vel], np.round(r2(Xr @ W.T, Yr[:, vel]), 4).tolist()))}
    print(json.dumps(met), flush=True)
    np.savez(a.out, W=W, vel=np.asarray(vel))
    json.dump(met, open(a.out.replace(".npz", ".json"), "w"), indent=1)


class Fuser:
    """test time: feed every reader output (in order; reset at episode start) -> the output with fused velocities."""
    def __init__(self, path):
        z = np.load(path); self.W, self.vel = z["W"], z["vel"]
        self.hist = []

    def reset(self):
        self.hist = []

    def __call__(self, p):
        self.hist = ([p] + self.hist)[:3]
        h = self.hist + [self.hist[-1]] * (3 - len(self.hist))
        x = np.concatenate([h[0], h[1], h[2], [1.0]])
        out = np.array(p, np.float32)
        out[self.vel] = self.W @ x
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reader", required=True)
    p.add_argument("--val", default=None, help="default data/<root>/val_rc")
    p.add_argument("--n_val", type=int, default=30)
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.val = a.val or "data/%s/val_rc" % {"ll_common": "lunar", "rc_common": "reacher", "bic_common": "bic"}[
        os.environ.get("GAME", "ll_common")]
    main(a)
