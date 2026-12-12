"""One-step and multi-step accuracy of the planner's MLP world model per state variable, on held-out episodes.
python code/wm_check.py data/states_truerich_obst.npz 270 300   (train on episodes < 270, test 270..299)"""
import sys
import numpy as np
import common as C
import dynamics as Dy

path, ntr, nall = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
Zs, As, Rs = C.load_latents(path)
X, Y, _ = C.build_transitions(Zs, As, Rs, list(range(ntr)))
Xt, Yt, Et = C.build_transitions(Zs, As, Rs, list(range(ntr, nall)))
D = Zs[0].shape[1]
dyn = Dy.make_dynamics("mlp", X, Y)
P = np.asarray(dyn.predict(Xt), np.float64)
names = C.RICH_NAMES + ["reward"]
print("one-step R2 of the change (delta) and of the next state:")
for j, n in enumerate(names):
    yt, yp = Yt[:, j], P[:, j]
    r2d = 1 - ((yp - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    if j < D:
        s1 = Xt[:, j] + yt; s1p = Xt[:, j] + yp
        r2s = 1 - ((s1p - s1) ** 2).sum() / ((s1 - s1.mean()) ** 2).sum()
    else:
        r2s = np.nan
    print(f"  {n:10s} delta R2 {r2d:6.3f}   next-state R2 {r2s:6.3f}")
if D > 9:   # obstacle mode: error of obs_fwd / obs_lat at the steps where the next block changes (passing a block)
    jump = np.abs(Yt[:, 9]) > 10
    print(f"  passing-a-block steps: {jump.mean():.3f} of transitions; |err obs_fwd| there {np.abs(P[jump, 9] - Yt[jump, 9]).mean():.2f}"
          f" vs elsewhere {np.abs(P[~jump, 9] - Yt[~jump, 9]).mean():.2f}")
    hit = Yt[:, D] < -10
    print(f"  hit steps: {hit.mean():.4f}; predicted reward there {P[hit, D].mean():.2f} (true {Yt[hit, D].mean():.2f})")
