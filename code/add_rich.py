"""Rich true state (common.RICH_NAMES) for every frame of a collected dataset, from the stored car pose and the
track regenerated from the episode seed (CarRacing tracks are deterministic given the reset seed).
Writes data/states_truerich_<tag>.npz in the latents format (z, actions, rewards, n_act) and checks, for each
episode, that offset / heading / fwd_speed / on_grass agree with the stored true state.
Usage: python code/add_rich.py --rollouts data/rollouts_v2 --seed0 200000 --tag v2
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import common as C           # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rollouts", default="data/rollouts_v2")
    p.add_argument("--seed0", type=int, default=200000)
    p.add_argument("--tag", default="v2")
    p.add_argument("--domain_randomize", action="store_true")
    p.add_argument("--stored", action="store_true", help="use the rich states stored by collect.py (obstacle data)")
    a = p.parse_args()
    paths = sorted(glob.glob(os.path.join(a.rollouts, "ep_*.npz")))
    Z, A, R, maxdiff = [], [], [], 0.0
    idx = {n: C.STATE_NAMES.index(n) for n in C.STATE_NAMES}
    for pth in paths:
        ep = int(os.path.basename(pth)[3:7])
        if a.stored:
            d = np.load(pth)
            Z.append(d["rich"]); A.append(d["actions"]); R.append(d["rewards"])
            assert d["rich"].shape[1] == len(C.RICH_NAMES), "stored rich states: run with the same CR_OBST setting"
            continue
        env = C.make_env(domain_randomize=a.domain_randomize)
        env.reset(seed=int(a.seed0 + ep))
        u = env.unwrapped
        pts = np.array([[t[2], t[3]] for t in u.track]); betas = np.array([t[1] for t in u.track])
        env.close()
        d = np.load(pth); S = d["states"]
        rich = np.stack([C.rich_from_pose(pts, s[idx["x"]], s[idx["y"]], s[idx["angle"]], s[idx["vx"]], s[idx["vy"]],
                                          s[idx["yaw_rate"]], s[idx["on_grass"]], betas) for s in S])
        chk = np.abs(rich[:, [0, 1, 6, 8]] - S[:, [idx["offset"], idx["heading"], idx["fwd_speed"], idx["on_grass"]]])
        chk[:, 1] = np.abs((chk[:, 1] + np.pi) % (2 * np.pi) - np.pi)
        maxdiff = max(maxdiff, float(chk.max()))
        Z.append(rich); A.append(d["actions"]); R.append(d["rewards"])
    out = f"data/states_truerich_{a.tag}.npz"
    np.savez_compressed(out, z=np.concatenate(Z), actions=np.concatenate(A), rewards=np.concatenate(R),
                        n_act=np.array([len(x) for x in A]), paths=np.array(paths), names=np.array(C.RICH_NAMES))
    print(f"saved {out}: {len(paths)} episodes; max |rich - stored| on shared fields: {maxdiff:.2e}", flush=True)
