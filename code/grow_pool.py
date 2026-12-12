"""Append planner trajectories (mpc_drive --save_traj) to a world-model pool file (latents format).
python code/grow_pool.py data/states_truerich_obst.npz "results/grow_obst/it1/traj_*.npz" data/states_truerich_obst_it1.npz"""
import glob, sys
import numpy as np
src, pat, out = sys.argv[1:4]
d = np.load(src)
Z, A, R, N = [d["z"]], [d["actions"]], [d["rewards"]], list(d["n_act"])
paths = sorted(glob.glob(pat))
for p in paths:
    t = np.load(p)
    assert len(t["z"]) == len(t["actions"]) + 1 and t["z"].shape[1] == d["z"].shape[1]
    Z.append(t["z"]); A.append(t["actions"]); R.append(t["rewards"]); N.append(len(t["actions"]))
np.savez_compressed(out, z=np.concatenate(Z), actions=np.concatenate(A), rewards=np.concatenate(R), n_act=np.array(N),
                    names=d["names"] if "names" in d.files else np.array([]))
print(f"{out}: {len(d['n_act'])} + {len(paths)} episodes")
