"""Why does the obstacle planner leave the road? Reads results/diag_obst/*.json (mpc_drive --log_state)."""
import glob, json
import numpy as np
rows = []
for f in sorted(glob.glob("results/diag_obst/true_s*.json")):
    e = json.load(open(f))["episodes"][0]
    S = np.array([l["s_true"] for l in e["log"]]); R = np.array([l["r"] for l in e["log"]])
    A = np.array([l["a"] for l in e["log"]])
    g = S[:, 8] > 0.5
    # off-road episodes: first step of a run of >= 8 grass steps
    start = next((t for t in range(len(g) - 8) if g[t:t + 8].all()), None)
    info = dict(seed=e["seed"] % 1000, ret=round(e["ret"]), hits=e["hits"], prog=round(e["progress"], 2),
                grass=round(float(g.mean()), 2))
    if start is not None:
        w = S[max(0, start - 15):start + 1]
        info.update(off_at=start, min_obs_fwd_before=round(float(w[:, 9].min()), 1),
                    hit_before=bool((R[max(0, start - 15):start + 1] < -10).any()),
                    speed=round(float(S[start, 6]), 1), heading=round(float(S[start, 1]), 2),
                    offset_path=[round(float(x), 2) for x in S[max(0, start - 8):start + 1:2, 0]],
                    ang12=round(float(S[start, 4]), 2),
                    turned_back=bool((np.abs(S[start:, 1]) > 2.0).any()),
                    steer_mean_after=round(float(A[start:start + 20, 0].mean()), 2))
    rows.append(info)
for r in rows: print(r)
