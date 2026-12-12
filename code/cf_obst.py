"""Counterfactual tests on CarRacing with obstacles (CR_OBST=1).

policy: sensitivity of a DAgger student to each of the 11 state variables: central difference of (steer, throttle) for
        +-0.5 std of one variable (in s_t and s_{t-1}), over held-out states (episodes 270-299 of the obstacle data,
        never used for training), only states with a block ahead (obs_fwd < VIEW).
flip:   closed-loop counterfactual "what if every block were on the other side of the road?": the student drives the
        same test tracks twice, the actual layout and the mirrored one (mpc_drive.py --flip_obst --log_state). For each
        block passed (in order along the track), the car's lateral offset when passing it; the counterfactual is
        answered correctly when the car passes on the other side of the road in the mirrored run.
python code/cf_obst.py policy --policy results/distill/ob_vlmnz_wmpriv/policy_it2.pt --out results/counterfactual/obst_policy_vlm.json
python code/cf_obst.py flip --runs results/counterfactual/obst/vlm --out results/counterfactual/obst_flip_vlm.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CR_OBST", "1")
import common as C  # noqa: E402

VIEW = 30.0


def policy(a):
    import torch
    import distill as Dl
    pol = Dl.Policy(a.policy, device="cpu")
    z = np.load(a.states)
    Z, n_act = z["z"], z["n_act"]
    starts = np.concatenate([[0], np.cumsum(n_act + 1)])
    S, SP = [], []
    for k in range(270, len(n_act)):
        e = Z[starts[k]:starts[k + 1]]
        S.append(e[1:]); SP.append(e[:-1])
    S, SP = np.concatenate(S).astype(np.float32), np.concatenate(SP).astype(np.float32)
    names = list(C.RICH_NAMES)
    keep = S[:, names.index("obs_fwd")] < VIEW - 1e-3
    S, SP = S[keep], SP[keep]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(S), min(a.n_states, len(S)), replace=False)
    S, SP = S[idx], SP[idx]
    sd = S.std(0) + 1e-6

    def act(s, sp):
        x = (np.concatenate([s, sp], 1) - pol.mu) / pol.sd
        with torch.no_grad():
            return Dl.squash(pol.net(torch.as_tensor(x, dtype=torch.float32))).numpy()     # (steer, throttle)

    signed, absd = [], []
    for j in range(len(names)):
        e = np.zeros(len(names), np.float32); e[j] = 0.5 * sd[j]
        d = act(S + e, SP + e) - act(S - e, SP - e)
        signed.append(d.mean(0)); absd.append(np.abs(d).mean(0))
        print(f"{names[j]:9s} signed {np.round(d.mean(0), 3)}  abs {np.round(np.abs(d).mean(0), 3)}")
    out = {"policy": a.policy, "n_states": int(len(S)), "vars": names, "actions": ["steer", "throttle"],
           "signed": np.round(signed, 4).tolist(), "abs": np.round(absd, 4).tolist()}
    # open-loop counterfactual do(block on the other side of the road): only the block's lateral position is changed
    # (mirrored about the road centre, in s_t and s_{t-1}); a block moved to the left should make the car steer more
    # to the right (CarRacing steer + = right), and vice versa. States with the block 3-20 units ahead.
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
    iF, iL, iO = names.index("obs_fwd"), names.index("obs_lat"), names.index("offset")

    def mirror(X):
        X = X.copy()
        car = -X[:, iO] * TRACK_WIDTH                     # car from the road centre, + = left
        X[:, iL] = -2 * car - X[:, iL]                    # block at -(car + lat) from the centre
        return X

    m = (S[:, iF] > 3) & (S[:, iF] < 20)
    blk = -S[m, iO] * TRACK_WIDTH + S[m, iL]
    d = act(mirror(S[m]), mirror(SP[m]))[:, 0] - act(S[m], SP[m])[:, 0]
    expect = np.sign(-2 * blk)                            # direction the block moved (+ = to the left)
    out["mirror"] = {"n": int(m.sum()), "steer_change_mean_abs": float(np.abs(d).mean()),
                     "right_direction": float(np.mean(np.sign(d) == expect)),
                     "steer_change_toward_free_side_mean": float(np.mean(d * expect))}
    print("mirror the block:", {k: round(v, 3) for k, v in out["mirror"].items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


def passes(log):
    """offsets of the car when passing each block, in order: the step before the next-block distance jumps up."""
    names = list(C.RICH_NAMES)
    iF, iL, iO = names.index("obs_fwd"), names.index("obs_lat"), names.index("offset")
    st = np.array([r["s_true"] for r in log])
    out = []
    for t in range(1, len(st)):
        if st[t, iF] > st[t - 1, iF] + 5 and st[t - 1, iF] < 8:       # block t-1 passed
            out.append(dict(offset=float(st[t - 1, iO]), lat=float(st[t - 1, iL]), fwd=float(st[t - 1, iF])))
    return out


def left_pos(p):
    """car and block lateral positions from the road centre, world units, + = left. offset is a fraction of
    TRACK_WIDTH with + = right (common.rich_from_pose); obs_lat is world units, + = left (obstacles.obstacle_feats)."""
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
    car = -p["offset"] * TRACK_WIDTH
    return car, car + p["lat"]


def on_free_side(p):
    car, blk = left_pos(p)
    return bool(np.sign(car) != np.sign(blk))


def flip(a):
    res = {"n_blocks": 0, "other_side": 0, "tracks": []}
    hits = {"fact": [], "flip": []}
    fs = {"fact": [], "flip": []}
    for f in sorted(glob.glob(f"{a.runs}_fact_s*.json")):
        g = f.replace("_fact_", "_flip_")
        if not os.path.exists(g):
            continue
        ef, eg = json.load(open(f))["episodes"][0], json.load(open(g))["episodes"][0]
        hits["fact"].append(ef.get("hits", -1)); hits["flip"].append(eg.get("hits", -1))
        pf, pg = passes(ef["log"]), passes(eg["log"])
        fs["fact"] += [on_free_side(p) for p in pf]
        fs["flip"] += [on_free_side(p) for p in pg]
        n = min(len(pf), len(pg))
        same = [np.sign(pf[i]["offset"]) != np.sign(pg[i]["offset"]) for i in range(n)]
        res["n_blocks"] += n; res["other_side"] += int(np.sum(same))
        res["tracks"].append(dict(file=os.path.basename(f), n=n, other_side=int(np.sum(same)),
                                  ret_fact=ef["ret"], ret_flip=eg["ret"], hits_fact=ef.get("hits"),
                                  hits_flip=eg.get("hits"),
                                  offsets_fact=[round(p["offset"], 3) for p in pf[:n]],
                                  offsets_flip=[round(p["offset"], 3) for p in pg[:n]]))
    res["frac_other_side"] = res["other_side"] / max(res["n_blocks"], 1)
    res["ret_fact"] = float(np.mean([t["ret_fact"] for t in res["tracks"]]))
    res["ret_flip"] = float(np.mean([t["ret_flip"] for t in res["tracks"]]))
    res["hits_fact"] = float(np.mean(hits["fact"])); res["hits_flip"] = float(np.mean(hits["flip"]))
    res["free_side_fact"], res["n_pass_fact"] = float(np.mean(fs["fact"])), len(fs["fact"])
    res["free_side_flip"], res["n_pass_flip"] = float(np.mean(fs["flip"])), len(fs["flip"])
    print(f"free side: actual layout {100 * res['free_side_fact']:.0f}% of {res['n_pass_fact']} blocks, "
          f"mirrored {100 * res['free_side_flip']:.0f}% of {res['n_pass_flip']}")
    print(f"{len(res['tracks'])} tracks, {res['n_blocks']} blocks: passes on the other side when mirrored "
          f"{100 * res['frac_other_side']:.0f}%; return {res['ret_fact']:.0f} -> {res['ret_flip']:.0f}; "
          f"blocks touched per lap {res['hits_fact']:.2f} -> {res['hits_flip']:.2f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["policy", "flip"])
    p.add_argument("--policy")
    p.add_argument("--states", default="data/states_truerich_obst.npz")
    p.add_argument("--n_states", type=int, default=3000)
    p.add_argument("--runs")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    policy(a) if a.mode == "policy" else flip(a)
