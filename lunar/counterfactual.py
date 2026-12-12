"""Counterfactual tests of the interpretable state (GAME=ll_common | rc_common).

wm: interventional "what if" queries to the world model, checked against the simulator. From held-out episodes
    (data/<root>/val_rc: states, actions, reset seed), a moment t is replayed exactly in the simulator; one state
    variable is changed (do(.)) in the simulator AND in the world-model input; the recorded actions a_t..a_{t+H-1} are
    applied to both. True effect E_h = s^cf_h - s^f_h (simulator), predicted effect E^_h = s^^cf_h - s^^f_h (world model,
    open loop). Scores (state variables standardised by the data std): relative effect error |E^ - E| / |E| per horizon,
    against two references: no effect (E^ = 0, error 1) and the intervention only persisting (E^_h = E_0).
    Interventions: a shift of the whole history (position / target), or a push at time t (velocity; history unchanged).
policy: sensitivity of the DAgger student to each state variable: central difference of the action for +-0.5 std of one
    variable (in s_t and s_{t-1}), over held-out states -> mean signed and mean absolute change per action dimension.

python lunar/counterfactual.py wm --wm results/lunar/wm_mlp_v2.pt --out results/counterfactual/lunar_wm.json
python lunar/counterfactual.py policy --policy results/lunar/distill/vlm2_wmpriv/policy_it2.pt --out ...json
"""
import argparse
import glob
import importlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GAME = os.environ.get("GAME", "ll_common")
L = importlib.import_module(GAME)
import ll_plan as LP  # noqa: E402

ROOT = {"ll_common": "lunar", "rc_common": "reacher", "bic_common": "bic"}[GAME]


# ---------------------------------------------------------------- interventions (simulator + state), per game
def _ll(env, s, sp, kind):
    """LunarLander: gymnasium obs scaling x = (px - 10) / 10, vx = 0.2 * vel.x, vy = (20/3)/50 * vel.y."""
    u = env.unwrapped
    bodies = [u.lander] + list(u.legs)
    s2, sp2 = s.copy(), sp.copy()
    if kind == "x_shift":                      # the lander (and its history) 2 m to the right
        for b in bodies:
            b.position = (b.position[0] + 2.0, b.position[1]); b.awake = True
        s2[0] += 0.2; sp2[0] += 0.2
    elif kind == "vx_push":                    # push to the right at time t: +1.5 m/s
        for b in bodies:
            b.linearVelocity = (b.linearVelocity[0] + 1.5, b.linearVelocity[1]); b.awake = True
        s2[2] += 0.3
    elif kind == "vy_push":                    # push upwards at time t: +2.25 m/s
        for b in bodies:
            b.linearVelocity = (b.linearVelocity[0], b.linearVelocity[1] + 2.25); b.awake = True
        s2[3] += 0.3
    else:
        raise ValueError(kind)
    return s2, sp2


def _rc(env, s, sp, kind):
    """Reacher: qpos = (q1, q2, target x, target y); state = cos q, sin q, target, dq, fingertip - target."""
    import mujoco
    u = env.unwrapped
    s2, sp2 = s.copy(), sp.copy()
    if kind == "target_move":                  # the target 8 cm in +x (and in the history: the target never moves)
        u.data.qpos[2] += 0.08
        sp2[4] += 0.08; sp2[8] -= 0.08
    elif kind == "dq1_push":                   # push the shoulder joint at time t: +3 rad/s
        u.data.qvel[0] += 3.0
    elif kind == "dq2_push":                   # push the elbow joint at time t: +3 rad/s
        u.data.qvel[1] += 3.0
    else:
        raise ValueError(kind)
    mujoco.mj_forward(u.model, u.data)
    s2 = L.state(u._get_obs())
    return s2, sp2


def _bic(env, s, sp, kind):
    """Ball-in-Cup: qpos = (cup x, cup z, ball x, ball z) (slide joints, world axes)."""
    import mujoco
    s2, sp2 = s.copy(), sp.copy()
    d = env.physics.data
    if kind == "ball_vx_push":                 # push the ball sideways at time t: +1 m/s
        d.qvel[2] += 1.0
    elif kind == "ball_vz_push":               # push the ball upwards at time t: +1 m/s
        d.qvel[3] += 1.0
    elif kind == "cup_vx_push":                # push the cup sideways at time t: +1 m/s
        d.qvel[0] += 1.0
    else:
        raise ValueError(kind)
    mujoco.mj_forward(env.physics.model.ptr, env.physics.data.ptr)
    return env.state(), sp2


GAMES = {"ll_common": (_ll, ["x_shift", "vx_push", "vy_push"], [0, 1, 2, 3, 4, 5]),
         "rc_common": (_rc, ["target_move", "dq1_push", "dq2_push"], list(range(10))),
         "bic_common": (_bic, ["ball_vx_push", "ball_vz_push", "cup_vx_push"], list(range(8)))}


def eligible(s, t, T, H):
    if GAME == "ll_common":                    # airborne, away from the ground and the screen edges
        return s[6] < 0.5 and s[7] < 0.5 and s[1] > 0.4 and abs(s[0]) < 0.6 and t + H <= T
    return t >= 1 and t + H <= T


def replay(seed, actions, t):
    env = L.make_env()
    s, _ = env.reset(seed=int(seed))
    for a in actions[:t]:
        s, _, _ = L.step(env, a)
    return env, np.asarray(s, np.float32)


def run_sim(env, actions):
    S = []
    for a in actions:
        s, _, done = L.step(env, a)
        S.append(np.asarray(s, np.float32))
        if done:
            return None
    return np.asarray(S)


def run_wm(wm, s, sp, actions):
    T = wm.torch
    S, SP, out = T.as_tensor(s[None]), T.as_tensor(sp[None]), []
    with T.no_grad():
        for a in actions:
            S2, _ = wm.step(S, SP, T.as_tensor(np.asarray(a, np.float32)[None]))
            out.append(S2[0].numpy()); SP, S = S, S2
    return np.asarray(out)


def wm_test(a):
    fn, kinds, dims = GAMES[GAME]
    wm = LP.WorldModel(a.wm)
    rng = np.random.default_rng(0)
    eps = sorted(glob.glob(os.path.join(a.data, "ep_[0-9][0-9][0-9][0-9].npz")))
    Z = [np.load(e) for e in eps]
    allS = np.concatenate([z["states"] for z in Z])
    sd = allS.std(0) + 1e-6
    H = a.H
    res = {k: {"E": [], "Ehat": [], "base": [], "fact_err": []} for k in kinds}
    for z in Z:
        S, A, seed = z["states"], z["actions"], int(z["seed"])
        cand = [t for t in range(1, len(A)) if eligible(S[t], t, len(A), H)]
        for t in rng.permutation(cand)[:a.per_ep]:
            sp = S[t - 1].astype(np.float32)
            acts = A[t:t + H]
            env, s = replay(seed, A, t)
            if np.abs(s - S[t]).max() > 1e-3:
                print("replay mismatch", seed, t, np.abs(s - S[t]).max()); env.close(); continue
            F = run_sim(env, acts); env.close()
            if F is None:
                continue
            Fh = run_wm(wm, s, sp, acts)
            for k in kinds:
                env, s0 = replay(seed, A, t)
                s2, sp2 = fn(env, s0, sp, k)
                C = run_sim(env, acts); env.close()
                if C is None:
                    continue
                Ch = run_wm(wm, s2.astype(np.float32), sp2.astype(np.float32), acts)
                E = (C - F)[:, dims] / sd[dims]
                Eh = (Ch - Fh)[:, dims] / sd[dims]
                E0 = ((s2 - s)[dims] / sd[dims])[None].repeat(H, 0)
                res[k]["E"].append(E); res[k]["Ehat"].append(Eh); res[k]["base"].append(E0)
                res[k]["fact_err"].append(np.linalg.norm((Fh - F)[:, dims] / sd[dims], axis=1))
    out = {"game": GAME, "wm": a.wm, "H": H, "dims": [L.STATE_NAMES[d] for d in dims], "kinds": {}}
    hs = [h for h in (1, 3, 5, 10, 15) if h <= H]
    for k in kinds:
        E, Eh, B = map(np.asarray, (res[k]["E"], res[k]["Ehat"], res[k]["base"]))
        n = len(E)
        if n == 0:
            continue
        nE = np.linalg.norm(E, axis=2) + 1e-9                             # (n, H)
        rel = np.linalg.norm(Eh - E, axis=2) / nE
        relb = np.linalg.norm(B - E, axis=2) / nE
        # per-variable agreement of predicted and true effect at the last horizon (correlation over samples)
        corr = {L.STATE_NAMES[d]: float(np.corrcoef(Eh[:, -1, j], E[:, -1, j])[0, 1])
                if E[:, -1, j].std() > 1e-6 and Eh[:, -1, j].std() > 1e-6 else None for j, d in enumerate(dims)}
        out["kinds"][k] = {
            "n": n,
            "rel_err_median": {h: float(np.median(rel[:, h - 1])) for h in hs},
            "rel_err_persist_median": {h: float(np.median(relb[:, h - 1])) for h in hs},
            "frac_better_than_no_effect": {h: float(np.mean(rel[:, h - 1] < 1)) for h in hs},
            "true_effect_mean": {h: dict(zip(out["dims"], np.round(E[:, h - 1].mean(0), 3).tolist())) for h in hs},
            "pred_effect_mean": {h: dict(zip(out["dims"], np.round(Eh[:, h - 1].mean(0), 3).tolist())) for h in hs},
            "corr_last": corr,
            "factual_err_median": {h: float(np.median(np.asarray(res[k]["fact_err"])[:, h - 1])) for h in hs},
        }
        print(k, "n", n, "median rel. effect error", {h: round(out["kinds"][k]["rel_err_median"][h], 3) for h in hs},
              "persistence", {h: round(out["kinds"][k]["rel_err_persist_median"][h], 3) for h in hs}, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out.replace(".json", ".npz"),
                        **{f"{k}_{x}": np.asarray(res[k][x]) for k in kinds for x in ("E", "Ehat", "base")})


def policy_test(a):
    pol = LP.Policy(a.policy)
    eps = sorted(glob.glob(os.path.join(a.data, "ep_[0-9][0-9][0-9][0-9].npz")))
    S, SP = [], []
    for e in eps:
        st = np.load(e)["states"].astype(np.float32)
        S.append(st[1:]); SP.append(st[:-1])
    S, SP = np.concatenate(S), np.concatenate(SP)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(S), min(a.n_states, len(S)), replace=False)
    S, SP = S[idx], SP[idx]
    sd = S.std(0) + 1e-6
    signed, absd = np.zeros((len(L.STATE_NAMES), 2)), np.zeros((len(L.STATE_NAMES), 2))
    for j in range(len(L.STATE_NAMES)):
        e = np.zeros(len(L.STATE_NAMES), np.float32); e[j] = 0.5 * sd[j]
        d = np.asarray([pol.act(s + e, sp + e) - pol.act(s - e, sp - e) for s, sp in zip(S, SP)])
        signed[j], absd[j] = d.mean(0), np.abs(d).mean(0)
    out = {"game": GAME, "policy": a.policy, "n_states": len(S), "vars": L.STATE_NAMES,
           "signed": signed.round(4).tolist(), "abs": absd.round(4).tolist()}
    for j, v in enumerate(L.STATE_NAMES):
        print(f"{v:8s} signed {np.round(signed[j], 3)}  abs {np.round(absd[j], 3)}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["wm", "policy"])
    p.add_argument("--wm")
    p.add_argument("--policy")
    p.add_argument("--data", default=f"data/{ROOT}/val_rc")
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--per_ep", type=int, default=10)
    p.add_argument("--n_states", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    wm_test(a) if a.mode == "wm" else policy_test(a)
