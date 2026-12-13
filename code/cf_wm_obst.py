"""World-model "what if" test on CarRacing with obstacles (CR_OBST=1), as lunar/counterfactual.py wm for the other games.
Held-out episodes 270..299 of data/rollouts_obst (track seed 6,000,000 + k, logged actions) are replayed exactly; at a
moment t one push is applied to the car in the simulator AND to the world-model input (the state after the push, as the
simulator reports it); the logged actions a_t..a_{t+H-1} are applied to both. True effect E_h = s^cf_h - s^f_h,
predicted effect E^_h = s^^cf_h - s^^f_h (world model open loop). Relative effect error |E^ - E| / |E| (variables
standardised by the data std) against persistence (the push's immediate change kept constant).
World model: the planner's MLP (dynamics.GlobalMLP), trained on episodes 0..269 only (the reported training split).
Interventions: lat_shift (the car +-1.5 m sideways, its history too), fwd_push (+5 m/s forward, wheel spin matched),
yaw_push (+1 rad/s). (A sideways velocity push is not testable: the state has no sideways velocity.)

CR_OBST=1 python code/cf_wm_obst.py --out results/counterfactual/obst_wm_seed0.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import dynamics as Dy  # noqa: E402

SEED0 = 6_000_000
KINDS = ["lat_shift", "fwd_push", "yaw_push"]


def push(env, kind, d=0.0):
    """lat_shift: the car (all five bodies) d m to its left (the history shifts with it, see one_episode);
    fwd_push: +5 m/s forward, the wheels' spin raised to match (no wheel slip); yaw_push: +1 rad/s on the hull."""
    car = env.unwrapped.car
    bodies = [car.hull] + list(car.wheels)
    a = car.hull.angle
    fwd, left = np.array([-np.sin(a), np.cos(a)]), np.array([-np.cos(a), -np.sin(a)])  # Box2D car: +y is forward
    if kind == "yaw_push":
        car.hull.angularVelocity = car.hull.angularVelocity + 1.0
    elif kind == "fwd_push":
        for b in bodies:
            v = b.linearVelocity
            b.linearVelocity = (v[0] + 5.0 * fwd[0], v[1] + 5.0 * fwd[1])
        for w in car.wheels:
            w.omega += 5.0 / w.wheel_rad          # car_dynamics: rolling speed vr = omega * wheel_rad
    elif kind == "lat_shift":
        for b in bodies:
            x, y = b.position
            b.position = (x + d * left[0], y + d * left[1])
    else:
        raise ValueError(kind)


def replay(seed, actions, t):
    env = C.make_env()
    C.reset_track(env, seed)
    for _ in range(C.SKIP_START):
        env.step(np.zeros(3, np.float32))
    for a in actions[:t]:
        if not act(env, a):
            break
    return env


def act(env, a):
    for _ in range(C.REPEAT):
        _, _, term, trunc, _ = env.step(np.asarray(a, np.float32))
        C.step_extra(env)
        if term or trunc:
            return False
    return True


def run_sim(env, actions):
    S = []
    for a in actions:
        if not act(env, a):
            return None
        S.append(C.rich_state(env))
    return np.asarray(S, np.float64)


def run_wm(dyn, s, sp, actions):
    out = []
    for a in actions:
        d = dyn.predict(C.make_input(s, sp, np.asarray(a, np.float32))[None])[0]
        s2 = s + d[:len(s)]
        out.append(s2); sp, s = s, s2
    return np.asarray(out, np.float64)


G = {}


def one_episode(e):
    import torch
    torch.set_num_threads(1)
    dyn, Z, A, names, dims, sd, H = G["dyn"], G["Zs"][e], G["As"][e], G["names"], G["dims"], G["sd"], G["H"]
    rng = np.random.default_rng(e)
    res = {k: {"E": [], "Eh": [], "B": []} for k in KINDS}
    n_mis = 0
    cand = [t for t in range(1, len(A) - H) if Z[t][names.index("on_grass")] < 0.5]
    for t in rng.permutation(cand)[:G["per_ep"]]:
        env = replay(SEED0 + e, A, t)
        s = np.asarray(C.rich_state(env), np.float64)
        if np.abs(s - Z[t]).max() > 1e-3:
            n_mis += 1; env.close(); continue
        sp = Z[t - 1].astype(np.float64)
        acts = A[t:t + H]
        F = run_sim(env, acts); env.close()
        if F is None:
            continue
        Fh = run_wm(dyn, s, sp, acts)
        for k in KINDS:
            env = replay(SEED0 + e, A, t)
            d = float(rng.choice([-1.5, 1.5]))
            push(env, k, d)
            s2 = np.asarray(C.rich_state(env), np.float64)
            sp2 = sp + (s2 - s) if k == "lat_shift" else sp      # a shift moves the history too; a push does not
            if k == "lat_shift" and abs(s2[names.index("offset")]) > 0.8:
                env.close(); continue                            # stay on the road
            Cs = run_sim(env, acts); env.close()
            if Cs is None:
                continue
            Ch = run_wm(dyn, s2, sp2, acts)
            res[k]["E"].append((Cs - F)[:, dims] / sd[dims])
            res[k]["Eh"].append((Ch - Fh)[:, dims] / sd[dims])
            res[k]["B"].append(((s2 - s)[dims] / sd[dims])[None].repeat(H, 0))
    print("episode", e, {k: len(v["E"]) for k, v in res.items()}, "replay mismatches", n_mis, flush=True)
    return res, n_mis


def main(a):
    Zs, As, Rs = C.load_latents(a.states)
    X, Y, _ = C.build_transitions(Zs, As, Rs, list(range(a.n_train)))
    dyn = Dy.make_dynamics("mlp", X, Y, seed=a.wm_seed)
    print("world model trained on", len(X), "transitions, val mse", round(dyn.val_mse, 4), flush=True)
    D = Zs[0].shape[1]
    allS = np.concatenate(Zs[:a.n_train]); sd = allS.std(0) + 1e-6
    names = list(np.load(a.states)["names"]) if "names" in np.load(a.states).files else C.RICH_NAMES
    dims = [j for j, n in enumerate(names) if n != "on_grass"]      # binary flag: not a regression target
    H = a.H
    G.update(dyn=dyn, Zs=Zs, As=As, names=names, dims=dims, sd=sd, H=H, per_ep=a.per_ep)
    last = len(Zs) if not a.max_eps else a.n_train + a.max_eps
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(one_episode, range(a.n_train, last))
    res = {k: {x: sum((q[0][k][x] for q in parts), []) for x in ("E", "Eh", "B")} for k in KINDS}
    n_mis = sum(q[1] for q in parts)
    out = {"game": "carracing_obstacles", "H": H, "dims": [names[d] for d in dims], "n_train_eps": a.n_train,
           "replay_mismatches": n_mis, "kinds": {}}
    hs = [h for h in (1, 3, 5, 10) if h <= H]
    for k in KINDS:
        E, Eh, B = map(np.asarray, (res[k]["E"], res[k]["Eh"], res[k]["B"]))
        if len(E) == 0:
            continue
        nE = np.linalg.norm(E, axis=2) + 1e-9
        rel, relb = np.linalg.norm(Eh - E, axis=2) / nE, np.linalg.norm(B - E, axis=2) / nE
        out["kinds"][k] = {"n": len(E),
                           "rel_err_median": {h: float(np.median(rel[:, h - 1])) for h in hs},
                           "rel_err_persist_median": {h: float(np.median(relb[:, h - 1])) for h in hs},
                           "true_effect_mean": {h: dict(zip(out["dims"], np.round(E[:, h - 1].mean(0), 3).tolist())) for h in hs},
                           "pred_effect_mean": {h: dict(zip(out["dims"], np.round(Eh[:, h - 1].mean(0), 3).tolist())) for h in hs}}
        print(k, "n", len(E), "median rel. effect error", {h: round(out["kinds"][k]["rel_err_median"][h], 3) for h in hs},
              "persistence", {h: round(out["kinds"][k]["rel_err_persist_median"][h], 3) for h in hs}, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--states", default="data/states_truerich_obst.npz")
    p.add_argument("--n_train", type=int, default=270)
    p.add_argument("--wm_seed", type=int, default=0)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--per_ep", type=int, default=10)
    p.add_argument("--max_eps", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    main(p.parse_args())
