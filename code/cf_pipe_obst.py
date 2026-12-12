"""What-if with OUR WHOLE METHOD from pixels on CarRacing with obstacles (CR_OBST=1), as lunar/cf_pipeline.py for the
other games: the scene is changed in the frames the reader sees (decisions t-1 and t), the reader reads them, the world
model predicts what happens next from the read state, and the prediction is checked against the simulator.

Held-out episodes 270..299 of data/rollouts_obst (track seed 6,000,000 + k, logged actions) are replayed exactly.
Interventions (shown in both frames; kept in the simulator from t on, which then runs the logged actions for H steps):
  block_mirror: every block on the other side of the road (as cf_reader_obst.py; needs a block ahead);
  lat_shift:    the car 1.5 m to the left or right (its history too, as cf_wm_obst.py);
  fwd_faster:   the car 5 m/s faster: at t-1 it is 5 m/s x 0.08 s behind and already faster (speed bar), at t it is where
                it was, faster (wheel spin matched, as cf_wm_obst.py fwd_push).
Factual: the logged episode. Predicted effect per state source (oracle = simulator state; each reader = read state) and
per world model (the planner's MLP; the multi-step MLP of wm_whatif.py, K 2, 10-step training).

collect: CR_OBST=1 python code/cf_pipe_obst.py collect --out results/counterfactual/pipe_obst.npz
score:   CR_OBST=1 python code/cf_pipe_obst.py score --readers vlmstate:results/vlmft/qwen2b_obst_nz cnnstate:...
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CR_OBST", "1")
import common as C  # noqa: E402
import cf_wm_obst as CF  # noqa: E402
import wm_whatif as WW  # noqa: E402

SEED0, VIEW = 6_000_000, 30.0
KINDS = ["block_mirror", "lat_shift", "fwd_faster"]
DT = C.REPEAT / 50.0                              # seconds per decision (CarRacing FPS 50)


def render(env):
    return np.asarray(env.unwrapped._render("state_pixels")).copy()


def _save_car(env):
    car = env.unwrapped.car
    B = [car.hull] + list(car.wheels)
    st = [(tuple(b.position), b.angle, tuple(b.linearVelocity), b.angularVelocity) for b in B]
    om = [w.omega for w in car.wheels]

    def undo():
        for b, (p, a, v, w) in zip(B, st):
            b.position, b.angle, b.linearVelocity, b.angularVelocity = p, a, v, w
        for w, o in zip(car.wheels, om):
            w.omega = o
    return undo


def _mirror(env):
    u = env.unwrapped
    n = len(u.obstacles)
    k0 = len(u.road_poly) - n
    saved = ([dict(o) for o in u.obstacles], list(u.road_poly[k0:]))
    for j, o in enumerate(u.obstacles):
        _, _, tx, ty = u.track[o["i"]]
        d = 2 * (np.array([tx, ty]) - np.array([o["x"], o["y"]]))
        poly = o["poly"] + d
        o.update(x=o["x"] + d[0], y=o["y"] + d[1], poly=poly)
        u.road_poly[k0 + j] = ([tuple(p) for p in poly], u.road_poly[k0 + j][1])

    def undo():
        for o, so in zip(u.obstacles, saved[0]):
            o.clear(); o.update(so)
        u.road_poly[k0:] = saved[1]
    return undo


def apply(env, kind, d, k):
    """the change as it looks k decisions before t (k = 0: at t, kept from then on) -> undo()."""
    if kind == "block_mirror":
        return _mirror(env)
    undo = _save_car(env)
    if kind == "lat_shift":
        WW.push(env, "lat_shift", d)
    else:
        a = env.unwrapped.car.hull.angle
        fwd = np.array([-np.sin(a), np.cos(a)])
        for b in [env.unwrapped.car.hull] + list(env.unwrapped.car.wheels):
            x, y = b.position
            b.position = (x - d * k * DT * fwd[0], y - d * k * DT * fwd[1])
        WW.push(env, "fwd_push", d)
    return undo


G = {}


def one_episode(e):
    Z, A, H = G["Zs"][e], G["As"][e], G["H"]
    names = G["names"]; ig, io, iF = names.index("on_grass"), names.index("offset"), names.index("obs_fwd")
    rng = np.random.default_rng(e)
    cand = [t for t in range(2, len(A) - H) if Z[t][ig] < 0.5 and Z[t - 1][ig] < 0.5]
    out, n_mis = [], 0
    for t in rng.permutation(cand)[:G["per_ep"]]:
        t = int(t)
        env = CF.replay(SEED0 + e, A, t - 1)
        if np.abs(C.rich_state(env) - Z[t - 1]).max() > 1e-3:
            n_mis += 1; env.close(); continue
        d_lat = float(rng.choice([-1.5, 1.5]))
        size = {"block_mirror": 0.0, "lat_shift": d_lat, "fwd_faster": 5.0}
        fr = {"fa": [], "fb": {k: [] for k in KINDS}, "sb": {k: [] for k in KINDS}}
        for step_k in (1, 0):                                       # decision t-1, then t
            f0 = render(env)
            for kind in KINDS:
                undo = apply(env, kind, size[kind], step_k)
                fr["fb"][kind].append(render(env)); fr["sb"][kind].append(np.asarray(C.rich_state(env), np.float64))
                undo()
            assert np.array_equal(render(env), f0), "scene not restored"
            fr["fa"].append(f0)
            if step_k == 1 and not CF.act(env, A[t - 1]):
                break
        env.close()
        if len(fr["fa"]) < 2:
            continue
        case = {"FA": np.stack(fr["fa"]), "SA": Z[t].astype(np.float64), "SPA": Z[t - 1].astype(np.float64),
                "A": A[t:t + H], "F": Z[t + 1:t + H + 1].astype(np.float64)}
        for kind in KINDS:
            sb = fr["sb"][kind]
            ok = not (kind == "block_mirror" and (sb[0][iF] >= VIEW - 1 or sb[1][iF] >= VIEW - 1
                                                   or Z[t][iF] >= VIEW - 1))
            ok = ok and not (kind == "lat_shift" and abs(sb[1][io]) > 0.8)
            Cs = None
            if ok:
                env = CF.replay(SEED0 + e, A, t)
                apply(env, kind, size[kind], 0)
                Cs = CF.run_sim(env, A[t:t + H]); env.close()
            case[kind] = None if Cs is None else (np.stack(fr["fb"][kind]), sb[1], sb[0], Cs)
        out.append(case)
    print("episode", e, len(out), "cases, mismatches", n_mis, flush=True)
    return out, n_mis


def collect(a):
    Zs, As, _ = C.load_latents(a.states)
    names = list(np.load(a.states)["names"]) if "names" in np.load(a.states).files else C.RICH_NAMES
    G.update(Zs=Zs, As=As, names=names, H=a.H, per_ep=a.per_ep)
    eps = range(a.n_train, len(Zs) if not a.max_eps else a.n_train + a.max_eps)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(one_episode, eps)
    cases = sum((p[0] for p in parts), [])
    D = cases[0]["SA"].shape[0]
    sav = {k: np.asarray([c[k] for c in cases]) for k in ("FA", "SA", "SPA", "A", "F")}
    for kind in KINDS:
        ok = np.array([c[kind] is not None for c in cases])
        sav[kind + "_ok"] = ok
        z = lambda i, shape: np.asarray([c[kind][i] if c[kind] is not None else np.zeros(shape) for c in cases])  # noqa
        sav[kind + "_FB"] = z(0, cases[0]["FA"].shape).astype(np.uint8)
        sav[kind + "_SB"], sav[kind + "_SPB"], sav[kind + "_C"] = z(1, (D,)), z(2, (D,)), z(3, (a.H, D))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, names=np.asarray(names), replay_mismatches=sum(p[1] for p in parts), **sav)
    print("saved", len(cases), "cases", {k: int(sav[k + "_ok"].sum()) for k in KINDS}, flush=True)


def score(a):
    import torch
    import dynamics as Dy
    import encoders as E
    torch.set_num_threads(a.threads)
    z = np.load(a.pairs)
    names = list(z["names"])
    dims = [j for j, n in enumerate(names) if n != "on_grass"]
    Zs, As, Rs = C.load_latents(a.states)
    sd = np.concatenate(Zs[:a.n_train]).std(0) + 1e-6
    X, Y, _ = C.build_transitions(Zs, As, Rs, list(range(a.n_train)))
    wms = {"planner_mlp": Dy.make_dynamics("mlp", X, Y, seed=0)}
    Hs, Ac, Fu = [], [], []
    for e in range(a.n_train):
        h, ac, f = WW.windows(Zs[e].astype(np.float64), As[e], 10)
        Hs += h; Ac += ac; Fu += f
    wms["multistep_mlp"] = WW.WM(2, len(names), 0).fit(np.asarray(Hs), np.asarray(Ac, np.float32), np.asarray(Fu), sd, 0,
                                     max_epochs=a.max_epochs)

    def roll(name, s, sp, A):
        m = wms[name]
        if name == "planner_mlp":
            return np.asarray([CF.run_wm(m, s[i], sp[i], A[i]) for i in range(len(s))])
        h = np.stack([sp, sp, sp, s], 1)                       # K = 2: only (s_{t-1}, s_t) are used
        return m.predict(h, A)
    A, F = z["A"], z["F"]
    srcs = {"oracle": None}
    for spec in a.readers:
        srcs[spec] = E.make_encoder(spec, None)
    out = {"n_cases": int(len(A)), "dims": [names[j] for j in dims], "results": {}}
    hs = [1, 3, 5, 10]
    for kind in KINDS:
        ok = z[kind + "_ok"]
        if ok.sum() == 0:
            continue
        E_true = (z[kind + "_C"][ok] - F[ok])[:, :, dims] / sd[dims]
        B = ((z[kind + "_SB"][ok] - z["SA"][ok])[:, dims] / sd[dims])[:, None].repeat(A.shape[1], 1)
        nE = np.linalg.norm(E_true, axis=2) + 1e-9
        relb = np.linalg.norm(B - E_true, axis=2) / nE
        for src, enc in srcs.items():
            if enc is None:
                sa, spa, sb, spb = z["SA"][ok], z["SPA"][ok], z[kind + "_SB"][ok], z[kind + "_SPB"][ok]
            else:
                FA, FB = z["FA"][ok], z[kind + "_FB"][ok]
                rd = lambda Fr, S: np.asarray(enc.encode_batch(list(Fr), S), np.float64)  # noqa: E731
                spa, sa = rd(FA[:, 0], z["SPA"][ok]), rd(FA[:, 1], z["SA"][ok])
                spb, sb = rd(FB[:, 0], z[kind + "_SPB"][ok]), rd(FB[:, 1], z[kind + "_SB"][ok])
            imm = ((sb - sa) - (z[kind + "_SB"][ok] - z["SA"][ok]))[:, dims] / sd[dims]
            for wn in wms:
                Eh = (roll(wn, sb, spb, A[ok]) - roll(wn, sa, spa, A[ok]))[:, :, dims] / sd[dims]
                rel = np.linalg.norm(Eh - E_true, axis=2) / nE
                r = {"n": int(ok.sum()), "rel_err_median": {h: float(np.median(rel[:, h - 1])) for h in hs},
                     "rel_err_persist_median": {h: float(np.median(relb[:, h - 1])) for h in hs},
                     "immediate_change_err_median": float(np.median(np.linalg.norm(imm, axis=1)
                                                                    / (np.linalg.norm(B[:, 0], axis=1) + 1e-9)))}
                out["results"].setdefault(kind, {}).setdefault(src, {})[wn] = r
                print(f"{kind:12s} [{src}] {wn}: n={r['n']} rel. effect error",
                      {h: round(r['rel_err_median'][h], 3) for h in hs}, "persistence",
                      {h: round(r['rel_err_persist_median'][h], 3) for h in hs},
                      "immediate change error", round(r["immediate_change_err_median"], 3), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["collect", "score"])
    p.add_argument("--states", default="data/states_truerich_obst.npz")
    p.add_argument("--n_train", type=int, default=270)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--per_ep", type=int, default=10)
    p.add_argument("--max_eps", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pairs", default="results/counterfactual/pipe_obst.npz")
    p.add_argument("--readers", nargs="+", default=[])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max_epochs", type=int, default=200)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.mode == "collect":
        a.out = a.out or a.pairs
        collect(a)
    else:
        a.out = a.out or a.pairs.replace(".npz", "_scores.json")
        score(a)
