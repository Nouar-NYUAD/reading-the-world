"""What-if with OUR WHOLE METHOD, from pixels (GAME=ll_common | rc_common | bic_common): the scene is changed, the
reader reads the changed frames, the world model predicts what happens next from the read state, and the prediction is
checked against the simulator.

From held-out episodes (data/<root>/val_rc: reset seed + actions, standard colours), a moment t is replayed exactly.
Interventions, shown to the reader in every frame it sees (decisions t-5..t) and kept in the simulator from t on, which
then runs the logged actions a_t..a_{t+H-1}:
  moved: an object moved by the same offset in every frame (cf_reader.py's interventions and random sizes: LunarLander
         x_shift / y_shift, Reacher target_move / q1_rotate, Ball-in-Cup ball_shift / whole_shift);
  faster: the object moving faster by v (SPEED): in the frame k decisions before t it is v*k*dt behind, at t it is
         where it was, with velocity +v (LunarLander vx / vy +1.5 m/s, Reacher shoulder / elbow +3 rad/s, Ball-in-Cup
         ball / cup +0.3 m/s sideways). Factual: the logged episode itself (the replay is checked against it).
True effect E_h = s^cf_{t+h} - s^f_{t+h} (simulator). Predicted effect, per state source:
  oracle: the world model from the simulator states (s_t, s_{t-1}) of both scenes (as counterfactual.py wm);
  <reader>: the world model from the READ states of both scenes (reader on frames t-4, t-2, t and t-5, t-3, t-1).
Scores (standardised variables, as counterfactual.py): median relative effect error |E^ - E| / |E| at h = 1, 3, 5, 10
against persistence (the true immediate change kept), and the reader's error on the immediate change itself.

collect: python lunar/cf_pipeline.py collect --out results/counterfactual/pipe_<root>.npz
score:   python lunar/cf_pipeline.py score --wm <wm.pt> --readers vlm cnn --pairs ... --out ...json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_reader as CR  # noqa: E402  (GAME, L, render-only interventions)
import counterfactual as CF  # noqa: E402

L, G, ROOT = CR.L, CR.G, CR.ROOT
BACK = 5                                         # frames t-5 .. t (stacks for t and t-1, nf 3, gap 2)

# "what if it had been moving faster": +v from before t on. The reader sees it in the frame history (k decisions
# before t the object was v * k * dt behind, as a uniform-velocity history); from t on the simulator runs with +v.
SPEED = {"ll_common": {"vx_faster": 1.5, "vy_faster": 1.5},          # m/s (lander and legs)
         "rc_common": {"dq1_faster": 3.0, "dq2_faster": 3.0},        # rad/s (shoulder / elbow)
         "bic_common": {"ball_vx_faster": 0.3, "cup_vx_faster": 0.3}}[CR.GAME]   # m/s


def _dt(env):
    if CR.GAME == "ll_common":
        return L.REPEAT / 50.0                   # gymnasium LunarLander FPS 50
    if CR.GAME == "rc_common":
        return float(env.unwrapped.dt) * L.REPEAT
    return float(env.env.control_timestep()) * L.REPEAT


def speed_apply(env, kind, v, k, s):
    """the scene k decisions before t under +v: position -v*k*dt, velocity +v. -> undo(), true state."""
    d = -v * k * _dt(env)
    if CR.GAME == "ll_common":
        u = env.unwrapped
        bodies = [u.lander] + list(u.legs)
        old = [(tuple(b.position), tuple(b.linearVelocity)) for b in bodies]
        ax = 0 if kind == "vx_faster" else 1
        for b, (pos, vel) in zip(bodies, old):
            p_, v_ = list(pos), list(vel)
            p_[ax] += d; v_[ax] += v
            b.position, b.linearVelocity = tuple(p_), tuple(v_)
        s2 = np.array(s, np.float32)
        if ax == 0:
            s2[0] += d / G.W; s2[2] += v * G.W / 50.0
        else:
            s2[1] += d / G.H; s2[3] += v * G.H / 50.0

        def undo():
            for b, (pos, vel) in zip(bodies, old):
                b.position, b.linearVelocity = pos, vel
        return undo, s2
    import mujoco
    if CR.GAME == "rc_common":
        u = env.unwrapped
        model, data = u.model, u.data
        j = 0 if kind == "dq1_faster" else 1
        idx = [(j, j)]
    else:
        model, data = env.physics.model.ptr, env.physics.data.ptr
        idx = [(2, 2)] if kind == "ball_vx_faster" else [(0, 0)]
    undo = CR.mj_backup(model, data)
    for iq, iv in idx:
        data.qpos[iq] += d; data.qvel[iv] += v
    mujoco.mj_forward(model, data)
    s2 = L.state(env.unwrapped._get_obs()) if CR.GAME == "rc_common" else env.state()
    return undo, np.asarray(s2, np.float32)


def hist_apply(env, kind, d, s, k):
    """kind of cf_reader (the object moved by d in every frame) or of SPEED (d = v); k = decisions before t."""
    if kind in SPEED:
        return speed_apply(env, kind, d, k, s)
    return G.apply(env, kind, d, s)


def collect(a):
    rng = np.random.default_rng(0)
    eps = sorted(glob.glob(os.path.join(a.data, "ep_[0-9][0-9][0-9][0-9].npz")))
    out = {k: [] for k in ("FA", "FB", "SA", "SB", "SPA", "SPB", "A", "F", "C", "K")}
    n_mis = 0
    for e in eps:
        z = np.load(e)
        S, A, seed = z["states"], z["actions"], int(z["seed"])
        cand = [t for t in range(BACK, len(A) - a.H + 1)
                if all(G.eligible(S[t - j]) for j in range(BACK + 1)) and CF.eligible(S[t], t, len(A), a.H)]
        picks = sorted(rng.permutation(cand)[:a.per_ep].tolist())
        plan = {}
        kinds = list(G.kinds) + list(SPEED)
        for i, t in enumerate(picks):
            kind = kinds[i % len(kinds)]
            d = SPEED[kind] if kind in SPEED else G.draw(kind, rng, S[t])
            if d is not None:
                plan[t] = (kind, d)
        if not plan:
            continue
        need = {}
        for t in plan:
            for tt in range(t - BACK, t + 1):
                need.setdefault(tt, []).append(t)
        buf = {t: {"fa": {}, "fb": {}, "sb": {}} for t in plan}
        env = L.make_env()
        s, _ = env.reset(seed=seed)
        ok = True
        for n in range(max(plan) + 1):           # pass 1: factual and moved frames, the true moved states
            if n in need:
                s = np.asarray(s, np.float32)
                if np.abs(s - S[n]).max() > 1e-3:
                    ok = False; break
                fa0 = G.pure(env, lambda: L.frame(env))
                for t in need[n]:
                    kind, d = plan[t]
                    undo, s2 = hist_apply(env, kind, d, s, t - n)
                    buf[t]["fb"][n] = G.pure(env, lambda: L.frame(env)); buf[t]["sb"][n] = np.asarray(s2, np.float32)
                    undo()
                fa = L.frame(env)
                assert np.array_equal(fa, fa0), "scene not restored"
                for t in need[n]:
                    buf[t]["fa"][n] = fa
            if n < max(plan):
                s, _, _ = L.step(env, A[n])
        env.close()
        if not ok:
            n_mis += 1; print("replay mismatch", e, flush=True); continue
        kept = 0
        for t, (kind, d) in plan.items():         # pass 2: the moved scene stays moved, logged actions
            env = L.make_env()
            s, _ = env.reset(seed=seed)
            for n in range(t):
                s, _, _ = L.step(env, A[n])
            hist_apply(env, kind, d, np.asarray(s, np.float32), 0)
            C = CF.run_sim(env, A[t:t + a.H]); env.close()
            if C is None:
                continue
            b = buf[t]
            stack = lambda fr, tt: np.concatenate([fr[tt - 4], fr[tt - 2], fr[tt]], 1)  # noqa: E731
            out["FA"].append([stack(b["fa"], t - 1), stack(b["fa"], t)])
            out["FB"].append([stack(b["fb"], t - 1), stack(b["fb"], t)])
            out["SA"].append(S[t]); out["SPA"].append(S[t - 1])
            out["SB"].append(b["sb"][t]); out["SPB"].append(b["sb"][t - 1])
            out["A"].append(A[t:t + a.H]); out["F"].append(S[t + 1:t + a.H + 1]); out["C"].append(C); out["K"].append(kind)
            kept += 1
        print(os.path.basename(e), kept, "cases", flush=True)
    allS = np.concatenate([np.load(e)["states"] for e in eps])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in out.items()}, sd=allS.std(0) + 1e-6,
                        names=np.asarray(L.STATE_NAMES), replay_mismatches=n_mis)
    print("saved", len(out["K"]), "cases to", a.out, "replay mismatches", n_mis, flush=True)


def wm_effect(wm, s, sp, A):
    return np.asarray([CF.run_wm(wm, s[i].astype(np.float32), sp[i].astype(np.float32), A[i]) for i in range(len(s))])


def score(a):
    import ll_plan as LP
    import ll_reader as LR
    z = np.load(a.pairs)
    K, A, F, C, sd = z["K"], z["A"], z["F"], z["C"], z["sd"]
    dims = CF.GAMES[CF.GAME][2]
    hs = [h for h in (1, 3, 5, 10) if h <= A.shape[1]]
    wm = LP.WorldModel(a.wm)
    E = (C - F)[:, :, dims] / sd[dims]
    B = ((z["SB"] - z["SA"])[:, dims] / sd[dims])[:, None].repeat(A.shape[1], 1)
    states = {"oracle": (z["SA"], z["SPA"], z["SB"], z["SPB"])}
    for r in a.readers:
        d = r if os.path.isdir(r) else os.path.join("results", ROOT, "readers", r)
        rd = LR.Reader(d)

        def read(Fr):
            P = []
            with rd.model.torch.no_grad():
                for i in range(0, len(Fr), 32):
                    P.append(rd.model.forward(Fr[i:i + 32]).float().cpu().numpy())
            return np.concatenate(P) * rd.sd + rd.mu
        FA, FB = z["FA"], z["FB"]
        states[r] = (read(FA[:, 1]), read(FA[:, 0]), read(FB[:, 1]), read(FB[:, 0]))
        del rd
    out = {"game": CF.GAME, "wm": a.wm, "n": int(len(K)), "dims": [L.STATE_NAMES[j] for j in dims], "sources": {}}
    for src, (sa, spa, sb, spb) in states.items():
        Eh = (wm_effect(wm, sb, spb, A) - wm_effect(wm, sa, spa, A))[:, :, dims] / sd[dims]
        imm = ((sb - sa) - (z["SB"] - z["SA"]))[:, dims] / sd[dims]
        res = {}
        for kind in sorted(set(K.tolist())) + ["all"]:
            m = np.ones(len(K), bool) if kind == "all" else K == kind
            nE = np.linalg.norm(E[m], axis=2) + 1e-9
            rel = np.linalg.norm(Eh[m] - E[m], axis=2) / nE
            relb = np.linalg.norm(B[m] - E[m], axis=2) / nE
            n0 = np.linalg.norm(B[m][:, 0], axis=1)[:, None] + 1e-9         # size of the change itself
            res[kind] = {"n": int(m.sum()),
                         "rel_err_median": {h: float(np.median(rel[:, h - 1])) for h in hs},
                         # error relative to the size of the CHANGE (not of its effect at h): stays meaningful when the
                         # effect dies out (e.g. Ball-in-Cup, where the cup is pulled back), where |E_h| -> 0
                         "err_vs_change_median": {h: float(np.median((np.linalg.norm(Eh[m] - E[m], axis=2) / n0)[:, h - 1]))
                                                  for h in hs},
                         "persist_vs_change_median": {h: float(np.median((np.linalg.norm(B[m] - E[m], axis=2) / n0)[:, h - 1]))
                                                      for h in hs},
                         "true_effect_vs_change_median": {h: float(np.median((np.linalg.norm(E[m], axis=2) / n0)[:, h - 1]))
                                                          for h in hs},
                         "rel_err_persist_median": {h: float(np.median(relb[:, h - 1])) for h in hs},
                         "immediate_change_err_median": float(np.median(np.linalg.norm(imm[m], axis=1)
                                                                        / (np.linalg.norm(B[m][:, 0], axis=1) + 1e-9)))}
            print(f"[{src}] {kind} n={res[kind]['n']} rel. effect error",
                  {h: round(res[kind]['rel_err_median'][h], 3) for h in hs}, "persistence",
                  {h: round(res[kind]['rel_err_persist_median'][h], 3) for h in hs},
                  "immediate change error", round(res[kind]["immediate_change_err_median"], 3), flush=True)
        out["sources"][src] = res
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["collect", "score"])
    p.add_argument("--data", default=f"data/{ROOT}/val_rc")
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--per_ep", type=int, default=10)
    p.add_argument("--pairs", default=f"results/counterfactual/pipe_{ROOT}.npz")
    p.add_argument("--wm", default=None)
    p.add_argument("--readers", nargs="+", default=[])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.mode == "collect":
        a.out = a.out or a.pairs
        collect(a)
    else:
        a.out = a.out or a.pairs.replace(".npz", "_scores.json")
        score(a)
