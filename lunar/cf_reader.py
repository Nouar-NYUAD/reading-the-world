"""Reader counterfactual (GAME=ll_common | rc_common | bic_common): does the reader's output change exactly as the
scene was changed, and nothing else? From held-out episodes (data/<root>/val_rc: reset seed + actions, standard colours),
a moment t is replayed; at each frame the reader sees (t - 4, t - 2, t) the frame is rendered twice: as it is, and after
a render-only intervention on the simulator (an object moved by the same offset in all three frames, so velocities stay
unchanged), which is undone before the game continues. The true change of every state variable comes from the simulator.

Interventions (random sign and size per sample):
  LunarLander: x_shift (lander +-1..3 m), y_shift (lander +-0.5..1.5 m, airborne)
  Reacher:     target_move (target to a random new position), q1_rotate (shoulder +-0.3..1 rad)
  Ball-in-Cup: ball_shift (ball +-3..8 cm sideways relative to the cup), whole_shift (cup and ball together +-5..15 cm)
Scores per reader and intervention: for the variables that change, correlation / slope / sign agreement of the reader's
change with the true change; for the variables that do not change, the reader's spurious change against its own error
on the factual frames (both in units of the variable's std over the data).

collect: python lunar/cf_reader.py collect --out results/counterfactual/reader_<root>.npz
score:   python lunar/cf_reader.py score --pairs results/counterfactual/reader_<root>.npz --readers vlm cnn ...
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
ROOT = {"ll_common": "lunar", "rc_common": "reacher", "bic_common": "bic"}[GAME]
NF, GAP = 3, 2


# ------------------------------------------------------------- render-only interventions: apply(d) -> undo(), true state
def mj_backup(model, data):
    """undo for a MuJoCo scene: restores the WHOLE MjData (mj_copyData), derived quantities included. Restoring qpos and
    calling mj_forward is not enough: after mj_step the body positions used for rendering lag qpos by one physics step,
    so a re-computed scene renders slightly differently ("scene not restored" on Reacher)."""
    import mujoco
    d2 = mujoco.MjData(model)
    mujoco.mj_copyData(d2, model, data)
    return lambda: mujoco.mj_copyData(data, model, d2)



class _LL:
    kinds = ["x_shift", "y_shift"]
    W, H = 600 / 30 / 2, 400 / 30 / 2           # gymnasium obs scale: (VIEWPORT_W / SCALE / 2), (VIEWPORT_H / SCALE / 2)

    def draw(self, kind, rng, s):
        if kind == "x_shift":
            d = rng.choice([-1, 1]) * rng.uniform(1, 3)
            return d if abs(s[0] + d / self.W) < 0.8 else -d if abs(s[0] - d / self.W) < 0.8 else None
        d = rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
        return d if s[1] + d / self.H > 0.3 else -d if s[1] - d / self.H > 0.3 and s[1] + d / self.H < 1.4 else None

    def apply(self, env, kind, d, s):
        u = env.unwrapped
        bodies = [u.lander] + list(u.legs)
        old = [(b.position[0], b.position[1]) for b in bodies]
        for b, (x, y) in zip(bodies, old):
            b.position = (x + d, y) if kind == "x_shift" else (x, y + d)
        s2 = np.array(s, np.float32)
        if kind == "x_shift":
            s2[0] += d / self.W
        else:
            s2[1] += d / self.H

        def undo():
            for b, (x, y) in zip(bodies, old):
                b.position = (x, y)
        return undo, s2

    def eligible(self, s):
        return s[6] < 0.5 and s[7] < 0.5 and s[1] > 0.4 and abs(s[0]) < 0.6

    def pure(self, env, fn):
        """render without side effects: gymnasium's render() ages the engine particles (ttl, colours) and destroys the
        dead ones; here they age as in a normal render, but are only hidden (not destroyed) and restored afterwards."""
        u = env.unwrapped
        lst = list(u.particles)
        ttl = [q.ttl for q in lst]                  # the colours are recomputed from ttl at every render

        def hide(all_):
            while u.particles and (all_ or u.particles[0].ttl < 0):
                u.particles.pop(0)
        u._clean_particles = hide
        try:
            return fn()
        finally:
            del u._clean_particles
            u.particles[:] = lst
            for q, t in zip(lst, ttl):
                q.ttl = t


class _RC:
    pure = staticmethod(lambda env, fn: fn())         # rendering has no side effects
    kinds = ["target_move", "q1_rotate"]

    def draw(self, kind, rng, s):
        if kind == "target_move":
            r, a = rng.uniform(0.05, 0.2), rng.uniform(0, 2 * np.pi)
            return np.array([r * np.cos(a), r * np.sin(a)])
        return rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)

    def apply(self, env, kind, d, s):
        import mujoco
        u = env.unwrapped
        undo = mj_backup(u.model, u.data)
        if kind == "target_move":
            u.data.qpos[2:4] = d
        else:
            u.data.qpos[0] += d
        mujoco.mj_forward(u.model, u.data)
        s2 = L.state(u._get_obs())
        return undo, s2

    def eligible(self, s):
        return True


class _BIC:
    pure = staticmethod(lambda env, fn: fn())         # rendering has no side effects
    kinds = ["ball_shift", "whole_shift"]

    def draw(self, kind, rng, s):
        if kind == "ball_shift":
            return rng.choice([-1, 1]) * rng.uniform(0.03, 0.08)
        return rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)

    def apply(self, env, kind, d, s):
        import mujoco
        ph = env.physics
        undo = mj_backup(ph.model.ptr, ph.data.ptr)
        ph.data.qpos[2] += d                     # ball x (world slide joint)
        if kind == "whole_shift":
            ph.data.qpos[0] += d                 # cup x
        mujoco.mj_forward(ph.model.ptr, ph.data.ptr)
        s2 = env.state()
        return undo, s2

    def eligible(self, s):
        return True


G = {"ll_common": _LL, "rc_common": _RC, "bic_common": _BIC}[GAME]()


def collect(a):
    rng = np.random.default_rng(0)
    eps = sorted(glob.glob(os.path.join(a.data, "ep_[0-9][0-9][0-9][0-9].npz")))
    FA, FB, SA, SB, K = [], [], [], [], []
    back = (NF - 1) * GAP
    for e in eps:
        z = np.load(e)
        S, A, seed = z["states"], z["actions"], int(z["seed"])
        cand = [t for t in range(back, len(A)) if all(G.eligible(S[t - j]) for j in range(0, back + 1, GAP))]
        picks = sorted(rng.permutation(cand)[:a.per_ep].tolist())
        if not picks:
            continue
        plan = {}                                # t -> (kind, d)
        for i, t in enumerate(picks):
            kind = G.kinds[i % len(G.kinds)]
            d = G.draw(kind, rng, S[t])
            if d is not None:
                plan[t] = (kind, d)
        need = {}                                # decision -> list of (t, slot)
        for t in plan:
            for j, tt in enumerate(range(t - back, t + 1, GAP)):
                need.setdefault(tt, []).append((t, j))
        env = L.make_env()
        s, _ = env.reset(seed=seed)
        buf = {t: {"fa": [None] * NF, "fb": [None] * NF, "sa": None, "sb": None} for t in plan}
        for n in range(max(plan) + 1):
            if n in need:
                s = np.asarray(s, np.float32)
                if np.abs(s - S[n]).max() > 1e-3:
                    print("replay mismatch", seed, n, np.abs(s - S[n]).max(), flush=True)
                fa0 = G.pure(env, lambda: L.frame(env))
                for t, j in need[n]:
                    kind, d = plan[t]
                    undo, s2 = G.apply(env, kind, d, s)
                    fb = G.pure(env, lambda: L.frame(env))
                    undo()
                    buf[t]["fb"][j] = fb
                    if j == NF - 1:
                        buf[t]["sa"], buf[t]["sb"] = s, np.asarray(s2, np.float32)
                fa = L.frame(env)                # the normal render (as in data collection and play)
                assert np.array_equal(fa, fa0), "scene not restored"
                for t, j in need[n]:
                    buf[t]["fa"][j] = fa
            if n < max(plan):
                s, _, _ = L.step(env, A[n])
        env.close()
        for t, (kind, d) in plan.items():
            b = buf[t]
            FA.append(np.concatenate(b["fa"], 1)); FB.append(np.concatenate(b["fb"], 1))
            SA.append(b["sa"]); SB.append(b["sb"]); K.append(kind)
        print(os.path.basename(e), len(plan), "pairs", flush=True)
    allS = np.concatenate([np.load(e)["states"] for e in eps])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, FA=np.asarray(FA), FB=np.asarray(FB), SA=np.asarray(SA), SB=np.asarray(SB),
                        K=np.asarray(K), sd=allS.std(0) + 1e-6, names=np.asarray(L.STATE_NAMES))
    print("saved", len(K), "pairs to", a.out)


def score(a):
    import ll_reader as LR
    z = np.load(a.pairs)
    FA, FB, SA, SB, K, sd = z["FA"], z["FB"], z["SA"], z["SB"], z["K"], z["sd"]
    names = list(z["names"])
    out = {"game": GAME, "n_pairs": int(len(K)), "readers": {}}
    for r in a.readers:
        d = r if os.path.isdir(r) else os.path.join("results", ROOT, "readers", r)
        rd = LR.Reader(d)

        def read(F):
            P = []
            with rd.model.torch.no_grad():
                for i in range(0, len(F), 32):
                    P.append(rd.model.forward(F[i:i + 32]).float().cpu().numpy())
            return np.concatenate(P) * rd.sd + rd.mu
        PA, PB = read(FA), read(FB)
        res = {}
        for kind in sorted(set(K.tolist())):
            m = K == kind
            dT, dR = (SB[m] - SA[m]) / sd, (PB[m] - PA[m]) / sd
            err = np.abs(PA[m] - SA[m]) / sd
            changed = np.abs(dT).max(0) > 0.05
            row = {"n": int(m.sum()), "changed": {}, "unchanged": {}}
            for j, v in enumerate(names):
                if changed[j]:
                    x, y = dT[:, j], dR[:, j]
                    big = np.abs(x) > 0.05
                    row["changed"][v] = {"corr": float(np.corrcoef(x, y)[0, 1]),
                                         "slope": float((x * y).sum() / (x * x).sum()),
                                         "sign_agree": float(np.mean(np.sign(x[big]) == np.sign(y[big])))}
                else:
                    row["unchanged"][v] = {"reader_change": float(np.abs(dR[:, j]).mean()),
                                           "reader_error": float(err[:, j].mean())}
            res[kind] = row
            ch = "  ".join(f"{v}: corr {s['corr']:.3f} slope {s['slope']:.2f} sign {s['sign_agree']:.3f}"
                           for v, s in row["changed"].items())
            un = "  ".join(f"{v} {s['reader_change']:.3f}/{s['reader_error']:.3f}" for v, s in row["unchanged"].items())
            print(f"[{r}] {kind} n={row['n']}\n   changed:   {ch}\n   unchanged (spurious change / own error): {un}",
                  flush=True)
        out["readers"][r] = res
        del rd
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["collect", "score"])
    p.add_argument("--data", default=f"data/{ROOT}/val_rc")
    p.add_argument("--per_ep", type=int, default=20)
    p.add_argument("--pairs", default=f"results/counterfactual/reader_{ROOT}.npz")
    p.add_argument("--readers", nargs="+", default=["vlm", "cnn"])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.mode == "collect":
        a.out = a.out or a.pairs
        collect(a)
    else:
        a.out = a.out or a.pairs.replace(".npz", "_scores.json")
        score(a)
