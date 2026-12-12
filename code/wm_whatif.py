"""Can the CarRacing (obstacles) world model answer "what if"? Fixes tested against the plain planner world model.
The plain MLP (code/cf_wm_obst.py) fails: after 10 steps its predicted effect of a push is off by 3-13x the effect,
worse than assuming the push's first change simply persists. Three candidate fixes, alone and together:
  --K 4      more history: the model sees the last 4 states (not 2), standing in for what the state lacks
             (sideways velocity, wheel spin)
  --steps 10 multi-step training: the loss is on the model's own 10-step open-loop rollout, not one step
  --aug F    interventional data: replays of TRAINING episodes (0..269) with a random push (random kind, size, sign;
             sizes unlike the test's fixed ones), then the logged actions for 10 steps; --aug_kinds can hold a kind
             out (to test a kind of push never seen in training)
collect: replays once (test cases from held-out episodes 270..299; augmentation from training episodes 0..269)
  CR_OBST=1 python code/wm_whatif.py collect --split test  --out results/counterfactual/whatif_test.npz
  CR_OBST=1 python code/wm_whatif.py collect --split train --out results/counterfactual/whatif_aug.npz
eval: train one world model, score it on the saved test cases (same cases for every configuration)
  CR_OBST=1 python code/wm_whatif.py eval --K 4 --steps 10 --aug results/counterfactual/whatif_aug.npz --out ...
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import cf_wm_obst as CF  # noqa: E402

KMAX, SEED0 = 4, 6_000_000
KINDS = CF.KINDS
EXTRA_NAMES = ["v_lat", "steer_angle", "slip_front", "slip_rear", "gas_rear"]


def ext_state(env):
    """rich state + the car's hidden physics: sideways velocity, actual front-wheel angle (the steering motor lags the
    command), wheel slip (rolling speed - forward speed, front and rear), engine gas (ramps towards the command)."""
    s = C.rich_state(env)
    car = env.unwrapped.car
    a = car.hull.angle
    vx, vy = car.hull.linearVelocity
    v_lat = -np.cos(a) * vx - np.sin(a) * vy
    fwd = s[C.RICH_NAMES.index("fwd_speed")]
    vr = [w.omega * w.wheel_rad for w in car.wheels]
    ex = [v_lat, (car.wheels[0].joint.angle + car.wheels[1].joint.angle) / 2,
          (vr[0] + vr[1]) / 2 - fwd, (vr[2] + vr[3]) / 2 - fwd, (car.wheels[2].gas + car.wheels[3].gas) / 2]
    return np.concatenate([s, np.asarray(ex, np.float32)]).astype(np.float32)


def state(env):
    return ext_state(env) if G.get("ext") else C.rich_state(env)


def run_sim(env, actions):
    S = []
    for a in actions:
        if not CF.act(env, a):
            return None
        S.append(state(env))
    return np.asarray(S, np.float64)
TEST_SIZE = {"fwd_push": 5.0, "yaw_push": 1.0}          # lat_shift: +-1.5 m (as cf_wm_obst)


def push(env, kind, d):
    """as cf_wm_obst.push, with a size: lat_shift d m to the left, fwd_push d m/s forward (wheel spin matched),
    yaw_push d rad/s."""
    car = env.unwrapped.car
    bodies = [car.hull] + list(car.wheels)
    a = car.hull.angle
    fwd, left = np.array([-np.sin(a), np.cos(a)]), np.array([-np.cos(a), -np.sin(a)])
    if kind == "yaw_push":
        car.hull.angularVelocity = car.hull.angularVelocity + d
    elif kind == "fwd_push":
        for b in bodies:
            v = b.linearVelocity
            b.linearVelocity = (v[0] + d * fwd[0], v[1] + d * fwd[1])
        for w in car.wheels:
            w.omega += d / w.wheel_rad
    elif kind == "lat_shift":
        for b in bodies:
            x, y = b.position
            b.position = (x + d * left[0], y + d * left[1])
    else:
        raise ValueError(kind)


G = {}


def intervene(e, A, t, k, d, hist):
    """replay episode e to decision t, push, run the logged actions -> (history after the push (KMAX, D), states
    (H, D)) or None (left the road / episode ended / replay mismatch)."""
    io = G["names"].index("offset")
    env = CF.replay(SEED0 + e, A, t)
    s0 = np.asarray(state(env), np.float64)
    if np.abs(s0 - hist[-1]).max() > 1e-3:
        env.close(); return None
    push(env, k, d)
    s2 = np.asarray(state(env), np.float64)
    if k == "lat_shift" and abs(s2[io]) > 0.8:
        env.close(); return None
    Cs = run_sim(env, A[t:t + G["H"]]); env.close()
    if Cs is None:
        return None
    h2 = hist.copy()
    if k == "lat_shift":
        h2[:-1] += s2 - s0                                  # a shift moves the history too; a push does not
    h2[-1] = s2
    return h2, Cs


def work(e):
    Z, A, H, split = G["Zs"][e], G["As"][e], G["H"], G["split"]
    ig = G["names"].index("on_grass")
    rng = np.random.default_rng(e + (0 if split == "test" else 100_000))
    cand = [t for t in range(KMAX - 1, len(A) - H) if Z[t][ig] < 0.5]
    out, n_mis = [], 0
    for t in rng.permutation(cand)[:G["per_ep"]]:
        t = int(t)
        hist = Z[t - KMAX + 1:t + 1].astype(np.float64)
        if split == "test":
            env = CF.replay(SEED0 + e, A, t)
            s = np.asarray(state(env), np.float64)
            if np.abs(s - Z[t]).max() > 1e-3:
                n_mis += 1; env.close(); continue
            hist = hist.copy(); hist[-1] = s
            F = run_sim(env, A[t:t + H]); env.close()
            if F is None:
                continue
            case = {"hist": hist, "acts": A[t:t + H], "F": F}
            for k in KINDS:
                d = float(rng.choice([-1.5, 1.5])) if k == "lat_shift" else TEST_SIZE[k]
                case[k] = intervene(e, A, t, k, d, hist)
            out.append(case)
        else:
            k = KINDS[int(rng.integers(len(KINDS)))]
            d = {"lat_shift": rng.choice([-1, 1]) * rng.uniform(0.3, 2.0),
                 "fwd_push": rng.uniform(-3.0, 7.0),
                 "yaw_push": rng.choice([-1, 1]) * rng.uniform(0.2, 1.6)}[k]
            r = intervene(e, A, t, k, float(d), hist)
            if r is not None:
                out.append({"kind": k, "d": float(d), "hist": r[0], "acts": A[t:t + H], "C": r[1]})
    print("episode", e, len(out), "cases, replay mismatches", n_mis, flush=True)
    return out, n_mis


def log_episode(e):
    """replay logged episode e in full, recording the extended state (the rich part checked against the log)."""
    Z, A = G["Zs"][e], G["As"][e]
    env = C.make_env()
    C.reset_track(env, SEED0 + e)
    for _ in range(C.SKIP_START):
        env.step(np.zeros(3, np.float32))
    S = [ext_state(env)]
    for a in A:
        ok = CF.act(env, a)
        S.append(ext_state(env))                 # the log keeps the state after the final (ending) step too
        if not ok:
            break
    env.close()
    S = np.asarray(S, np.float32)
    D = Z.shape[1]
    err = float(np.abs(S[:, :D] - Z[:len(S)]).max())
    print("episode", e, len(S), "states, max diff to log", round(err, 6), flush=True)
    return S, err


def log(a):
    """data/states_ext_obst.npz: the logged episodes with the extended state (same layout as the rich-state file)."""
    z = np.load(a.states)
    Zs, As, Rs = C.load_latents(a.states)
    G.update(Zs=Zs, As=As)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(log_episode, range(a.max_eps or len(Zs)))
    bad = [e for e, (S, err) in enumerate(parts) if err > 1e-3 or len(S) != len(Zs[e])]
    assert not bad, f"replays differ from the log: episodes {bad[:10]}"
    n = len(parts)
    np.savez_compressed(a.out, z=np.concatenate([p[0] for p in parts]), actions=np.concatenate(As[:n]),
                        rewards=np.concatenate(Rs[:n]), n_act=z["n_act"][:n],
                        names=np.asarray(list(z["names"]) + EXTRA_NAMES))
    print("saved", a.out, "max diff", max(p[1] for p in parts), flush=True)


def collect(a):
    Zs, As, _ = C.load_latents(a.states)
    names = list(np.load(a.states)["names"]) if "names" in np.load(a.states).files else C.RICH_NAMES
    G.update(Zs=Zs, As=As, names=names, H=a.H, split=a.split, per_ep=a.per_ep, ext=len(names) > len(C.RICH_NAMES))
    eps = range(a.n_train, len(Zs)) if a.split == "test" else range(a.n_train)
    if a.max_eps:
        eps = list(eps)[:a.max_eps]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(work, eps)
    cases = sum((p[0] for p in parts), [])
    n_mis = sum(p[1] for p in parts)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.split == "test":
        D = cases[0]["hist"].shape[1]
        sav = {"hist": np.asarray([c["hist"] for c in cases]), "acts": np.asarray([c["acts"] for c in cases]),
               "F": np.asarray([c["F"] for c in cases])}
        for k in KINDS:
            ok = np.array([c[k] is not None for c in cases])
            sav[k + "_ok"] = ok
            sav[k + "_hist"] = np.asarray([c[k][0] if c[k] is not None else np.zeros((KMAX, D)) for c in cases])
            sav[k + "_C"] = np.asarray([c[k][1] if c[k] is not None else np.zeros((a.H, D)) for c in cases])
    else:
        sav = {"kind": np.asarray([c["kind"] for c in cases]), "d": np.asarray([c["d"] for c in cases]),
               "hist": np.asarray([c["hist"] for c in cases]), "acts": np.asarray([c["acts"] for c in cases]),
               "C": np.asarray([c["C"] for c in cases])}
    np.savez_compressed(a.out, names=np.asarray(names), replay_mismatches=n_mis, **sav)
    print("saved", len(cases), "cases to", a.out, "replay mismatches", n_mis, flush=True)


# ------------------------------------------------------------------------------------------------ world model
def windows(S, A, L):
    """one sequence: states S (T+1, D), actions A (T, 3), A[i] taken at S[i] -> windows (history KMAX states ending
    at t, actions t..t+L-1, states t+1..t+L) for t = KMAX-1 .. T-L."""
    idx = range(KMAX - 1, len(A) - L + 1)
    return ([S[t - KMAX + 1:t + 1] for t in idx], [A[t:t + L] for t in idx], [S[t + 1:t + L + 1] for t in idx])


class WM:
    """MLP on (s_t, s_{t-1}, .., s_{t-K+1}, a_t) -> s_{t+1} - s_t (same width as the planner's MLP)."""
    def __init__(self, K, D, seed):
        import torch
        import torch.nn as nn
        self.torch, self.K, self.D = torch, K, D
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(K * D + 3, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                 nn.Linear(256, D))

    def stats(self, Hs, As, Fs):
        X = np.concatenate([Hs[:, ::-1][:, :self.K].reshape(len(Hs), -1), As[:, 0]], 1)
        Y = Fs[:, 0] - Hs[:, -1]
        t = lambda v: self.torch.as_tensor(v, dtype=self.torch.float32)  # noqa: E731
        self.mx, self.sx = t(X.mean(0)), t(X.std(0) + 1e-6)
        self.my, self.sy = t(Y.mean(0)), t(Y.std(0) + 1e-6)

    def rollout(self, h, acts):
        """h (B, KMAX, D) history (oldest first), acts (B, L, 3) -> predicted states (B, L, D)."""
        torch = self.torch
        h = h[:, -self.K:]
        out = []
        for i in range(acts.shape[1]):
            x = torch.cat([h.flip(1).reshape(len(h), -1), acts[:, i]], 1)
            s = h[:, -1] + self.net((x - self.mx) / self.sx) * self.sy + self.my
            out.append(s)
            h = torch.cat([h[:, 1:], s[:, None]], 1)
        return torch.stack(out, 1)

    def fit(self, Hs, As, Fs, sd, seed, max_epochs=200, patience=15, bs=512):
        torch = self.torch
        self.stats(Hs, As, Fs)
        t = lambda v: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32)  # noqa: E731
        Hs, As, Fs, w = t(Hs), t(As), t(Fs), t(1.0 / sd)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(Hs), generator=g)
        va, tr = perm[:len(perm) // 10], perm[len(perm) // 10:]
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_of = lambda b: (((self.rollout(Hs[b], As[b]) - Fs[b]) * w) ** 2).mean()  # noqa: E731
        best, best_state, bad = np.inf, None, 0
        for ep in range(max_epochs):
            self.net.train()
            for b in tr[torch.randperm(len(tr), generator=g)].split(bs):
                loss = loss_of(b)
                opt.zero_grad(); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(np.mean([loss_of(b).item() for b in va.split(4096)]))
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: x.clone() for k, x in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        self.net.load_state_dict(best_state)
        self.val, self.epochs = best, ep + 1
        return self

    def predict(self, h, acts):
        torch = self.torch
        with torch.no_grad():
            return self.rollout(torch.as_tensor(h, dtype=torch.float32),
                                torch.as_tensor(acts, dtype=torch.float32)).numpy().astype(np.float64)


def evaluate(a):
    import torch
    torch.set_num_threads(a.threads)
    Zs, As, _ = C.load_latents(a.states)
    names = list(np.load(a.states)["names"]) if "names" in np.load(a.states).files else C.RICH_NAMES
    cols = list(range(len(names) if a.ext else len(C.RICH_NAMES)))     # --ext 0: the rich state only
    Zs = [z[:, cols] for z in Zs]
    dims = [j for j, n in enumerate(names[:len(C.RICH_NAMES)]) if n != "on_grass"]  # scored: the rich variables
    sd = np.concatenate(Zs[:a.n_train]).std(0) + 1e-6
    Hs, Ac, Fu = [], [], []
    for e in range(a.n_log or a.n_train):                            # logged driving
        h, ac, f = windows(Zs[e].astype(np.float64), As[e], a.steps)
        Hs += h; Ac += ac; Fu += f
    n_log, n_aug = len(Hs), 0
    if a.aug:                                                        # pushed driving (training episodes only)
        z = np.load(a.aug)
        keep = np.isin(z["kind"], a.aug_kinds)
        for h0, ac0, c0 in zip(z["hist"][keep][:, :, cols], z["acts"][keep], z["C"][keep][:, :, cols]):
            S = np.concatenate([h0, c0])                             # KMAX history + H states
            A = np.concatenate([np.zeros((KMAX - 1, 3), np.float32), ac0])   # actions in the history: not used
            h, ac, f = windows(S, A, a.steps)
            Hs += h; Ac += ac; Fu += f
        n_aug = len(Hs) - n_log
    Hs, Ac, Fu = np.asarray(Hs), np.asarray(Ac, np.float32), np.asarray(Fu)
    print(f"K={a.K} steps={a.steps} aug={bool(a.aug)} kinds={a.aug_kinds if a.aug else '-'}: "
          f"{n_log} logged + {n_aug} pushed windows", flush=True)
    m = WM(a.K, Hs.shape[2], a.seed).fit(Hs, Ac, Fu, sd, a.seed, max_epochs=a.max_epochs)
    print("trained:", m.epochs, "epochs, val loss", round(m.val, 4), flush=True)

    T = {k: (v[..., cols] if k.endswith(("hist", "_C")) or k == "F" else v) for k, v in np.load(a.test).items()}
    H = T["acts"].shape[1]
    Fh = m.predict(T["hist"], T["acts"])
    hs = [h for h in (1, 3, 5, 10) if h <= H]
    fac = np.linalg.norm((Fh - T["F"])[:, :, dims] / sd[dims], axis=2)
    out = {"ext": bool(a.ext), "K": a.K, "steps": a.steps, "aug": a.aug or None, "aug_kinds": a.aug_kinds if a.aug else None,
           "seed": a.seed, "n_log_windows": n_log, "n_aug_windows": n_aug, "epochs": m.epochs, "val_loss": m.val,
           "factual_err_median": {h: float(np.median(fac[:, h - 1])) for h in hs}, "kinds": {}}
    for k in KINDS:
        ok = T[k + "_ok"]
        Ch = m.predict(T[k + "_hist"][ok], T["acts"][ok])
        E = (T[k + "_C"][ok] - T["F"][ok])[:, :, dims] / sd[dims]
        Eh = (Ch - Fh[ok])[:, :, dims] / sd[dims]
        B = ((T[k + "_hist"][ok][:, -1] - T["hist"][ok][:, -1])[:, dims] / sd[dims])[:, None].repeat(H, 1)
        nE = np.linalg.norm(E, axis=2) + 1e-9
        rel, relb = np.linalg.norm(Eh - E, axis=2) / nE, np.linalg.norm(B - E, axis=2) / nE
        cos = (Eh * E).sum(2) / (np.linalg.norm(Eh, axis=2) * nE + 1e-9)
        out["kinds"][k] = {"n": int(ok.sum()),
                           "rel_err_median": {h: float(np.median(rel[:, h - 1])) for h in hs},
                           "rel_err_persist_median": {h: float(np.median(relb[:, h - 1])) for h in hs},
                           "direction_cos_median": {h: float(np.median(cos[:, h - 1])) for h in hs}}
        print(f"  {k:10s} n={int(ok.sum())} rel. effect error",
              {h: round(out['kinds'][k]['rel_err_median'][h], 3) for h in hs}, "persistence",
              {h: round(out['kinds'][k]['rel_err_persist_median'][h], 3) for h in hs}, flush=True)
    print("  factual error (std units)", {h: round(out["factual_err_median"][h], 3) for h in hs}, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["log", "collect", "eval"])
    p.add_argument("--states", default="data/states_truerich_obst.npz")
    p.add_argument("--n_train", type=int, default=270)
    p.add_argument("--H", type=int, default=10)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["test", "train"], default="test")      # collect
    p.add_argument("--per_ep", type=int, default=10)
    p.add_argument("--max_eps", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--test", default="results/counterfactual/whatif_test.npz")  # eval
    p.add_argument("--K", type=int, default=2, choices=[1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--aug", default="")
    p.add_argument("--aug_kinds", nargs="+", default=KINDS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ext", type=int, default=0)       # 1: the world model also sees / predicts the hidden physics
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max_epochs", type=int, default=200)
    p.add_argument("--n_log", type=int, default=0)   # smoke: use only this many logged training episodes
    a = p.parse_args()
    {"log": log, "collect": collect, "eval": evaluate}[a.mode](a)
