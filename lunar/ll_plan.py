"""World model, planner, fast student and evaluation for LunarLander.

train_wm : MLP world model (s_t, s_{t-1}, a_t) -> s_{t+1} - s_t on the SIMULATOR states of the offline data.
drive    : episodes on test (or tuning) seeds with a controller (planner | policy | expert) and a state source
           (true | reader:<dir>), standard or --recolour; writes {"episodes": [...]} json.
label    : DAgger labelling on training seeds: the teacher (planner_true | planner | expert) labels, the executed action
           is the teacher's in iteration 0 and the student's (prob. 1 - beta) afterwards; the student input is the
           state from --state (read state).
train_st : trains the student MLP on all labels of iterations <= it.

Planner: CEM over action sequences (P decisions), reward = gymnasium's reward shaping difference minus fuel along the
predicted states, -100 for leaving the screen, and a data-support penalty lam * max(0, d_nn / d_ref - 1) per step.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib
L = importlib.import_module(os.environ.get("GAME", "ll_common"))   # ll_common | rc_common

D = len(L.STATE_NAMES)


def load_transitions(dirs):
    """dirs: one directory or several separated by commas."""
    X, Y = [], []
    paths = [p for d in dirs.split(",") for p in sorted(glob.glob(os.path.join(d, "ep_[0-9][0-9][0-9][0-9].npz")))]
    for p in paths:
        z = np.load(p)
        S, A = z["states"].astype(np.float64), z["actions"].astype(np.float64)
        if len(A) < 2:
            continue
        sp = np.concatenate([S[:1], S[:-2]])                 # s_{t-1} for t = 0..T-1 (s_{-1} = s_0)
        X.append(np.concatenate([S[:-1], sp, A], 1)); Y.append(S[1:] - S[:-1])
    return np.concatenate(X), np.concatenate(Y)


def load_sequences(dirs):
    """per episode: states (T+1, D), actions (T, 2) as float64."""
    paths = [p for d in dirs.split(",") for p in sorted(glob.glob(os.path.join(d, "ep_[0-9][0-9][0-9][0-9].npz")))]
    out = []
    for p in paths:
        z = np.load(p)
        if len(z["actions"]) >= 2:
            out.append((z["states"].astype(np.float64), z["actions"].astype(np.float64)))
    return out


def ms_windows(seqs, L):
    """windows of L decisions: (s_t, s_{t-1}, a_t..a_{t+L-1}, s_{t+1}..s_{t+L}), s_{-1} = s_0 as in load_transitions."""
    S0, SP, A, F = [], [], [], []
    for S, Ac in seqs:
        for t in range(0, len(Ac) - L + 1):
            S0.append(S[t]); SP.append(S[max(t - 1, 0)]); A.append(Ac[t:t + L]); F.append(S[t + 1:t + L + 1])
    return np.asarray(S0), np.asarray(SP), np.asarray(A), np.asarray(F)


def rollout_err(net, st, seqs, L, ss):
    """open-loop error of the world model on whole windows: median over windows of the standardised state error at
    decisions 1, L/2, L (the planner chains its own predictions in the same way)."""
    import torch
    S0, SP, A, F = (torch.as_tensor(v, dtype=torch.float32) for v in ms_windows(seqs, L))
    with torch.no_grad():
        P = ms_rollout(net, st, S0, SP, A)
    e = (((P - F) / torch.as_tensor(ss, dtype=torch.float32)) ** 2).sum(-1).sqrt().numpy()
    return {h: float(np.median(e[:, h - 1])) for h in sorted({1, max(1, L // 2), L})}


def ms_rollout(net, st, s, sp, A):
    """chain the world model over A (B, L, 2) from (s, sp) -> predicted states (B, L, D) (differentiable)."""
    import torch
    xm, xs, ym, ys = st
    out = []
    for t in range(A.shape[1]):
        s2 = s + net((torch.cat([s, sp, A[:, t]], -1) - xm) / xs) * ys + ym
        out.append(s2); sp, s = s, s2
    return torch.stack(out, 1)


class WorldModel:
    def __init__(self, path, dev="cpu", n_ref=5000):
        import torch
        z = torch.load(path, map_location=dev, weights_only=False)
        self.torch, self.dev = torch, dev
        self.net = mlp(2 * D + 2, D, z["hidden"]).to(dev); self.net.load_state_dict(z["net"]); self.net.eval()
        for k in ("xm", "xs", "ym", "ys"):
            setattr(self, k, torch.as_tensor(z[k], dtype=torch.float32, device=dev))
        ref = torch.as_tensor(z["ref"], dtype=torch.float32, device=dev)             # standardised pool inputs (shuffled)
        self.ref = ref[:n_ref]                    # subset for speed; d_ref recomputed for the subset (95% quantile of the
        q = ref[n_ref:n_ref + 2000]               # nearest-neighbour distance of held-out pool inputs to the subset)
        self.d_ref = float(torch.quantile(torch.cdist(q, self.ref).min(1).values, 0.95)) if len(q) else float(z["d_ref"])

    def step(self, s, sp, a):
        x = (self.torch.cat([s, sp, a], -1) - self.xm) / self.xs
        return s + self.net(x) * self.ys + self.ym, x

    def support(self, x):
        """nearest-neighbour distance of standardised inputs to the pool (subset), relative to d_ref."""
        return self.torch.cdist(x, self.ref).min(1).values / self.d_ref


def mlp(i, o, h):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def train_wm(a):
    import torch
    torch.manual_seed(a.seed)
    X, Y = load_transitions(a.data)
    xm, xs, ym, ys = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6
    Xt = torch.as_tensor((X - xm) / xs, dtype=torch.float32); Yt = torch.as_tensor((Y - ym) / ys, dtype=torch.float32)
    rng = np.random.default_rng(a.seed)
    va = rng.random(len(X)) < 0.05
    net = mlp(2 * D + 2, D, a.hidden)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    tr = np.where(~va)[0]
    for ep in range(a.epochs):
        for idx in np.array_split(rng.permutation(tr), max(1, len(tr) // 512)):
            loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 9 or ep == a.epochs - 1:
            with torch.no_grad():
                v = ((net(Xt[va]) - Yt[va]) ** 2).mean(0).numpy()
            print(f"epoch {ep + 1}: val mse per dim {np.round(v, 4)}", flush=True)
    if a.ms > 1:          # multi-step training: fine-tune on the model's own chained predictions over a.ms decisions
        seqs = load_sequences(a.data)
        ss = np.concatenate([S for S, _ in seqs]).std(0) + 1e-6
        st = tuple(torch.as_tensor(v, dtype=torch.float32) for v in (xm, xs, ym, ys))
        val = load_sequences(a.ms_val) if a.ms_val else []
        if val:
            print("open-loop error on", a.ms_val, "before:", rollout_err(net, st, val, a.ms, ss), flush=True)
        S0, SP, A, F = (torch.as_tensor(v, dtype=torch.float32) for v in ms_windows(seqs, a.ms))
        w = torch.as_tensor(1.0 / ss, dtype=torch.float32)
        opt = torch.optim.Adam(net.parameters(), a.ms_lr)
        for ep in range(a.ms_epochs):
            for idx in np.array_split(rng.permutation(len(S0)), max(1, len(S0) // 512)):
                loss = (((ms_rollout(net, st, S0[idx], SP[idx], A[idx]) - F[idx]) * w) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            if ep % 10 == 9 or ep == a.ms_epochs - 1:
                msg = f"multi-step epoch {ep + 1}: train loss {loss.item():.4f}"
                if val:
                    msg += f", open-loop error {rollout_err(net, st, val, a.ms, ss)}"
                print(msg, flush=True)
    ref = (X - xm) / xs
    ref = ref[rng.choice(len(ref), min(a.n_ref, len(ref)), replace=False)]
    sub = torch.as_tensor(ref[:2000], dtype=torch.float32)
    d = torch.cdist(sub, torch.as_tensor(ref, dtype=torch.float32)).topk(2, largest=False).values[:, 1]
    d_ref = float(np.quantile(d.numpy(), 0.95))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"net": net.state_dict(), "hidden": a.hidden, "xm": xm, "xs": xs, "ym": ym, "ys": ys,
                "ref": ref.astype(np.float32), "d_ref": d_ref}, a.out)
    print(f"saved {a.out}: {len(X)} transitions, d_ref {d_ref:.3f}")


class CEM:
    def __init__(self, wm, rng, P=15, n_cand=128, n_iter=5, n_elite=12, lam=10.0, time_pen=0.0, land_bonus=0.0,
                 value=None, value_w=1.0):
        self.wm, self.rng, self.P, self.n, self.it, self.ne, self.lam = wm, rng, P, n_cand, n_iter, n_elite, lam
        self.time_pen, self.land_bonus = time_pen, land_bonus      # planning-only terms (not part of the env return)
        self.mean = np.zeros((P, 2))
        self.vnet, self.value_w = None, value_w
        if value:                     # terminal value: the critic trained in imagination (imagine_ac.py, critic.pt)
            T = wm.torch
            z = T.load(value, map_location="cpu", weights_only=False)
            self.vnet = mlp(2 * D, 1, z["hidden"]); self.vnet.load_state_dict(z["net"]); self.vnet.eval()
            self.vm = T.as_tensor(np.asarray(z["m"], np.float32)); self.vs = T.as_tensor(np.asarray(z["s"], np.float32))
            self.vscale, self.gamma = float(z["vscale"]), float(z["gamma"])

    def value(self, s, sp, A):
        T = self.wm.torch
        n = len(A)
        S = T.as_tensor(np.repeat(s[None], n, 0), dtype=T.float32)
        SP = T.as_tensor(np.repeat(sp[None], n, 0), dtype=T.float32)
        At = T.as_tensor(A, dtype=T.float32)
        R = np.zeros(n)
        alive = np.ones(n, bool)
        with T.no_grad():
            for t in range(self.P):
                S2, x = self.wm.step(S, SP, At[:, t])
                s_np, s2_np = S.numpy(), S2.numpy()
                r, out = L.plan_reward(s_np, s2_np, A[:, t])
                r = r - self.lam * np.maximum(0.0, self.wm.support(x).numpy() - 1.0)
                r -= self.time_pen
                if self.land_bonus:      # both legs predicted on the ground, nearly at rest
                    r += self.land_bonus * ((np.minimum(s2_np[:, 6], s2_np[:, 7]) > 0.5)
                                            & (np.hypot(s2_np[:, 2], s2_np[:, 3]) < 0.1))
                R += np.where(alive, r, 0.0)
                alive &= ~out
                SP, S = S, S2
            if self.vnet is not None:     # value beyond the horizon (discounted as in the critic's training)
                V = self.vnet((T.cat([S, SP], -1) - self.vm) / self.vs)[:, 0].numpy() * self.vscale
                R += np.where(alive, self.value_w * self.gamma ** self.P * V, 0.0)
        return R

    def act(self, s, sp):
        mean = np.concatenate([self.mean[1:], self.mean[-1:]])
        std = np.full((self.P, 2), 0.5)
        for _ in range(self.it):
            A = np.clip(mean + std * self.rng.standard_normal((self.n, self.P, 2)), -1, 1)
            A[0] = np.clip(mean, -1, 1)
            v = self.value(s, sp, A)
            el = A[np.argsort(-v)[:self.ne]]
            mean, std = el.mean(0), el.std(0) + 0.05
        self.mean = mean
        return np.clip(mean[0], -1, 1).astype(np.float32)


class Policy:
    def __init__(self, path):
        import torch
        z = torch.load(path, map_location="cpu", weights_only=False)
        self.torch = torch
        self.net = mlp(2 * D, 2, z["hidden"]); self.net.load_state_dict(z["net"]); self.net.eval()
        self.m, self.s = z["m"], z["s"]

    def act(self, s, sp):
        x = (np.concatenate([s, sp]) - self.m) / self.s
        with self.torch.no_grad():
            return np.tanh(self.net(self.torch.as_tensor(x[None], dtype=self.torch.float32)).numpy()[0]).astype(np.float32)


class StateSource:
    """true: simulator state; reader:<dir>: fine-tuned reader on (previous | current) frame. true_vars (diagnostic):
    state variables taken from the simulator instead of the reader."""
    def __init__(self, spec, true_vars="", fuse=None):
        self.reader = None
        self.fuser = None
        if fuse:                                    # velocities fused from the reader's recent outputs (vel_fuse.py)
            import vel_fuse
            self.fuser = vel_fuse.Fuser(fuse)
        self.tidx = [L.STATE_NAMES.index(v) for v in true_vars.split(",") if v]
        if spec.startswith("reader:"):
            import ll_reader
            self.reader = ll_reader.Reader(spec.split(":", 1)[1])

    def reset(self, f):
        self.prev = f
        if self.reader is not None:
            self.reader.reset(f)
        if self.fuser is not None:
            self.fuser.reset()

    def __call__(self, s_true, f):
        if self.reader is None:
            return np.asarray(s_true, np.float32)
        s = np.array(self.reader.step(f), np.float32)
        if self.fuser is not None:
            s = self.fuser(s)
        self.prev = f
        if self.tidx:
            s[self.tidx] = np.asarray(s_true, np.float32)[self.tidx]
        return s


def run_episode(env, seed, ctrl, src, recolour, max_dec, teacher=None, tsrc=None, beta=1.0, rng=None, video=None):
    """one episode. ctrl acts on src states. If teacher is given, it labels every step from tsrc states (or src) and
    its action is executed with probability beta (DAgger). video: a list that receives every frame (for videos).
    Returns info dict and labels."""
    s_true, _ = env.reset(seed=seed)
    cols = L.recolour_colours(seed) if recolour else None
    need_frames = src.reader is not None or video is not None
    f = L.frame(env, cols) if need_frames else None
    if video is not None:
        video.append(f)
    src.reset(f)
    s = src(s_true, f); sp = s.copy()
    ts, tsp = (s_true.astype(np.float32), s_true.astype(np.float32)) if tsrc == "true" else (None, None)
    ret, done, n, landed, t0 = 0.0, False, 0, False, time.time()
    lab = {"s": [], "sp": [], "a": []}
    while not done and n < max_dec:
        if teacher is not None:
            at = teacher(ts, tsp, s_true) if tsrc == "true" else teacher(s, sp, s_true)
            lab["s"].append(s); lab["sp"].append(sp); lab["a"].append(at)
            a = at if (ctrl is None or rng.random() < beta) else ctrl(s, sp, s_true)
        else:
            a = ctrl(s, sp, s_true)
        s_true, r, done = L.step(env, a)
        ret += r; n += 1
        f = L.frame(env, cols) if need_frames else None
        if video is not None:
            video.append(f)
        sp, s = s, src(s_true, f)
        if tsrc == "true":
            tsp, ts = ts, s_true.astype(np.float32)
    landed = L.success(env, done)
    info = {"seed": int(seed), "ret": float(ret), "steps": n, "landed": landed, "secs": time.time() - t0}
    return info, lab


def make_ctrl(kind, a, env, rng):
    if kind == "expert":
        ex = L.Expert(env, rng, 0.0)
        return lambda s, sp, s_true: ex(s_true)
    if kind == "policy":
        pol = Policy(a.policy)
        return lambda s, sp, s_true: pol.act(s, sp)
    cem = CEM(WorldModel(a.wm), rng, a.P, a.n_cand, a.n_iter, a.n_elite, a.lam, a.time_pen, a.land_bonus,
              getattr(a, "value", ""), getattr(a, "value_w", 1.0))
    return lambda s, sp, s_true: cem.act(s, sp)


def drive(a):
    import torch
    torch.set_num_threads(a.threads)
    src = StateSource(a.state, getattr(a, "true_vars", ""), getattr(a, "fuse", None))
    res = []
    for k in a.seeds:
        env = L.make_env()
        rng = np.random.default_rng(k)
        ctrl = make_ctrl(a.controller, a, env, rng)
        vid = [] if a.save_frames else None
        info, _ = run_episode(env, a.seed0 + k, ctrl, src, a.recolour, a.max_dec, video=vid)
        env.close()
        if vid is not None:
            os.makedirs(os.path.dirname(a.save_frames) or ".", exist_ok=True)
            np.savez_compressed(a.save_frames.replace("{seed}", str(k)), frames=np.asarray(vid, np.uint8), ret=info["ret"],
                                landed=info["landed"])
        res.append(info)
        print(f"seed {k}: return {info['ret']:.1f} in {info['steps']} steps, landed {info['landed']}, "
              f"{info['secs'] / max(info['steps'], 1):.3f} s/step", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"args": vars(a), "episodes": res}, open(a.out, "w"), indent=1)


def label(a):
    import torch
    torch.set_num_threads(a.threads)
    src = StateSource(a.state, getattr(a, "true_vars", ""), getattr(a, "fuse", None))
    d = os.path.join(L.RESULTS, "distill", a.tag); os.makedirs(d, exist_ok=True)
    for k in a.seeds:
        out = os.path.join(d, f"labels_it{a.it}_seed{k}.npz")
        if os.path.exists(out):
            continue
        env = L.make_env()
        rng = np.random.default_rng(10_000 * a.it + k + 1_000_000 * a.seed)     # seed 0: the original streams
        tkind = {"planner_true": "planner", "planner": "planner", "expert": "expert"}[a.teacher]
        tc = make_ctrl(tkind, a, env, rng)
        teacher = lambda s, sp, s_true: tc(s, sp, s_true)
        student = make_ctrl("policy", argparse.Namespace(policy=a.policy), env, rng) if a.it > 0 else None
        tsrc = "true" if a.teacher == "planner_true" else None
        info, lab = run_episode(env, L.TRAIN_SEED0 + a.track0 + k, student, src, False, a.max_dec, teacher, tsrc,
                                a.beta if a.it > 0 else 1.0, rng)
        env.close()
        tmp = out + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, s=np.asarray(lab["s"]), sp=np.asarray(lab["sp"]), a=np.asarray(lab["a"]),
                            ret=info["ret"])
        os.replace(tmp, out)
        print(f"it {a.it} seed {k}: {info['steps']} labels, executed return {info['ret']:.1f}, landed {info['landed']}, "
              f"{info['secs']:.0f}s", flush=True)


def train_st(a):
    import torch
    torch.manual_seed(a.seed)
    d = os.path.join(L.RESULTS, "distill", a.tag)
    files = [f for i in range(a.it + 1) for f in sorted(glob.glob(os.path.join(d, f"labels_it{i}_seed*.npz")))
             if ".tmp" not in f]
    S = np.concatenate([np.load(f)["s"] for f in files]); SP = np.concatenate([np.load(f)["sp"] for f in files])
    A = np.concatenate([np.load(f)["a"] for f in files])
    X = np.concatenate([S, SP], 1).astype(np.float64)
    m, s = X.mean(0), X.std(0) + 1e-6
    Xt = torch.as_tensor((X - m) / s, dtype=torch.float32)
    At = torch.as_tensor(np.clip(A, -0.999, 0.999), dtype=torch.float32)
    net = mlp(2 * D, 2, a.hidden)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // 256)):
            loss = ((torch.tanh(net(Xt[idx])) - At[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    torch.save({"net": net.state_dict(), "hidden": a.hidden, "m": m, "s": s}, os.path.join(d, f"policy_it{a.it}.pt"))
    print(f"student it {a.it}: {len(X)} labels from {len(files)} files, final loss {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train_wm", "drive", "label", "train_st"])
    p.add_argument("--data", default="data/lunar/train")
    p.add_argument("--wm", default="results/lunar/wm_mlp.pt")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--n_ref", type=int, default=20000)
    p.add_argument("--ms", type=int, default=1, help="train_wm: >1 = then fine-tune on chained predictions over ms decisions")
    p.add_argument("--ms_epochs", type=int, default=60)
    p.add_argument("--ms_lr", type=float, default=3e-4)
    p.add_argument("--ms_val", default="", help="train_wm: episodes to report the open-loop error on")
    p.add_argument("--controller", default="planner", choices=["planner", "policy", "expert"])
    p.add_argument("--state", default="true", help="true | reader:<dir>")
    p.add_argument("--policy", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--seed0", type=int, default=L.TEST_SEED0)
    p.add_argument("--recolour", action="store_true")
    p.add_argument("--fuse", default=None, help="reader velocity fusion weights (vel_fuse.py npz)")
    p.add_argument("--true_vars", default="", help="diagnostic: comma-separated variables taken from the simulator")
    p.add_argument("--max_dec", type=int, default=500)
    p.add_argument("--P", type=int, default=15)
    p.add_argument("--n_cand", type=int, default=128)
    p.add_argument("--n_iter", type=int, default=5)
    p.add_argument("--n_elite", type=int, default=12)
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--time_pen", type=float, default=0.0, help="planning-only cost per decision (against hovering)")
    p.add_argument("--land_bonus", type=float, default=0.0, help="planning-only bonus per decision landed at rest")
    p.add_argument("--value", default="", help="terminal value: critic.pt of imagine_ac.py (same world model / lam)")
    p.add_argument("--value_w", type=float, default=1.0, help="weight of the terminal value")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tag", default="x")
    p.add_argument("--it", type=int, default=0)
    p.add_argument("--teacher", default="planner_true", choices=["planner_true", "planner", "expert"])
    p.add_argument("--beta", type=float, default=0.3)
    p.add_argument("--track0", type=int, default=0)
    p.add_argument("--out", default="results/lunar/drive.json")
    p.add_argument("--seed", type=int, default=0, help="training seed (train_wm, label, train_st); 0 = original runs")
    p.add_argument("--save_frames", default=None, help="drive: save every frame ({seed} in the name), for videos")
    a = p.parse_args()
    if a.cmd == "train_wm":
        a.hidden = a.hidden; train_wm(a)
    elif a.cmd == "drive":
        drive(a)
    elif a.cmd == "label":
        assert a.it == 0 or a.policy, "--policy needed for it > 0"
        label(a)
    else:
        a.hidden = 128 if a.hidden == 256 else a.hidden
        a.epochs = 30 if a.epochs == 60 else a.epochs
        train_st(a)
