"""Distil the CEM planner (teacher) into a fast policy (student) with DAgger.

  label : drive training tracks (seeds 2_000_000 + k, disjoint from the test tracks 1_000_000 + k). At
          every step the teacher plans and its action is recorded as the label for (s_t, s_{t-1}). The
          executed action is the teacher's in iteration 0 and the student's in later iterations (with
          probability beta the teacher's), so the labels cover the states the student itself visits.
          -> results/distill/<tag>/labels_it<i>_seed<k>.npz
  train : fit the student (MLP, 2 x 128, tanh head in (steer, throttle), as the planner) on all labels
          of iterations <= i -> results/distill/<tag>/policy_it<i>.pt (+ input normalisation)

The student is then evaluated with mpc_drive.py --controller policy --policy <file> (no planning).
"""
import argparse
import glob
import json
import os
import time

import numpy as np

import common as C
import dynamics as Dy
import encoders as E
from mpc_drive import CEMCtl


U_DIM = 2                                                # student acts in (steer, throttle), like the planner


def build_policy_net(in_dim, hidden=128):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, U_DIM))


def squash(raw):
    """Network output -> (steer, throttle) in [-1, 1]^2; C.to_env_action maps throttle to gas / brake."""
    import torch
    return torch.tanh(raw)


def to_u(a3):
    """Env action labels (steer, gas, brake) -> (steer, throttle = gas - brake)."""
    a3 = np.asarray(a3, np.float32)
    return np.stack([a3[:, 0], a3[:, 1] - a3[:, 2]], 1)


class Policy:
    """Student wrapper used for labelling (later iterations) and for evaluation."""
    def __init__(self, path, device=None):
        import torch
        self.torch, self.dev = torch, device or C.DEVICE
        ck = torch.load(path, map_location=self.dev, weights_only=False)
        self.mu, self.sd = ck["mu"], ck["sd"]
        self.net = build_policy_net(len(self.mu), ck["hidden"]).to(self.dev)
        self.net.load_state_dict(ck["state"]); self.net.eval()
    def act(self, s, sp):
        x = (np.concatenate([s, sp]) - self.mu) / self.sd
        with self.torch.no_grad():
            a = squash(self.net(self.torch.as_tensor(x[None], dtype=self.torch.float32, device=self.dev)))
        return C.to_env_action(a[0].cpu().numpy()).astype(np.float32), {}


def load_pool(encoder, states, n_pool_eps):
    states = states or ("data/latents.npz" if encoder == "vae" else f"data/states_{encoder}.npz")
    Zs, As, Rs = C.load_latents(states)
    n = min(n_pool_eps, len(As))
    X, Y, Ep = C.build_transitions(Zs, As, Rs, list(range(n)))
    return C.Pool(X, Y, E=Ep), X, Y, Zs[0].shape[1], np.concatenate(Zs[:n]).mean(0)


class ExpertTeacher:
    """Privileged teacher: the tuned pursuit expert (collect.EXPERT, noise 0) reading the simulator state."""
    def __init__(self, rng, env):
        from collect import EXPERT
        if C.OBST:                                        # obstacle mode: the expert that steers around the blocks
            import obstacles
            self.d = obstacles.AvoidDriver(rng, env)
        else:
            self.d = C.PursuitDriver(rng, env, noise=0.0, **EXPERT)
    def act(self, s, sp):
        return self.d(), {}


def label(a):
    enc = E.make_encoder(a.encoder, a.vae)
    pool, X, Y, D, fb = load_pool(a.encoder, a.states, a.n_pool_eps)
    assert D == enc.dim
    enc.fallback = fb
    student = Policy(a.policy) if a.it > 0 else None
    rew = Dy.StateReward(X, Y, D) if a.reward == "state" else None
    os.makedirs(a.dir, exist_ok=True)
    for k in a.seeds:
        out = os.path.join(a.dir, f"labels_it{a.it}_seed{k}.npz")
        if os.path.exists(out):
            print("exists", out); continue
        rng = np.random.default_rng(10_000 * a.it + k + 1_000_000 * a.seed)     # seed 0: the original streams
        env = C.make_env(domain_randomize=a.domain_randomize)
        obs = C.reset_track(env, 2_000_000 + k)
        if a.teacher == "expert":    # privileged reference: the pursuit expert (simulator state) labels, the
            teacher = ExpertTeacher(rng, env)   # student still sees only encoder states (upper bound, not our method)
        else:   # world-model teacher: CEM planner over the dynamics model learned on the pool (--states)
            teacher = CEMCtl(Dy.make_dynamics(a.dynamics, X, Y, a.version, a.n_est, a.wm_seed), pool, D, a, rng, rew)
        for _ in range(C.SKIP_START):
            obs, *_ = env.step(np.zeros(3, np.float32))
        enc.reset()
        if hasattr(enc, "set_env"):                       # encoders that read the simulator (truerich)
            enc.set_env(env)
        tenc = None
        if a.teacher == "planner_true":   # privileged world-model teacher: the planner sees the simulator state,
            tenc = E.make_encoder("truerich")             # the student (and the labels' inputs) the encoder state
            assert tenc.dim == D, "planner_true needs a pool of simulator rich states (--states)"
            tenc.reset(); tenc.set_env(env)
            ts = tenc.encode(obs, None); tsp = ts.copy()
        s = enc.encode(obs, C.true_state(env)); sp = s.copy()
        S, SP, AT, ret, done, t0 = [], [], [], 0.0, False, time.time()
        while len(AT) < a.T and not done:
            at, _ = teacher.act(ts, tsp) if tenc is not None else teacher.act(s, sp)
            S.append(s); SP.append(sp); AT.append(at)
            if student is None or rng.random() < a.beta:
                ex = at
            else:
                ex, _ = student.act(s, sp)
            for _ in range(C.REPEAT):
                obs, r, term, trunc, _ = env.step(ex)
                ret += r + C.step_extra(env)
                if term or trunc:
                    done = True; break
            sp, s = s, enc.encode(obs, C.true_state(env))
            if tenc is not None:
                tsp, ts = ts, tenc.encode(obs, None)
        env.close()
        tmp = os.path.join(a.dir, f"tmp_{os.getpid()}_{os.path.basename(out)}")   # atomic; not matched by labels_* globs
        np.savez_compressed(tmp, s=np.asarray(S), sp=np.asarray(SP), a=np.asarray(AT), ret=ret,
                            secs=time.time() - t0)
        os.replace(tmp, out)
        print(f"it {a.it} seed {k}: {len(AT)} labels, executed return {ret:.1f}, {time.time() - t0:.0f}s", flush=True)


def train(a):
    import torch
    files = [f for i in range(a.it + 1) for f in sorted(glob.glob(os.path.join(a.dir, f"labels_it{i}_seed*.npz")))]
    assert files, "no label files"
    Xs, As_ = [], []
    for f in files:
        d = np.load(f)
        Xs.append(np.concatenate([d["s"], d["sp"]], 1)); As_.append(to_u(d["a"]))
    X, A = np.concatenate(Xs).astype(np.float32), np.concatenate(As_).astype(np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    torch.manual_seed(a.seed)
    dev = C.DEVICE
    net = build_policy_net(X.shape[1], a.hidden).to(dev)
    Xt = torch.as_tensor((X - mu) / sd, device=dev); At = torch.as_tensor(A, device=dev)
    n = len(Xt); perm = torch.randperm(n, device=dev); va, tr = perm[: max(1, n // 10)], perm[max(1, n // 10):]
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, bad = np.inf, None, 0
    for ep in range(500):
        net.train()
        for b in tr[torch.randperm(len(tr), device=dev)].split(256):
            loss = ((squash(net(Xt[b])) - At[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = ((squash(net(Xt[va])) - At[va]) ** 2).mean().item()
        if v < best - 1e-5:
            best, bad, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
    out = os.path.join(a.dir, f"policy_it{a.it}.pt")
    torch.save(dict(state=best_state, mu=mu, sd=sd, hidden=a.hidden, n=n, val_mse=best, files=files), out)
    json.dump(dict(n_labels=n, val_mse=best, epochs=ep + 1, files=len(files)),
              open(os.path.join(a.dir, f"policy_it{a.it}.json"), "w"))
    print(f"trained {out}: {n} labels from {len(files)} files, val MSE {best:.4f}, {ep + 1} epochs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["label", "train"])
    p.add_argument("--tag", required=True, help="results/distill/<tag>")
    p.add_argument("--it", type=int, default=0)
    p.add_argument("--policy", default=None, help="student of the previous iteration (label, it > 0)")
    p.add_argument("--beta", type=float, default=0.3, help="P(execute teacher action) in iterations > 0")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--hidden", type=int, default=128)
    # teacher (same meaning and defaults as mpc_drive.py)
    p.add_argument("--encoder", default="vae")
    p.add_argument("--states", default=None)
    p.add_argument("--dynamics", default="tabpfn")
    p.add_argument("--strategy", default="trajretrieval")
    p.add_argument("--version", default="v3.5-fast")
    p.add_argument("--n_est", type=int, default=1)
    p.add_argument("--H", type=int, default=200)
    p.add_argument("--P", type=int, default=10)
    p.add_argument("--n_cand", type=int, default=64)
    p.add_argument("--n_iter", type=int, default=6)          # tuned (tune2, tracks 100-105)
    p.add_argument("--n_elite", type=int, default=8)
    p.add_argument("--traj_stride", type=int, default=3)
    p.add_argument("--T", type=int, default=250)
    p.add_argument("--n_pool_eps", type=int, default=40)
    p.add_argument("--domain_randomize", action="store_true")
    p.add_argument("--action3", action="store_true")
    p.add_argument("--reward", default="state", choices=["state", "model"])
    p.add_argument("--pessimism", type=float, default=30.0)   # tuned
    p.add_argument("--c_road", type=float, default=0.0)       # explicit rich-state planning costs (mpc_drive.CEMCtl)
    p.add_argument("--c_obst", type=float, default=0.0)
    p.add_argument("--prior_k", type=int, default=8)            # tuned
    p.add_argument("--teacher", default="planner", choices=["planner", "planner_true", "expert"],
                   help="planner: our world-model CEM planner on the encoder state; planner_true: the same planner "
                        "on the simulator rich state (privileged world-model teacher); expert: privileged pursuit expert")
    p.add_argument("--vae", default="models/vae.pt")
    p.add_argument("--seed", type=int, default=0, help="training seed (labelling noise, student init); 0 = original runs")
    p.add_argument("--wm_seed", type=int, default=0, help="training seed of the teacher's MLP world model")
    a = p.parse_args()
    a.dir = os.path.join("results", "distill", a.tag)
    if a.cmd == "label":
        assert a.it == 0 or a.policy, "--policy is required for iterations > 0"
        label(a)
    else:
        train(a)
