"""Closed-loop CarRacing with CEM planning on encoder states and an interchangeable dynamics model.

Per control step (action repeat C.REPEAT frames):
  1. encode the current frame -> s_t with the chosen encoder (vae / true / florence2-* / qwen3vl-*)
  2. context: H pool transitions nearest to the current input and to points along the path predicted for
     the previous plan (trajretrieval), current input only (retrieval), or random
  3. CEM over action sequences of length P, warm-started from the shifted previous plan; each of the
     P * n_iter calls predicts (ds, r) for all n_cand candidates in one call of the dynamics model
  4. execute the first action; planning return = sum of predicted rewards
Optionally the test tracks use CarRacing's domain_randomize (colours never seen in the data).
Logs per-step wall time (context / planning / encoding), true return, steps, tiles visited, grass time.
"""
import argparse
import json
import os
import time

import numpy as np

import common as C
import dynamics as Dy
import encoders as E


class RandomCtl:
    def __init__(self, rng): self.d = C.RandomDriver(rng)
    def act(self, *_): return self.d(), {}


class CEMCtl:
    def __init__(self, model, pool, D, args, rng, reward=None):
        self.m, self.pool, self.D, self.a, self.rng = model, pool, D, args, rng
        self.rew = reward                                 # StateReward, or None: dynamics model r column
        self.lam = getattr(args, "pessimism", 0.0)        # conservatism: penalty for leaving the data support
        self.d_ref = pool.nn_ref() if self.lam > 0 else None
        if getattr(args, "action3", False):               # ablation: free 3-d (steer, gas, brake)
            self.lo, self.hi = C.ACT_LOW, C.ACT_HIGH
            self.mean, self.std0 = np.tile([0.0, 0.5, 0.0], (args.P, 1)), np.array([0.6, 0.4, 0.2])
        else:                                             # default: (steer, throttle), see C.to_env_action
            self.lo, self.hi = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
            self.mean, self.std0 = np.tile([0.0, 0.5], (args.P, 1)), np.array([0.6, 0.5])
        self.prev_path = None
        self.vnet = None
        if getattr(args, "value", ""):                    # terminal value: dream.py's critic (critic.pt, same world model)
            import torch
            z = torch.load(args.value, map_location="cpu", weights_only=False)
            self.vnet = torch.nn.Sequential(torch.nn.Linear(2 * D, z["hidden"]), torch.nn.SiLU(),
                                            torch.nn.Linear(z["hidden"], z["hidden"]), torch.nn.SiLU(),
                                            torch.nn.Linear(z["hidden"], 1))
            self.vnet.load_state_dict(z["state"]); self.vnet.eval()
            self.vmu, self.vsd, self.vscale, self.vgamma = z["mu"], z["sd"], float(z["vscale"]), float(z["gamma"])
            self.value_w, self.torch = float(getattr(args, "value_w", 1.0)), torch
        # explicit costs written in the interpretable (rich) state; only for rich-state planners
        self.c_road, self.c_obst = getattr(args, "c_road", 0.0), getattr(args, "c_obst", 0.0)
        if self.c_road > 0 or self.c_obst > 0:
            assert D == len(C.RICH_NAMES), "--c_road / --c_obst need a rich-state world model"
            assert self.c_obst == 0 or C.OBST, "--c_obst needs obstacle mode (CR_OBST=1)"

    def state_cost(self, S1):
        """per-step cost of predicted rich states S1 (n, D): road = relu(|offset| - 0.8) (offset in half-widths, 1 =
        road edge); obstacle = overlap of the next block with the car, relu(1 - |lat| / 3.2) * relu(1 - |fwd - 0| / 4.2)
        (block half-size 2 + car half-width 1.2 / half-length 2.2, car frame)."""
        c = np.zeros(len(S1))
        if self.c_road > 0:
            c += self.c_road * np.maximum(np.abs(S1[:, 0]) - 0.8, 0.0)
        if self.c_obst > 0:
            fwd, lat = S1[:, 9], S1[:, 10]
            c += self.c_obst * np.maximum(1 - np.abs(lat) / 3.2, 0.0) * np.maximum(1 - np.abs(fwd) / 4.2, 0.0)
        return c

    def context(self, x0):
        a = self.a
        if a.strategy == "random":
            return self.pool.random(a.H, self.rng)
        if a.strategy == "retrieval" or self.prev_path is None:     # current state only
            Q = [x0]
        else:                                                        # + points along the previous plan
            Q = [x0] + list(self.prev_path[1::a.traj_stride])
        return self.pool.nearest_union(np.asarray(Q), a.H)

    def rollout(self, s, sp, A):
        """A: (n, P, u_dim) planner actions -> predicted returns (n,) (-inf if diverged), model inputs along
        each path (n, P, in_dim). The model always sees env actions (C.to_env_action)."""
        n, D = len(A), self.D
        A = C.to_env_action(A)
        S, SP, R = np.repeat(s[None], n, 0), np.repeat(sp[None], n, 0), np.zeros(n)
        path = []
        for h in range(A.shape[1]):
            X = C.make_input(S, SP, A[:, h])
            if self.lam > 0:                              # MOPO / MOReL-style pessimism, encoder-agnostic
                R -= self.lam * np.maximum(self.pool.nn_dist(X) / self.d_ref - 1.0, 0.0)
            out = np.array(self.m.predict(X), dtype=np.float64)
            bad = ~np.isfinite(out).all(1)                   # diverged prediction: stop it, never select it
            out[bad] = 0.0
            S1 = S + out[:, :D]
            R += self.rew.predict(S1, S) if self.rew is not None else out[:, D]
            if self.c_road > 0 or self.c_obst > 0:
                R -= self.state_cost(S1)
            SP, S = S, S1
            R[bad] = -np.inf
            path.append(X)
        if self.vnet is not None:                         # value beyond the horizon (discounted as in its training)
            f = (np.hstack([S, SP]) - self.vmu) / self.vsd
            with self.torch.no_grad():
                V = self.vnet(self.torch.as_tensor(np.nan_to_num(f), dtype=self.torch.float32))[:, 0].numpy() * self.vscale
            R = R + self.value_w * self.vgamma ** A.shape[1] * V
        return R, np.stack(path, 1)

    def act(self, s, sp):
        a, t0 = self.a, time.time()
        x0 = C.make_input(s, sp, C.to_env_action(self.mean[0]))
        ci = self.context(x0)
        self.m.fit(self.pool.X[ci], self.pool.Y[ci])
        t1 = time.time()
        mean, std = self.mean.copy(), np.tile(self.std0, (a.P, 1))
        best, best_R, best_path = None, -np.inf, None
        k = getattr(a, "prior_k", 0)
        prior = None
        if k > 0:                                         # retrieval action prior: what the data driver did next
            seqs = self.pool.action_seqs(self.pool.nearest_union(x0[None], k), a.P, self.D)
            prior = seqs if mean.shape[1] == 3 else np.stack([seqs[..., 0], seqs[..., 1] - seqs[..., 2]], -1)
        for it in range(a.n_iter):
            A = mean + std * self.rng.normal(size=(a.n_cand,) + mean.shape)
            A[0] = mean                                   # keep the current mean as a candidate
            if it == 0 and prior is not None:
                A[1: 1 + len(prior)] = prior[: a.n_cand - 1]
            A = np.clip(A, self.lo, self.hi)
            R, paths = self.rollout(s, sp, A)
            el = np.argsort(-R)[: a.n_elite]
            el = el[np.isfinite(R[el])]                   # never refit the sampler on diverged paths
            if len(el) == 0:
                continue
            if R[el[0]] > best_R:
                best_R, best, best_path = R[el[0]], A[el[0]].copy(), paths[el[0]]
            mean, std = A[el].mean(0), A[el].std(0) + 0.05
        t2 = time.time()
        if best is None:                                  # every candidate diverged: keep the warm start
            best, best_path = np.clip(self.mean, self.lo, self.hi), None
        self.prev_path = best_path
        self.mean = np.vstack([best[1:], best[-1:]])      # warm start for the next step
        return C.to_env_action(best[0]).astype(np.float32), dict(ctx_s=t1 - t0, plan_s=t2 - t1, pred_R=float(best_R))


def smooth_state(s_prev, s_new, alpha):
    """alpha * previous (smoothed) reading + (1 - alpha) * new reading; angle variables (rich state indices 1-5:
    heading, ang3..ang20) are blended along the shortest arc. Only meaningful for rich-state readers."""
    s_prev, s_new = np.asarray(s_prev, np.float64), np.asarray(s_new, np.float64)
    d = s_new - s_prev
    if len(d) == len(C.RICH_NAMES):
        d[1:6] = (d[1:6] + np.pi) % (2 * np.pi) - np.pi
    out = s_prev + (1.0 - alpha) * d
    if len(d) == len(C.RICH_NAMES):
        out[1:6] = (out[1:6] + np.pi) % (2 * np.pi) - np.pi
    return out.astype(np.float32)


def perturb(obs, kind, rng):
    """test-time image changes never seen in training (the encoder sees the changed frame; the simulator is unchanged):
    noise: Gaussian pixel noise (sd 25 of 255); blur: Gaussian blur (radius 1 px of the 96 px frame)."""
    if kind == "noise":
        return np.clip(obs.astype(np.float32) + rng.normal(0, 25, obs.shape), 0, 255).astype(np.uint8)
    if kind == "blur":
        from PIL import Image, ImageFilter
        return np.asarray(Image.fromarray(obs).filter(ImageFilter.GaussianBlur(1.0)))
    if kind == "noise_med":                               # the same noise, then a 3x3 median filter before the encoder
        from PIL import Image, ImageFilter
        return np.asarray(Image.fromarray(perturb(obs, "noise", rng)).filter(ImageFilter.MedianFilter(3)))
    if kind == "med":                                     # median filter only (cost of the filter on clean frames)
        from PIL import Image, ImageFilter
        return np.asarray(Image.fromarray(obs).filter(ImageFilter.MedianFilter(3)))
    return obs


def run_episode(ctl, enc, args, seed):
    env = C.make_env(domain_randomize=args.domain_randomize)
    obs = C.reset_track(env, seed, getattr(args, "recolour", False))
    pk = getattr(args, "perturb", "none"); prng = np.random.default_rng(int(seed) + 4_444_444)
    if pk == "shape":                                     # obstacle mode: blocks drawn as triangles (same hit area)
        import obstacles
        obs = obstacles.add(env, seed, shape="tri")
        if getattr(args, "recolour", False):
            obs = obstacles.recolour(env, seed)   # recolour: same track as the standard test
                                                                         # set, new colours (obstacle mode: + blocks)
    for _ in range(C.SKIP_START):
        obs, *_ = env.step(np.zeros(3, np.float32))
    enc.reset()
    if hasattr(enc, "set_env"):                           # encoders that read the simulator (truerich)
        enc.set_env(env)
    te = time.time(); s = enc.encode(perturb(obs, pk, prng), C.true_state(env)); enc_s = [time.time() - te]
    sp = s.copy()
    ret, steps, log, done, grass = 0.0, 0, [], False, 0.0
    traj = {"z": [C.rich_state(env)], "a": [], "r": []} if getattr(args, "save_traj", None) else None
    vid = [obs.copy()] if getattr(args, "save_frames", None) else None      # what the agent sees (96x96), for videos
    while steps < args.T and not done:
        t0 = time.time()
        a, info = ctl.act(s, sp)
        dt = time.time() - t0
        r_sum = 0.0
        for _ in range(C.REPEAT):
            obs, r, term, trunc, _ = env.step(a)
            r_sum += r + C.step_extra(env)
            if term or trunc:
                done = True; break
        ret += r_sum; steps += 1
        if vid is not None:
            vid.append(obs.copy())
        st = C.true_state(env)
        grass += float(st[C.STATE_NAMES.index("on_grass")])      # python float: json cannot write np.float32
        te = time.time(); s_new = enc.encode(perturb(obs, pk, prng), st); enc_s.append(time.time() - te)
        if getattr(args, "smooth", 0.0) > 0:              # exponential smoothing of the read state over time
            s_new = smooth_state(s, s_new, args.smooth)
        sp, s = s, s_new
        if traj is not None:                              # simulator rich state, for growing the world-model data
            traj["z"].append(C.rich_state(env)); traj["a"].append(np.asarray(a, np.float32)); traj["r"].append(r_sum)
        rec = dict(step_s=dt, r=r_sum, a=a.round(3).tolist(), **info)
        if getattr(args, "log_state", False):             # read state vs the true rich state (diagnostics)
            rec["s_read"] = np.asarray(s, float).round(4).tolist()
            rec["s_true"] = np.asarray(C.rich_state(env), float).round(4).tolist()
        log.append(rec)
        if steps % 20 == 0 and not getattr(args, "quiet", False):
            print(f"  seed {seed} step {steps}: return {ret:.1f}, "
                  f"{np.mean([l['step_s'] for l in log[-20:]]):.2f} s/step", flush=True)
    prog = float(C.true_state(env)[C.STATE_NAMES.index("progress")])
    hits = int(getattr(env.unwrapped, "obst_hits", -1))          # obstacle mode: blocks hit (-1 otherwise)
    env.close()
    if vid is not None:
        os.makedirs(os.path.dirname(args.save_frames) or ".", exist_ok=True)
        np.savez_compressed(args.save_frames.replace("{seed}", str(seed)), frames=np.asarray(vid, np.uint8),
                            ret=ret, hits=hits)
    if traj is not None:
        os.makedirs(os.path.dirname(args.save_traj) or ".", exist_ok=True)
        np.savez_compressed(args.save_traj.replace("{seed}", str(seed)), z=np.asarray(traj["z"], np.float32),
                            actions=np.asarray(traj["a"], np.float32), rewards=np.asarray(traj["r"], np.float32))
    return dict(seed=seed, ret=ret, steps=steps, progress=prog, hits=hits, grass_frac=grass / max(1, steps),
                step_s_median=float(np.median([l["step_s"] for l in log])) if log else 0.0,
                enc_s_median=float(np.median(enc_s)), log=log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--controller", default="cem", choices=["cem", "random", "policy"])
    p.add_argument("--policy", default=None, help="distilled student (distill.py train) for --controller policy")
    p.add_argument("--encoder", default="vae")
    p.add_argument("--states", default=None, help="pool file; default data/latents.npz for vae, "
                                                  "data/states_<encoder>.npz otherwise")
    p.add_argument("--dynamics", default="tabpfn", choices=["tabpfn", "tabpfn-perdim", "knn", "lgp", "mlp", "mlp_ms"])
    p.add_argument("--strategy", default="trajretrieval", choices=["trajretrieval", "retrieval", "random"])
    p.add_argument("--version", default="v3.5-fast")
    p.add_argument("--n_est", type=int, default=1)
    p.add_argument("--H", type=int, default=200)
    p.add_argument("--P", type=int, default=10)
    p.add_argument("--n_cand", type=int, default=64)
    p.add_argument("--n_iter", type=int, default=6)          # tuned (tune2, tracks 100-105)
    p.add_argument("--n_elite", type=int, default=8)
    p.add_argument("--traj_stride", type=int, default=3)
    p.add_argument("--T", type=int, default=250, help="control steps cap (env truncates at ~237, see common.REPEAT)")
    p.add_argument("--n_pool_eps", type=int, default=40)
    p.add_argument("--domain_randomize", action="store_true")
    p.add_argument("--log_state", action="store_true", help="log the read and the true rich state at every step")
    p.add_argument("--no_prev", action="store_true", help="previous state not used by the models (zeros), see common.USE_PREV")
    p.add_argument("--c_road", type=float, default=0.0, help="planning cost per step off the road (rich state)")
    p.add_argument("--c_obst", type=float, default=0.0, help="planning cost per step overlapping a block (CR_OBST=1)")
    p.add_argument("--perturb", default="none", choices=["none", "noise", "blur", "shape", "noise_med", "med"],
                   help="test-time image change for the encoder (shape: triangular blocks, obstacle mode)")
    p.add_argument("--quiet", action="store_true", help="no per-20-step progress lines")
    p.add_argument("--flip_obst", action="store_true",
                   help="counterfactual layout (CR_OBST=1): every block on the other side of the road, same positions")
    p.add_argument("--save_traj", default=None, help="save the simulator rich-state trajectory ({seed} in the name)")
    p.add_argument("--save_frames", default=None, help="save the frames the agent sees, for videos ({seed} in the name)")
    p.add_argument("--seed_offset", type=int, default=1_000_000, help="episode seed = offset + --seeds (test tracks)")
    p.add_argument("--smooth", type=float, default=0.0, help="EMA weight on the previous reading (0 = off)")
    p.add_argument("--recolour", action="store_true", help="paired recolouring: standard test tracks, random colours")
    p.add_argument("--action3", action="store_true", help="ablation: plan over free (steer, gas, brake)")
    p.add_argument("--prior_k", type=int, default=8,            # tuned
                   help="seed CEM with the logged action sequences of the k nearest pool rows (0 = off)")
    p.add_argument("--pessimism", type=float, default=30.0,   # tuned
                   help="lambda: subtract lambda * max(0, d_nn / d_ref - 1) per predicted step (0 = off)")
    p.add_argument("--reward", default="state", choices=["state", "model"],
                   help="state: r = g(s_t+1, s_t) fitted on the pool (default); model: the dynamics model r column")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--value", default="", help="terminal value: critic.pt of dream.py (same world model / pessimism)")
    p.add_argument("--value_w", type=float, default=1.0, help="weight of the terminal value")
    p.add_argument("--wm_seed", type=int, default=0, help="training seed of the MLP world model (0 = original runs)")
    p.add_argument("--vae", default="models/vae.pt")
    p.add_argument("--out", default="results/drive.json")
    a = p.parse_args()
    if a.flip_obst:
        os.environ["CR_OBST_FLIP"] = "1"                  # read by obstacles.add
    C.USE_PREV = not a.no_prev
    enc = E.make_encoder(a.encoder, a.vae) if a.controller in ("cem", "policy") else E.TrueEnc()
    res = []
    if a.controller in ("cem", "policy"):
        states = a.states or ("data/latents.npz" if a.encoder == "vae" else f"data/states_{a.encoder}.npz")
        Zs, As, Rs = C.load_latents(states)
        n_eps = min(a.n_pool_eps, len(As))
        X, Y, Ep = C.build_transitions(Zs, As, Rs, list(range(n_eps)))
        D = Zs[0].shape[1]
        assert D == enc.dim and X.shape[1] == 2 * D + C.ACT_DIM and Y.shape[1] == D + 1, (D, enc.dim, X.shape, Y.shape)
        pool = C.Pool(X, Y, E=Ep)
        enc.fallback = np.concatenate(Zs[:n_eps]).mean(0)            # NaN fallback = pool column mean
        rew = Dy.StateReward(X, Y, D) if a.reward == "state" else None
        print(f"pool {len(X)} rows from {n_eps} episodes, state dim {D}, encoder {a.encoder}, dynamics {a.dynamics}, "
              f"reward {a.reward}", flush=True)
    for s in a.seeds:
        rng = np.random.default_rng(s)
        if a.controller == "random":
            ctl = RandomCtl(rng)
        elif a.controller == "policy":
            from distill import Policy
            ctl = Policy(a.policy)
        else:
            ctl = CEMCtl(Dy.make_dynamics(a.dynamics, X, Y, a.version, a.n_est, a.wm_seed), pool, D, a, rng, rew)
        r = run_episode(ctl, enc, a, a.seed_offset + s)          # test tracks: seeds never used for data
        print(f"seed {s}: return {r['ret']:.1f} in {r['steps']} steps, progress {r['progress']:.2f}, "
              f"grass {r['grass_frac']:.2f}, {r['step_s_median']:.2f} s/step", flush=True)
        res.append(r)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(args=vars(a), episodes=res), open(a.out, "w"))
