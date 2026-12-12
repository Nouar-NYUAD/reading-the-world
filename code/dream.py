"""Dreamer-style baseline: a fast policy learned purely in imagination with the SAME world model as the planner.

Offline (no environment interaction during learning): start states are drawn from the offline pool (simulator rich
state, the same 200 episodes and transitions as the planner, RICH_PLAN); the actor (same network and input as the
DAgger students: (s_t, s_{t-1}) -> (steer, throttle)) is rolled out H steps through the frozen MLP dynamics model
(dynamics.GlobalMLP, trained exactly as for the planner). Rewards come from a differentiable MLP reward model
g(s_{t+1}, s_t) (the planner's gradient-boosted reward model is not differentiable; both are fitted to the same
targets) minus the planner's data-support penalty lam * max(0, d_nn / d_ref - 1). The actor maximises the
lambda-return by back-propagating through the dynamics (as in Dreamer); a critic v(s_t, s_{t-1}) bootstraps beyond H.
The final actor is saved in the student checkpoint format (distill.Policy), so mpc_drive.py --controller policy
evaluates it on the read state like any student.

python code/dream.py --out results/dream/run1 [--lam 10 --steps 20000 --H 15]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import distill as Di
import dynamics as Dy


def mlp(i, o, h=256):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def main(a):
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    pool, X, Y, D, _ = Di.load_pool("truerich", a.states, a.n_pool_eps)
    print(f"pool {X.shape}, D {D}", flush=True)
    # world model: identical to the planner's (dynamics.GlobalMLP on the pool, training seed --seed; 0 = the first runs)
    dyn = Dy.make_dynamics("mlp", X, Y, seed=a.seed)
    for p_ in dyn.net.parameters():
        p_.requires_grad_(False)
    T = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    mx, sx, my, sy = T(dyn.mx), T(dyn.sx), T(dyn.my), T(dyn.sy)
    dnet = dyn.net.to(dev).eval()
    # differentiable reward model g(s1, s) on the pool (same targets as dynamics.StateReward)
    S, S1, R = X[:, :D], X[:, :D] + Y[:, :D], Y[:, D]
    G = np.hstack([S1, S]); gm, gs = G.mean(0), G.std(0) + 1e-6; rm, rs = R.mean(), R.std() + 1e-6
    rnet = mlp(2 * D, 1).to(dev)
    opt_r = torch.optim.Adam(rnet.parameters(), 1e-3)
    Gt, Rt = T((G - gm) / gs), T((R - rm) / rs)
    perm = torch.randperm(len(Gt), device=dev); va, tr = perm[: len(Gt) // 10], perm[len(Gt) // 10:]
    for ep in range(60):
        for b in tr[torch.randperm(len(tr), device=dev)].split(512):
            l = ((rnet(Gt[b])[:, 0] - Rt[b]) ** 2).mean(); opt_r.zero_grad(); l.backward(); opt_r.step()
    with torch.no_grad():
        r2_rew = 1 - ((rnet(Gt[va])[:, 0] - Rt[va]) ** 2).mean().item()
    for p_ in rnet.parameters():
        p_.requires_grad_(False)
    gm_t, gs_t = T(gm), T(gs)
    reward = lambda s1, s: rnet((torch.cat([s1, s], -1) - gm_t) / gs_t)[:, 0] * rs + rm
    print(f"reward model val R2 {r2_rew:.3f}", flush=True)
    # data-support penalty, as in the planner (standardised model inputs, nearest pool row, d_ref = pool.nn_ref())
    d_ref = float(pool.nn_ref())
    Zt = pool.Zt.to(dev).float(); pmu, psd = T(pool.mu), T(pool.sd)
    support = lambda x: torch.cdist((x - pmu) / psd, Zt).min(1).values / d_ref
    # v2 fix (v1 diverged: imagined states drifted far outside the data, the unbounded penalty reached ~1e5 per step and
    # the critic exploded): imagined states are clamped to the pool range +- 10 %, the penalty is capped at lam * pen_cap
    smin, smax = X[:, :D].min(0), X[:, :D].max(0); marg = 0.1 * (smax - smin)
    lo_t, hi_t = T(smin - marg), T(smax + marg)
    rmin, rmax = float(R.min()), float(R.max())
    # actor / critic on (s, s_prev), standardised like the DAgger students
    SI = X[:, :2 * D]; amu, asd = SI.mean(0), SI.std(0) + 1e-6
    amu_t, asd_t = T(amu), T(asd)
    actor = Di.build_policy_net(2 * D, 128).to(dev)
    critic = mlp(2 * D, 1).to(dev); critic_t = mlp(2 * D, 1).to(dev); critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), a.lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), a.lr_critic)
    SIt = T(SI)
    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, len(SIt), (a.batch,), device=dev)
        s, sp = SIt[idx, :D], SIt[idx, D:]
        feats, rews, pens = [], [], []
        for h in range(a.H):
            f = (torch.cat([s, sp], -1) - amu_t) / asd_t
            u = torch.tanh(actor(f) + a.noise * torch.randn(a.batch, 2, device=dev))
            a3 = torch.stack([u[:, 0], torch.relu(u[:, 1]), torch.relu(-u[:, 1])], -1)     # C.to_env_action
            x = torch.cat([s, sp if C.USE_PREV else torch.zeros_like(sp), a3], -1)
            out = dnet((x - mx) / sx) * sy + my
            s1 = torch.maximum(torch.minimum(s + out[:, :D], hi_t), lo_t)
            pen = a.lam * torch.clamp(support(x) - 1.0, 0.0, a.pen_cap)
            r = torch.clamp(reward(s1, s), rmin, rmax) - pen
            feats.append(f); rews.append(r); pens.append(pen)
            sp, s = s, s1
        f_last = (torch.cat([s, sp], -1) - amu_t) / asd_t
        with torch.no_grad():
            v_t = [a.vscale * critic_t(fi)[:, 0] for fi in feats] + [a.vscale * critic_t(f_last)[:, 0]]
        # lambda-returns (Dreamer), bootstrapped with the target critic; gradients flow through the rewards
        ret = [None] * a.H
        nxt = v_t[-1]
        for h in reversed(range(a.H)):
            nxt = rews[h] + a.gamma * ((1 - a.lmbda) * v_t[h + 1] + a.lmbda * nxt)
            ret[h] = nxt
        Ret = torch.stack(ret)                                    # (H, B)
        loss_a = -(Ret.mean() / (Ret.detach().std() + 1.0))
        opt_a.zero_grad(); loss_a.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0); opt_a.step()
        Fv = torch.stack([fi.detach() for fi in feats])
        loss_c = ((critic(Fv.reshape(-1, 2 * D))[:, 0] - Ret.detach().reshape(-1) / a.vscale) ** 2).mean()
        opt_c.zero_grad(); loss_c.backward(); opt_c.step()
        with torch.no_grad():
            for pt, pc in zip(critic_t.parameters(), critic.parameters()):
                pt.mul_(0.99).add_(0.01 * pc)
        if step % 500 == 0 or step == a.steps:
            rr = torch.stack(rews).detach()
            rec = {"step": step, "imag_return": float(Ret[0].mean()), "reward_per_step": float(rr.mean()),
                   "penalty_per_step": float(torch.stack(pens).mean()),
                   "critic_loss": float(loss_c), "secs": time.time() - t0}
            log.append(rec); print(json.dumps(rec), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"mu": amu, "sd": asd, "hidden": 128, "state": actor.state_dict()},
                       os.path.join(a.out, f"policy_step{step}.pt"))
    torch.save({"mu": amu, "sd": asd, "hidden": 128, "state": actor.state_dict()}, os.path.join(a.out, "policy_final.pt"))
    # the critic (value of the imagined policy, in reward units after * vscale), for the planner's terminal value
    torch.save({"mu": amu, "sd": asd, "hidden": 256, "state": {k: v.cpu() for k, v in critic.state_dict().items()},
                "vscale": a.vscale, "gamma": a.gamma, "lam": a.lam}, os.path.join(a.out, "critic.pt"))
    json.dump({"args": vars(a), "reward_r2": r2_rew, "d_ref": d_ref, "log": log}, open(os.path.join(a.out, "train.json"), "w"),
              indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--states", default="data/states_truerich_v2.npz")
    p.add_argument("--n_pool_eps", type=int, default=200)
    p.add_argument("--H", type=int, default=15)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--pen_cap", type=float, default=3.0, help="support penalty capped at lam * pen_cap per step")
    p.add_argument("--vscale", type=float, default=100.0, help="critic predicts value / vscale")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lmbda", type=float, default=0.95)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--lr_actor", type=float, default=3e-4)
    p.add_argument("--lr_critic", type=float, default=3e-4)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
