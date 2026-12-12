"""DreamerV3-style policy learning on OUR readable state (GAME=bic_common | ll_common | rc_common): an actor and a critic trained purely in
imagination with the planner's world model (ll_plan.WorldModel, frozen), offline, no environment interaction.

Start states (s_t, s_{t-1}) come from the offline training episodes (simulator state, as the world model's data). The
actor (same network and input as the DAgger students: (s_t, s_{t-1}) -> tanh action) is rolled out H decisions through
the world model; reward = the planner's reward (L.plan_reward, made differentiable: see torch_reward) minus the planner's data-support penalty lam * min(cap, max(0, d_nn / d_ref - 1)). Imagined
states are clamped to the data range +- 10 %. The actor maximises lambda-returns (bootstrapped with a slow target
critic) by back-propagating through the world model, as Dreamer does for continuous actions; the critic regresses the
lambda-returns. Snapshots are saved in the student format, so `ll_plan.py drive --controller policy --policy <pt>`
runs them on the true or the read state.

GAME=bic_common python lunar/imagine_ac.py --wm results/bic/wm_mlp.pt --out results/bic/imag/ms1_lam1 --lam 1
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ll_plan as LP  # noqa: E402

L, D = LP.L, LP.D


def torch_reward(torch, s, s1, u):
    """the planner's reward (L.plan_reward), differentiable. Ball-in-Cup: inside the target box (soft, 4 mm) minus 0.5 x
    distance. Reacher: - distance(fingertip, target) - |a|^2. LunarLander: shaping difference minus fuel, leaving the
    screen -100 (soft, at |x| = 1; imagined episodes do not end)."""
    g = L.__name__
    if g == "bic_common":
        off, tol = L._OFF, L._TOL
        dx, dz = s1[:, 2] - float(off[0]), s1[:, 3] - float(off[1])
        inside = torch.sigmoid((tol - dx.abs()) / 0.004) * torch.sigmoid((tol - dz.abs()) / 0.004)
        return inside - 0.5 * torch.sqrt(dx ** 2 + dz ** 2 + 1e-8)
    if g == "rc_common":
        return -torch.sqrt(s1[:, 8] ** 2 + s1[:, 9] ** 2 + 1e-8) - (u ** 2).sum(1)
    if g == "ll_common":
        def shaping(S):
            return (-100 * torch.sqrt(S[:, 0] ** 2 + S[:, 1] ** 2 + 1e-8) - 100 * torch.sqrt(S[:, 2] ** 2 + S[:, 3] ** 2 + 1e-8)
                    - 100 * S[:, 4].abs() + 10 * S[:, 6].clamp(0, 1) + 10 * S[:, 7].clamp(0, 1))
        m = torch.where(u[:, 0] > 0, (u[:, 0].clamp(0, 1) + 1) / 2, torch.zeros_like(u[:, 0]))
        sd = torch.where(u[:, 1].abs() > 0.5, u[:, 1].abs().clamp(0.5, 1), torch.zeros_like(u[:, 1]))
        fuel = 0.30 * m + 0.03 * sd
        return shaping(s1) - shaping(s) - L.REPEAT * fuel - 100 * torch.sigmoid((s1[:, 0].abs() - 1.0) / 0.02)
    raise ValueError(g)


def main(a):
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    wm = LP.WorldModel(a.wm, dev=dev)
    for p_ in wm.net.parameters():
        p_.requires_grad_(False)
    seqs = LP.load_sequences(a.data)
    S = np.concatenate([s[:-1] for s, _ in seqs]); SP = np.concatenate([np.concatenate([s[:1], s[:-2]]) for s, _ in seqs])
    allS = np.concatenate([s for s, _ in seqs])
    lo, hi = allS.min(0), allS.max(0); marg = 0.1 * (hi - lo)
    T = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)  # noqa: E731
    lo_t, hi_t = T(lo - marg), T(hi + marg)
    tt = np.concatenate([np.arange(len(s) - 1) for s, _ in seqs])      # decision index within the episode
    early_idx = np.where(tt < a.early_n)[0]                             # swing-up phase (the expert data are mostly
    X0 = np.concatenate([S, SP], 1)                                     # "ball already caught")
    m, sd = X0.mean(0), X0.std(0) + 1e-6
    m_t, sd_t, X0t = T(m), T(sd), T(X0)
    early_t = torch.as_tensor(early_idx, device=dev)
    print(f"{len(X0)} start states, {len(early_idx)} in the first {a.early_n} decisions", flush=True)
    actor = LP.mlp(2 * D, 2, 128).to(dev)
    critic = LP.mlp(2 * D, 1, 256).to(dev); critic_t = LP.mlp(2 * D, 1, 256).to(dev)
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), a.lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), a.lr_critic)
    log, t0 = [], time.time()

    def save(name):
        torch.save({"net": {k: v.cpu() for k, v in actor.state_dict().items()}, "hidden": 128, "m": m, "s": sd},
                   os.path.join(a.out, name))

    for step in range(1, a.steps + 1):
        n_e = int(a.early_frac * a.batch)
        idx = torch.cat([torch.randint(0, len(X0t), (a.batch - n_e,), device=dev),
                         early_t[torch.randint(0, len(early_t), (n_e,), device=dev)]])
        s, sp = X0t[idx, :D], X0t[idx, D:]
        feats, rews, pens = [], [], []
        for h in range(a.H):
            f = (torch.cat([s, sp], -1) - m_t) / sd_t
            u = torch.tanh(actor(f) + a.noise * torch.randn(a.batch, 2, device=dev))
            s1, x = wm.step(s, sp, u)
            s1 = torch.maximum(torch.minimum(s1, hi_t), lo_t)
            pen = a.lam * torch.clamp(wm.support(x) - 1.0, 0.0, a.pen_cap)
            r = torch_reward(torch, s, s1, u) - pen
            feats.append(f); rews.append(r); pens.append(pen)
            sp, s = s, s1
        f_last = (torch.cat([s, sp], -1) - m_t) / sd_t
        with torch.no_grad():
            v_t = [a.vscale * critic_t(fi)[:, 0] for fi in feats] + [a.vscale * critic_t(f_last)[:, 0]]
        ret, nxt = [None] * a.H, v_t[-1]
        for h in reversed(range(a.H)):                              # lambda-returns, gradients through the rewards
            nxt = rews[h] + a.gamma * ((1 - a.lmbda) * v_t[h + 1] + a.lmbda * nxt)
            ret[h] = nxt
        Ret = torch.stack(ret)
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
                   "penalty_per_step": float(torch.stack(pens).mean()), "critic_loss": float(loss_c),
                   "secs": round(time.time() - t0, 1)}
            log.append(rec); print(json.dumps(rec), flush=True)
        if step % a.save_every == 0:
            save(f"policy_step{step}.pt")
    save("policy_final.pt")
    # the critic (value of the imagined policy, in reward units after * vscale), for the planner's terminal value
    torch.save({"net": {k: v.cpu() for k, v in critic.state_dict().items()}, "hidden": 256, "m": m, "s": sd,
                "vscale": a.vscale, "gamma": a.gamma, "lam": a.lam, "wm": a.wm}, os.path.join(a.out, "critic.pt"))
    json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "train.json"), "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wm", required=True)
    p.add_argument("--data", default="data/bic/train")
    p.add_argument("--out", required=True)
    p.add_argument("--H", type=int, default=15)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--pen_cap", type=float, default=3.0)
    p.add_argument("--vscale", type=float, default=10.0, help="critic predicts value / vscale")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lmbda", type=float, default=0.95)
    p.add_argument("--noise", type=float, default=0.2)
    p.add_argument("--lr_actor", type=float, default=3e-4)
    p.add_argument("--lr_critic", type=float, default=3e-4)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--early_frac", type=float, default=0.5, help="share of start states from the episode starts")
    p.add_argument("--early_n", type=int, default=40, help="episode start = the first early_n decisions")
    main(p.parse_args())
