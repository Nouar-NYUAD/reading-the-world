"""World-Models-style baseline for LunarLander: a VAE latent state instead of the read state.

train : (1) World Models' ConvVAE (code/common.build_vae, z = 32) on 64x64 resized frames of the offline data
        (--recolour: with prob. 0.8 a training frame is region-wise recoloured as for the readers, and the VAE
        reconstructs the ORIGINAL frame -> colour-robust VAE); (2) every frame encoded (posterior mean);
        (3) the same MLP world model as ours, (z_t, z_{t-1}, a_t) -> z_{t+1} - z_t; (4) a learned reward model
        (z_{t+1}, z_t, a_t) -> env reward of the decision (a latent state has no meaning, so the analytic reward our
        planner computes from the read state is not available).
drive : the same CEM planner (P, candidates, iterations, elites, data-support penalty) on the VAE latent of the
        current frame with the learned reward; same episodes / output format as ll_plan.py drive.

python lunar/ll_vae.py train --data data/lunar/train,data/lunar/extra --out results/lunar/vae [--recolour]
python lunar/ll_vae.py drive --model results/lunar/vae --seeds 0 --out results/lunar/main/vae_wm_s0.json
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
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import importlib
L = importlib.import_module(os.environ.get("GAME", "ll_common"))   # ll_common | rc_common
import ll_plan as LP

Z = 32


def small64(F):
    from PIL import Image
    return np.stack([np.asarray(Image.fromarray(f).resize((64, 64), Image.BILINEAR)) for f in F])


def episodes(dirs, n=None):
    return [p for d in dirs.split(",") for p in sorted(glob.glob(os.path.join(d, "ep_[0-9][0-9][0-9][0-9].npz")))][:n]


def train(a):
    import torch
    import common as C
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    paths = episodes(a.data, a.max_eps or None)
    F, A, R, lens, Fbig = [], [], [], [], []
    for p in paths:
        z = np.load(p)
        F.append(small64(z["frames"])); A.append(z["actions"]); R.append(z["rewards"]); lens.append(len(z["frames"]))
        if a.recolour:
            Fbig.append(z["frames"])
    Fa = np.concatenate(F)
    print(f"{len(paths)} episodes, {len(Fa)} frames", flush=True)
    rng = np.random.default_rng(a.seed)
    if a.recolour:                         # K = 2 recoloured versions of every frame (inputs), originals are targets
        Fb = np.concatenate(Fbig)
        RC = np.stack([small64([L.recolour(f, L.recolour_colours(int(rng.integers(1 << 30)))) for f in Fb]) for _ in range(2)], 1)
        del Fb
    vae = C.build_vae().to(dev)
    opt = torch.optim.Adam(vae.parameters(), 1e-3)
    tgt_all = torch.as_tensor(Fa).permute(0, 3, 1, 2)
    for ep in range(a.vae_epochs):
        t0, tot = time.time(), 0.0
        for idx in np.array_split(rng.permutation(len(Fa)), len(Fa) // 256):
            tgt = tgt_all[idx].to(dev).float() / 255
            if a.recolour:
                k = rng.integers(2, size=len(idx)); m = rng.random(len(idx)) < 0.8
                x = np.where(m[:, None, None, None], RC[idx, k], Fa[idx])
                inp = torch.as_tensor(x).permute(0, 3, 1, 2).to(dev).float() / 255
            else:
                inp = tgt
            rec, mu, lv = vae(inp)
            l_rec = ((rec - tgt) ** 2).sum((1, 2, 3)).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).clamp(min=0.5 * Z).mean()   # free bits as World Models
            loss = l_rec + kl
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(idx)
        print(f"vae epoch {ep + 1}: loss {tot / len(Fa):.1f} ({time.time() - t0:.0f}s)", flush=True)
    vae.eval()
    torch.save(vae.state_dict(), os.path.join(a.out, "vae.pt"))
    with torch.no_grad():
        Zs = np.concatenate([vae.encode(tgt_all[i:i + 1024].to(dev).float() / 255)[0].cpu().numpy()
                             for i in range(0, len(Fa), 1024)])
    # world model + reward model on latent transitions (same input convention as ll_plan.load_transitions)
    X, Y, Rw, off = [], [], [], 0
    for n, act, rew in zip(lens, A, R):
        S = Zs[off:off + n].astype(np.float64); off += n
        if len(act) < 2:
            continue
        sp = np.concatenate([S[:1], S[:-2]])
        X.append(np.concatenate([S[:-1], sp, act], 1)); Y.append(S[1:] - S[:-1]); Rw.append(rew)
    X, Y, Rw = np.concatenate(X), np.concatenate(Y), np.concatenate(Rw).astype(np.float64)
    wm = fit_mlp(X, Y, a.wm_epochs, "world model", seed=a.seed)
    G = np.concatenate([X[:, :Z] + Y, X[:, :Z], X[:, 2 * Z:]], 1)            # (z_{t+1}, z_t, a_t)
    rm = fit_mlp(G, Rw[:, None], a.wm_epochs, "reward model", seed=a.seed)
    ref = (X - wm["xm"]) / wm["xs"]
    ref = ref[rng.choice(len(ref), min(20000, len(ref)), replace=False)].astype(np.float32)
    sub = torch.as_tensor(ref[:2000])
    d = torch.cdist(sub, torch.as_tensor(ref)).topk(2, largest=False).values[:, 1]
    torch.save({"wm": wm, "rm": rm, "ref": ref, "d_ref": float(np.quantile(d.numpy(), 0.95)), "recolour": a.recolour},
               os.path.join(a.out, "models.pt"))
    print(f"saved {a.out}", flush=True)


def fit_mlp(X, Y, epochs, name, hidden=256, seed=0):
    import torch
    rng = np.random.default_rng(seed)
    xm, xs, ym, ys = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6
    Xt = torch.as_tensor((X - xm) / xs, dtype=torch.float32); Yt = torch.as_tensor((Y - ym) / ys, dtype=torch.float32)
    va = rng.random(len(X)) < 0.05; tr = np.where(~va)[0]
    net = LP.mlp(X.shape[1], Y.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        for idx in np.array_split(rng.permutation(tr), max(1, len(tr) // 512)):
            loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        v = float(((net(Xt[va]) - Yt[va]) ** 2).mean())
    print(f"{name}: val mse (standardised) {v:.4f}, R2 ~ {1 - v:.3f}", flush=True)
    return {"net": net.state_dict(), "hidden": hidden, "xm": xm, "xs": xs, "ym": ym, "ys": ys,
            "i": X.shape[1], "o": Y.shape[1]}


class LatentModels:
    def __init__(self, d):
        import torch
        z = torch.load(os.path.join(d, "models.pt"), map_location="cpu", weights_only=False)
        self.torch = torch
        self.nets = {}
        for k in ("wm", "rm"):
            m = z[k]
            net = LP.mlp(m["i"], m["o"], m["hidden"]); net.load_state_dict(m["net"]); net.eval()
            self.nets[k] = (net,) + tuple(torch.as_tensor(m[q], dtype=torch.float32) for q in ("xm", "xs", "ym", "ys"))
        ref = torch.as_tensor(z["ref"])
        self.ref, q = ref[:5000], ref[5000:7000]       # as ll_plan.WorldModel: subset + d_ref for the subset
        self.d_ref = float(torch.quantile(torch.cdist(q, self.ref).min(1).values, 0.95)) if len(q) else z["d_ref"]

    def run(self, k, x):
        net, xm, xs, ym, ys = self.nets[k]
        return net((x - xm) / xs) * ys + ym

    def step(self, s, sp, a):
        x = self.torch.cat([s, sp, a], -1)
        return s + self.run("wm", x), (x - self.nets["wm"][1]) / self.nets["wm"][2]

    def reward(self, s1, s, a):
        return self.run("rm", self.torch.cat([s1, s, a], -1))[:, 0]

    def support(self, x):
        return self.torch.cdist(x, self.ref).min(1).values / self.d_ref


class LatentCEM(LP.CEM):
    """ll_plan.CEM with the learned reward instead of the analytic one (same sampler, P, n, iterations, elites, lam)."""
    def value(self, s, sp, A):
        T = self.wm.torch
        n = len(A)
        S = T.as_tensor(np.repeat(s[None], n, 0), dtype=T.float32)
        SP = T.as_tensor(np.repeat(sp[None], n, 0), dtype=T.float32)
        At = T.as_tensor(A, dtype=T.float32)
        R = np.zeros(n)
        with T.no_grad():
            for t in range(self.P):
                S2, x = self.wm.step(S, SP, At[:, t])
                r = self.wm.reward(S2, S, At[:, t]).numpy()
                r -= self.lam * np.maximum(0.0, self.wm.support(x).numpy() - 1.0)
                R += r
                SP, S = S, S2
        return R


class VAESource:
    """state source for ll_plan.run_episode: VAE posterior mean of the current frame (64x64)."""
    def __init__(self, d):
        import torch
        import common as C
        self.torch = torch
        self.vae = C.build_vae(); self.vae.load_state_dict(torch.load(os.path.join(d, "vae.pt"), map_location="cpu")); self.vae.eval()
        self.reader, self.tidx = True, []            # run_episode renders frames when src.reader is set

    def reset(self, f):
        pass

    def __call__(self, s_true, f):
        x = self.torch.as_tensor(small64([f])).permute(0, 3, 1, 2).float() / 255
        with self.torch.no_grad():
            return self.vae.encode(x)[0][0].numpy().astype(np.float32)


def drive(a):
    import torch
    torch.set_num_threads(a.threads)
    src = VAESource(a.model)
    models = LatentModels(a.model)
    res = []
    for k in a.seeds:
        env = L.make_env()
        rng = np.random.default_rng(k)
        cem = LatentCEM(models, rng, a.P, a.n_cand, a.n_iter, a.n_elite, a.lam)
        info, _ = LP.run_episode(env, a.seed0 + k, lambda s, sp, st: cem.act(s, sp), src, a.recolour, a.max_dec)
        env.close()
        res.append(info)
        print(f"seed {k}: return {info['ret']:.1f} in {info['steps']} steps, landed {info['landed']}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"args": vars(a), "episodes": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "drive"])
    p.add_argument("--data", default="data/lunar/train,data/lunar/extra")
    p.add_argument("--out", default="results/lunar/vae")
    p.add_argument("--recolour", action="store_true")
    p.add_argument("--vae_epochs", type=int, default=10)
    p.add_argument("--max_eps", type=int, default=0, help="smoke tests")
    p.add_argument("--wm_epochs", type=int, default=60)
    p.add_argument("--model", default="results/lunar/vae")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--seed0", type=int, default=L.TEST_SEED0)
    p.add_argument("--max_dec", type=int, default=500)
    p.add_argument("--P", type=int, default=15)
    p.add_argument("--n_cand", type=int, default=128)
    p.add_argument("--n_iter", type=int, default=5)
    p.add_argument("--n_elite", type=int, default=12)
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="training seed (train); 0 = original runs")
    main = {"train": train, "drive": drive}
    main[p.parse_args().cmd](p.parse_args())
