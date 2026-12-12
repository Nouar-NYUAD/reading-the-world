"""Interchangeable dynamics models for planning: predict (s_{t+1} - s_t, r_t) from x_t = (s_t, s_{t-1}, a_t).

Interface: m.fit(Xc, Yc) with the context of the current planning step, then m.predict(X) many times.
Local models (tabpfn*, knn, lgp) use the retrieved context; the global MLP is trained once on the whole
pool (setup) and ignores the per-step context.
"""
import numpy as np

from bench import Batched, PerDim


class KNN:
    """Mean target of the k nearest context rows (inputs standardised by the context statistics)."""
    def __init__(self, k=10):
        self.k = k
    def fit(self, Xc, Yc):
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-6
        self.Z, self.Y = (Xc - self.mu) / self.sd, Yc
        return self
    def predict(self, X):
        q = (X - self.mu) / self.sd
        d2 = (q ** 2).sum(1)[:, None] - 2 * q @ self.Z.T + (self.Z ** 2).sum(1)[None]
        k = min(self.k, len(self.Z))
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        return self.Y[idx].mean(1)


class LocalGP:
    """Gaussian process on the retrieved context (RBF + white noise, shared kernel over outputs,
    hyper-parameters fitted per planning step; at most max_rows context rows for cost)."""
    def __init__(self, max_rows=200, seed=0):
        self.max_rows, self.rng = max_rows, np.random.default_rng(seed)
    def fit(self, Xc, Yc):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        if len(Xc) > self.max_rows:                         # keep the nearest rows (context is ordered)
            Xc, Yc = Xc[: self.max_rows], Yc[: self.max_rows]
        self.mu, self.sd = Xc.mean(0), Xc.std(0) + 1e-6
        self.ym, self.ys = Yc.mean(0), Yc.std(0) + 1e-6
        kern = ConstantKernel(1.0) * RBF(length_scale=np.ones(Xc.shape[1]) * 3.0, length_scale_bounds=(1e-2, 1e3)) \
            + WhiteKernel(0.1, (1e-6, 1e1))
        self.gp = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=0, random_state=0)
        self.gp.fit((Xc - self.mu) / self.sd, (Yc - self.ym) / self.ys)
        return self
    def predict(self, X):
        out = self.gp.predict((X - self.mu) / self.sd)
        return np.atleast_2d(out).reshape(len(X), -1) * self.ys + self.ym


class GlobalMLP:
    """MLP trained once on the whole pool (standard learned dynamics model); per-step fit is a no-op."""
    def __init__(self, X, Y, seed=0):
        import torch
        import torch.nn as nn
        self.torch = torch
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-6
        self.my, self.sy = Y.mean(0), Y.std(0) + 1e-6
        torch.manual_seed(seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        self.net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                 nn.Linear(256, Y.shape[1])).to(dev)
        Xt = torch.as_tensor((X - self.mx) / self.sx, dtype=torch.float32, device=dev)
        Yt = torch.as_tensor((Y - self.my) / self.sy, dtype=torch.float32, device=dev)
        n = len(Xt); perm = torch.randperm(n, device=dev)
        va, tr = perm[: n // 10], perm[n // 10:]                     # 10% validation for early stopping
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        best, best_state, bad = np.inf, None, 0
        for ep in range(300):
            self.net.train()
            for b in tr[torch.randperm(len(tr), device=dev)].split(256):
                loss = ((self.net(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                v = ((self.net(Xt[va]) - Yt[va]) ** 2).mean().item()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 20:
                    break
        self.net.load_state_dict(best_state)
        self.val_mse = best
    def fit(self, Xc, Yc):
        return self
    def predict(self, X):
        with self.torch.no_grad():
            x = self.torch.as_tensor((X - self.mx) / self.sx, dtype=self.torch.float32, device=self.dev)
            return self.net(x).cpu().numpy() * self.sy + self.my


class GlobalMLPMS(GlobalMLP):
    """GlobalMLP, then fine-tuned on its own chained predictions over L decisions (multi-step training): the loss is on
    the open-loop rollout, as the planner uses the model. Windows of L consecutive transitions of one episode are found
    in the pool rows (build_transitions keeps episodes in order: row i+1 starts where row i ends)."""
    def __init__(self, X, Y, seed=0, L=10, epochs=60, lr=3e-4):
        super().__init__(X, Y, seed)
        torch = self.torch
        D = Y.shape[1] - 1
        link = (np.abs(X[1:, :D] - (X[:-1, :D] + Y[:-1, :D])).max(1) < 1e-3) &                (np.abs(X[1:, D:2 * D] - X[:-1, :D]).max(1) < 1e-6)
        ok = np.ones(len(X) - L + 1, bool)
        for h in range(L - 1):
            ok &= link[h:h + len(ok)]
        st = np.where(ok)[0]
        idx = st[:, None] + np.arange(L)[None]
        dev = self.dev
        T = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)  # noqa: E731
        S0, SP, A, F = T(X[st, :D]), T(X[st, D:2 * D]), T(X[idx, 2 * D:]), T(X[idx, :D] + Y[idx, :D])
        mx, sx, my, sy = T(self.mx), T(self.sx), T(self.my[:D]), T(self.sy[:D])
        w = T(1.0 / (X[:, :D].std(0) + 1e-6))

        def roll(s, sp, a):
            out = []
            for t in range(a.shape[1]):
                s2 = s + self.net((torch.cat([s, sp, a[:, t]], -1) - mx) / sx)[:, :D] * sy + my
                out.append(s2); sp, s = s, s2
            return torch.stack(out, 1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(len(S0), generator=g).to(dev)
        va, tr = perm[:len(perm) // 10], perm[len(perm) // 10:]
        loss_of = lambda b: (((roll(S0[b], SP[b], A[b]) - F[b]) * w) ** 2).mean()  # noqa: E731
        with torch.no_grad():
            self.ms_val_before = float(np.mean([loss_of(b).item() for b in va.split(4096)]))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        best, best_state = self.ms_val_before, {k: v.clone() for k, v in self.net.state_dict().items()}
        for ep in range(epochs):
            self.net.train()
            for b in tr[torch.randperm(len(tr), generator=g).to(dev)].split(512):
                loss = loss_of(b)
                opt.zero_grad(); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(np.mean([loss_of(b).item() for b in va.split(4096)]))
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        self.ms_val = best
        print(f"multi-step MLP: {len(st)} windows of {L}, rollout val loss {self.ms_val_before:.4f} -> {best:.4f}",
              flush=True)


class StateReward:
    """Reward from the predicted STATE CHANGE, r_t = g(s_{t+1}, s_t), fitted once on the pool (gradient-
    boosted trees). Predicting r from (s_t, a_t) directly was nearly action-independent (the tile reward
    depends on progress, not on the action itself), so the planner could not credit actions; with g the
    planner sees the cost of an action only through the state change the dynamics model predicts.
    Shared by every dynamics model, so dynamics comparisons stay fair."""
    def __init__(self, pool_X, pool_Y, D, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        S = pool_X[:, :D]
        S1 = S + pool_Y[:, :D]
        self.D = D
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                               min_samples_leaf=20, random_state=seed)
        self.m.fit(np.hstack([S1, S]), pool_Y[:, D])
    def predict(self, S1, S):
        return self.m.predict(np.hstack([S1, S]))


def make_dynamics(name, pool_X, pool_Y, version="v3.5-fast", n_est=1, seed=0):
    if name == "tabpfn":
        return Batched(version, n_est)
    if name == "tabpfn-perdim":
        return PerDim(version, n_est)
    if name == "knn":
        return KNN(10)
    if name == "lgp":
        return LocalGP()
    if name == "mlp":
        return GlobalMLP(pool_X, pool_Y, seed=seed)
    if name == "mlp_ms":                         # multi-step trained MLP (rollout length WM_MS_L, default 10)
        import os
        return GlobalMLPMS(pool_X, pool_Y, seed=seed, L=int(os.environ.get("WM_MS_L", 10)),
                           epochs=int(os.environ.get("WM_MS_EPOCHS", 60)))
    raise ValueError(name)
