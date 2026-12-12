"""Speed and accuracy of TabPFN world-model configurations on CarRacing VAE latents.

For one MPC planning step the context is built once; CEM then needs P * n_iter sequential calls,
each predicting (dz, r) for n_cand candidate states. We time, per configuration:
  fit_s  : cost paid once per planning step (preprocessing / KV cache)
  call_s : cost of one batched prediction of all 33 outputs for n_cand queries
and report step_s = fit_s + P * n_iter * call_s.

Configurations:
  perdim   : one TabPFNRegressor per output (as in the ICWM paper), fit_with_cache, predict per call
  batched  : TabPFNRegressor.predict_batched over the 33 outputs (one fused forward; refits each call)
x n_estimators {default, 1} x version {v3.5, v3.5-fast} x context H {200, 500}.

Accuracy (same configurations): one-step error of dz (NRMSE over dims) and reward MAE on held-out
episodes, with a retrieved context around each query.
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C


def make_reg(version, n_est, fit_mode, seed=0):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    m = TabPFNRegressor.create_default_for_version(ModelVersion(version)).set_params(
        random_state=seed, device=C.DEVICE, ignore_pretraining_limits=True, fit_mode=fit_mode)
    if n_est:
        m.set_params(n_estimators=n_est)
    return m


class PerDim:
    def __init__(self, version, n_est):
        self.v, self.n = version, n_est
    def fit(self, Xc, Yc):
        # a constant target column (e.g. reward -0.4 everywhere in a grass context) is predicted as that
        # constant; TabPFN is only fitted on non-constant columns
        self.ms = [float(Yc[0, j]) if np.ptp(Yc[:, j]) == 0 else
                   make_reg(self.v, self.n, "fit_with_cache").fit(Xc, Yc[:, j]) for j in range(Yc.shape[1])]
        return self
    def predict(self, Xq):
        return np.stack([np.full(len(Xq), m) if isinstance(m, float) else np.asarray(m.predict(Xq))
                         for m in self.ms], 1)


class Batched:
    def __init__(self, version, n_est):
        self.m = make_reg(version, n_est, "fit_preprocessors")
    def fit(self, Xc, Yc):
        self.Xc, self.Yc = Xc, Yc
        return self
    def predict(self, Xq):
        d = self.Yc.shape[1]
        out = self.m.predict_batched([self.Xc] * d, [self.Yc[:, j] for j in range(d)], [Xq] * d)
        return np.stack([np.asarray(o) for o in out], 1)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_config(model, Xc, Yc, Xq, reps):
    sync(); t0 = time.time(); model.fit(Xc, Yc); sync(); fit_s = time.time() - t0
    model.predict(Xq); sync()                                   # warm-up
    t0 = time.time()
    for _ in range(reps):
        model.predict(Xq)
    sync()
    return fit_s, (time.time() - t0) / reps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--latents", default="data/latents.npz")
    p.add_argument("--n_pool_eps", type=int, default=40, help="episodes in the retrieval pool")
    p.add_argument("--n_test_eps", type=int, default=10)
    p.add_argument("--n_cand", type=int, default=128)
    p.add_argument("--P", type=int, default=12)
    p.add_argument("--n_iter", type=int, default=3)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--n_acc_queries", type=int, default=200)
    p.add_argument("--H_list", nargs="+", type=int, default=[200, 500])
    p.add_argument("--versions", nargs="+", default=["v3.5-fast", "v3.5"])
    p.add_argument("--out", default="results/bench.json")
    a = p.parse_args()
    rng = np.random.default_rng(0)

    Zs, As, Rs = C.load_latents(a.latents)
    n_eps = len(As)
    pool_eps = list(range(a.n_pool_eps))
    test_eps = list(range(n_eps - a.n_test_eps, n_eps))
    X, Y, _ = C.build_transitions(Zs, As, Rs, pool_eps)
    Xt, Yt, _ = C.build_transitions(Zs, As, Rs, test_eps)
    pool = C.Pool(X, Y)
    print(f"pool {len(X)} rows, test {len(Xt)} rows, in {X.shape[1]}, out {Y.shape[1]}", flush=True)
    ysd = Y[:, :C.Z_DIM].std(0) + 1e-6

    qi = rng.choice(len(Xt), a.n_cand, replace=False)
    Xq = Xt[qi]
    acc_idx = rng.choice(len(Xt), a.n_acc_queries, replace=False)

    results = []
    for H in a.H_list:
        ctx = pool.nearest_union(Xq, H)
        Xc, Yc = X[ctx], Y[ctx]
        for version in a.versions:
            for n_est in (1, 0):
                for kind, cls in (("batched", Batched), ("perdim", PerDim)):
                    tag = dict(kind=kind, version=version, n_est=n_est or "default", H=H)
                    try:
                        fit_s, call_s = time_config(cls(version, n_est), Xc, Yc, Xq, a.reps)
                        # accuracy: retrieved context around each query, predicted in chunks of 20
                        model, errs, rerr = cls(version, n_est), [], []
                        for c in np.array_split(acc_idx, max(1, a.n_acc_queries // 20)):
                            ci = pool.nearest_union(Xt[c], H)
                            pr = model.fit(X[ci], Y[ci]).predict(Xt[c])
                            errs.append(((pr[:, :C.Z_DIM] - Yt[c, :C.Z_DIM]) / ysd) ** 2)
                            rerr.append(np.abs(pr[:, -1] - Yt[c, -1]))
                        res = dict(tag, fit_s=fit_s, call_s=call_s,
                                   step_s=fit_s + a.P * a.n_iter * call_s,
                                   nrmse_dz=float(np.sqrt(np.concatenate(errs).mean())),
                                   mae_r=float(np.concatenate(rerr).mean()))
                    except Exception as ex:                     # record and continue
                        res = dict(tag, error=repr(ex)[:300])
                    print(json.dumps(res), flush=True)
                    results.append(res)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # reference: zero-change predictor, and a persistence-of-velocity predictor
    zero = float(np.sqrt(((Yt[acc_idx, :C.Z_DIM] / ysd) ** 2).mean()))
    vel = Xt[acc_idx, :C.Z_DIM] - Xt[acc_idx, C.Z_DIM:2 * C.Z_DIM]
    persist = float(np.sqrt((((vel - Yt[acc_idx, :C.Z_DIM]) / ysd) ** 2).mean()))
    out = dict(args=vars(a), pool_rows=len(X), baselines=dict(zero_nrmse=zero, velocity_nrmse=persist),
               results=results)
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out["baselines"]), flush=True)
