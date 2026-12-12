"""Return of the tuned pursuit expert (collect.EXPERT) as a function of action noise, on TUNING tracks (100+).
Same episode protocol as everything else. Usage (project root): python code/expert_noise.py --workers 30
"""
import argparse
import os
import sys
from multiprocessing import Pool as MPool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import common as C           # noqa: E402
from collect import EXPERT   # noqa: E402


def episode(args):
    noise, scale, seed = args
    env = C.make_env()
    env.reset(seed=1_000_000 + seed)
    for _ in range(C.SKIP_START):
        env.step(np.zeros(3, np.float32))
    cfg = dict(EXPERT, vmax=EXPERT["vmax"] * scale, vmin=EXPERT["vmin"] * scale)
    drv = C.PursuitDriver(np.random.default_rng(seed + 7), env, noise=noise, **cfg)
    ret, done = 0.0, False
    while not done:
        a = drv()
        for _ in range(C.REPEAT):
            _, r, term, trunc, _ = env.step(a)
            ret += r
            if term or trunc:
                done = True; break
    env.close()
    return noise, scale, ret


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 110)))
    a = p.parse_args()
    jobs = [(n, s, sd) for n in (0.0, 0.02, 0.05, 0.1, 0.2) for s in (1.0, 0.85) for sd in a.seeds]
    res = {}
    with MPool(a.workers) as pool:
        for n, s, r in pool.imap_unordered(episode, jobs):
            res.setdefault((n, s), []).append(r)
    for (n, s), r in sorted(res.items()):
        print(f"noise {n:4.2f} speed x{s:.2f}: return {np.mean(r):7.1f} [{np.min(r):.0f}, {np.max(r):.0f}]", flush=True)
