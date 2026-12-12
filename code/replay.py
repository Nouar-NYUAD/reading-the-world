"""Replay a logged episode (deterministic env + logged actions) and print the true state every k steps.
Usage: python replay.py results/runs/true_mlp_P10_s0.json [--every 5] [--upto 120]
"""
import argparse
import json

import numpy as np

import common as C

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--upto", type=int, default=120)
    a = p.parse_args()
    r = json.load(open(a.run))
    e = r["episodes"][0]
    env = C.make_env(domain_randomize=r["args"].get("domain_randomize", False))
    env.reset(seed=1_000_000 + e["seed"])
    for _ in range(C.SKIP_START):
        env.step(np.zeros(3, np.float32))
    print(f"{'step':>4s} {'offset':>7s} {'heading':>8s} {'curv':>6s} {'fwd':>6s} {'grass':>5s} {'prog':>5s} | "
          f"{'steer':>6s} {'gas':>5s} {'brake':>5s} {'predR':>6s} {'r':>6s}")
    for t, l in enumerate(e["log"][: a.upto]):
        s = C.true_state(env)
        if t % a.every == 0:
            print(f"{t:4d} {s[0]:7.2f} {s[1]:8.2f} {s[2]:6.2f} {s[4]:6.1f} {int(s[7]):5d} {s[-1]:5.2f} | "
                  f"{l['a'][0]:6.2f} {l['a'][1]:5.2f} {l['a'][2]:5.2f} {l.get('pred_R', float('nan')):6.1f} {l['r']:6.2f}")
        for _ in range(C.REPEAT):
            _, _, term, trunc, _ = env.step(np.asarray(l["a"], np.float32))
            if term or trunc:
                break
