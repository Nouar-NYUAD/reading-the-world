"""Quick summary of the world-model-teacher runs (mean +- 95% t-CI, n) from results/main_vlm and the DAgger logs."""
import glob
import json
import os
import re

import numpy as np
from scipy import stats

R = "results/main_vlm"


def rets(name):
    out = []
    for f in glob.glob(f"{R}/{name}_s*.json"):
        if re.fullmatch(rf"{re.escape(name)}_s\d+\.json", os.path.basename(f)):
            out += [e["ret"] for e in json.load(open(f))["episodes"]]
    return np.asarray(out)


def fmt(x):
    if len(x) == 0:
        return "--"
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return f"{x.mean():6.1f} +- {h:5.1f} (n={len(x)}, min {x.min():.0f})"


names = ["vlm5_wmtrue_mlp", "cnn5_wmtrue_mlp"]
for r in ("vlm5", "cnn5"):
    names += [f"{r}_wmpriv_student", f"{r}_wm_student", f"{r}_expert_student"]
for n in names:
    print(f"{n:26s} std {fmt(rets(n))}   rc {fmt(rets(n + '_rc'))}")
for tag in ("cnn5_wmpriv", "cnn5_wm", "vlm5_wmpriv", "vlm5_wm"):
    its = []
    for it in range(3):
        x = [e["ret"] for f in glob.glob(f"results/distill/{tag}/eval_it{it}_s*.json") for e in json.load(open(f))["episodes"]]
        its.append(f"it{it} {np.mean(x):.0f} (n={len(x)})" if x else f"it{it} --")
    print(f"DAgger {tag:12s}", " | ".join(its))
