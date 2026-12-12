"""Summary of per-seed result files: python code/summ_dir.py results/main_obst [prefix]"""
import collections, glob, json, re, sys
import numpy as np
d = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else ""
g = collections.defaultdict(list)
for f in glob.glob(f"{d}/{pre}*.json"):
    k = re.sub(r"_s\d+\.json$", "", f.split("/")[-1])
    g[k] += json.load(open(f))["episodes"]
for k in sorted(g):
    r = np.array([e["ret"] for e in g[k]])
    ci = 1.96 * r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else 0.0
    h = np.mean([e.get("hits", -1) for e in g[k]]); p = np.mean([e.get("progress", np.nan) for e in g[k]])
    print(f"{k:28s} n={len(r):2d} ret {r.mean():6.1f} +- {ci:5.1f} min {r.min():6.0f} hits {h:5.2f} prog {p:.2f}")
