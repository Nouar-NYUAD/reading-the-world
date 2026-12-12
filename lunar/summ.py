import collections, glob, json, re, sys
import numpy as np
g = collections.defaultdict(list)
for f in glob.glob((sys.argv[1] if len(sys.argv) > 1 else "results/lunar/main") + "/*.json"):
    k = re.sub(r"_s\d+\.json$", "", f.split("/")[-1]); g[k] += json.load(open(f))["episodes"]
for k in sorted(g):
    r = np.array([e["ret"] for e in g[k]])
    print(f"{k:26s} n={len(r):2d} ret {r.mean():7.1f} +- {1.96 * r.std(ddof=1) / np.sqrt(len(r)):5.1f} landed {np.mean([e['landed'] for e in g[k]]):.2f}")
