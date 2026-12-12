import glob, json, os, re, sys, numpy as np
root = sys.argv[1]; sizes = sys.argv[2:]
def ep(d, name):
    E = [e for f in glob.glob(f"{d}/{name}_s[0-9]*.json") for e in json.load(open(f))["episodes"]]
    return (np.mean([e["ret"] for e in E]), np.mean([e["landed"] for e in E])) if E else None
for n in sizes:
    dirs = [f"results/{root}/scale/n{n}{s}" for s in ("", "_seed1", "_seed2")]
    row = [f"n={n:>4s}"]
    for name in ("planner_true", "planner_vlm", "planner_vlm_rc", "planner_cnn"):
        v = [ep(d, name) for d in dirs if os.path.isdir(d)]
        v = [x for x in v if x]
        row.append(f"{name[8:]:8s} {np.mean([x[0] for x in v]):7.1f} ({np.mean([x[1] for x in v])*100:3.0f}%) [{len(v)} seeds]" if v else f"{name[8:]:8s} -")
    print("  ".join(row))
