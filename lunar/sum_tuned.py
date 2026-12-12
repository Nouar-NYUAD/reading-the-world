import glob, json, os, re, sys, numpy as np
root = sys.argv[1]
def ep(d, name):
    E = [e for f in glob.glob(f"{d}/{name}_s[0-9]*.json") for e in json.load(open(f))["episodes"]]
    return (np.mean([e["ret"] for e in E]), np.mean([e["landed"] for e in E])) if len(E) == 30 else None
sizes = sorted({re.sub(r"_seed\d$", "", os.path.basename(os.path.dirname(d))) for d in glob.glob(f"results/{root}/scale/*/tuned")},
               key=lambda s: 10**9 if s == "nfull" else int(s[1:]))
for n in sizes:
    dirs = [d for d in glob.glob(f"results/{root}/scale/{n}*/tuned") if re.fullmatch(rf"{n}(_seed\d)?", os.path.basename(os.path.dirname(d)))]
    lams = [open(f"{d}/lam.txt").read().strip() for d in dirs if os.path.exists(f"{d}/lam.txt")]
    row = [f"{n:6s} lam {','.join(lams):10s}"]
    for name in ("planner_true", "planner_vlm", "planner_vlm_rc", "planner_cnn"):
        v = [x for x in (ep(f"{d}/main", name) for d in dirs) if x]
        row.append(f"{name[8:]:7s} {np.mean([x[0] for x in v]):7.1f} ({np.mean([x[1] for x in v])*100:3.0f}%) [{len(v)}]" if v else f"{name[8:]:7s} -")
    print("  ".join(row))
