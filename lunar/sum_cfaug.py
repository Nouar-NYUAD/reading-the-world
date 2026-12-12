import json, glob, re, numpy as np
for g, v, c in (("lunar", "vlm2", "cnn2"), ("reacher", "vlm", "cnn"), ("bic", "vlm", "cnn")):
    print(f"== {g}")
    d = json.load(open(f"results/counterfactual/reader_{g}_cfaug_scores.json"))
    for r in (v, v + "_cfaug", c, c + "_cfaug"):
        rows = []
        for kind, x in d["readers"][r].items():
            corr = np.mean([s["corr"] for s in x["changed"].values()])
            ratio = np.mean([s["reader_change"] / max(s["reader_error"], 1e-6) for s in x["unchanged"].values()])
            rows.append(f"{kind}: corr {corr:.3f} spurious {ratio:.2f}x")
        print(f"  reader {r:12s} " + " | ".join(rows))
    p = json.load(open(f"results/counterfactual/pipe_{g}_cfaug_scores.json"))
    for r in ("oracle", v, v + "_cfaug", c, c + "_cfaug"):
        a = p["sources"][r]["all"]
        fk = [k for k in p["sources"][r] if "faster" in k]
        fe = np.mean([p["sources"][r][k]["rel_err_median"]["10"] for k in fk])
        ec = a.get("err_vs_change_median", {}).get("10")
        print(f"  pipeline {r:12s} all h10 rel {a['rel_err_median']['10']:.2f}  vs-change {ec if ec is None else round(ec, 2)}  faster-only h10 {fe:.2f}")
    for f in sorted(set(re.sub(r"_s\d+\.json$", "", x) for x in glob.glob(f"results/{g}/cfaug/planner_*_s*.json"))):
        E = [e for x in glob.glob(f + "_s*.json") for e in json.load(open(x))["episodes"]]
        print(f"  planner {f.split('/')[-1]:28s} n={len(E)} ret {np.mean([e['ret'] for e in E]):.1f} success {np.mean([e['landed'] for e in E]):.2f}")
