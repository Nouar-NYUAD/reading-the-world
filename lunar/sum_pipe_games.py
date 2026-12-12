import json, numpy as np
for g in ("lunar", "reacher", "bic"):
    d = json.load(open(f"results/counterfactual/pipe_{g}_scores.json"))
    fam = lambda s: "oracle" if s == "oracle" else ("gemma" if "gemma" in s else "vlm" if "vlm" in s else "cnn")
    kinds = [k for k in next(iter(d["sources"].values())) if k != "all"]
    print(f"== {g} (n={d['n']})")
    for k in kinds:
        g2 = {}
        for s, r in d["sources"].items():
            g2.setdefault(fam(s), []).append(r[k])
        row = "  ".join(f"{f}: read {np.mean([x['immediate_change_err_median'] for x in L]):.2f} h1 {np.mean([x['rel_err_median']['1'] for x in L]):.2f} h10 {np.mean([x['rel_err_median']['10'] for x in L]):.2f} ({len(L)})"
                        for f, L in g2.items())
        p = g2["oracle"][0]["rel_err_persist_median"]
        print(f"  {k:15s} persist h1 {p['1']:.2f} h10 {p['10']:.2f} | {row}")
