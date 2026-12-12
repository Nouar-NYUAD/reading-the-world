import json, numpy as np
for g in ("lunar", "reacher", "bic"):
    d = json.load(open(f"results/counterfactual/reader_{g}_scores.json"))
    print(f"== {g} ({d['n_pairs']} pairs)")
    for kind in next(iter(d["readers"].values())):
        for fam in ("vlm", "cnn"):
            rs = [r for r in d["readers"] if r.startswith(fam)]
            corr = np.mean([np.mean([v["corr"] for v in d["readers"][r][kind]["changed"].values()]) for r in rs])
            ratio = np.mean([np.mean([v["reader_change"] / max(v["reader_error"], 1e-6) for v in d["readers"][r][kind]["unchanged"].values()]) for r in rs])
            print(f"  {kind:12s} {fam} ({len(rs)}): changed-variable corr {corr:.3f} | spurious change / own error {ratio:.2f}")
