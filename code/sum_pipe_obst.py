import json, numpy as np
d = json.load(open("results/counterfactual/pipe_obst_scores.json"))
fam = lambda s: "oracle" if s == "oracle" else ("gemma" if "gemma" in s else "qwen" if "qwen" in s else "cnn")
for kind, srcs in d["results"].items():
    g = {}
    for src, wms in srcs.items():
        g.setdefault(fam(src), []).append(wms)
    for f, L in g.items():
        m = lambda wm, key, h=None: np.mean([w[wm][key] if h is None else w[wm][key][h] for w in L])
        print(f"{kind:12s} {f:6s} seeds={len(L)} n={L[0]['multistep_mlp']['n']:3d}  read-change err {m('multistep_mlp','immediate_change_err_median'):.2f}"
              f" | multistep h1 {m('multistep_mlp','rel_err_median','1'):.2f} h10 {m('multistep_mlp','rel_err_median','10'):.2f}"
              f" | planner h10 {m('planner_mlp','rel_err_median','10'):.2f} | persistence h10 {m('multistep_mlp','rel_err_persist_median','10'):.2f}")
