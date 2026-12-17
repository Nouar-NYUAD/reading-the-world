"""Tables, numbers and figures of the paper (v4: four tasks, three training seeds) straight from the result files.
Run in /scratch/$USER/carracing:  python code/paper_v4.py   -> paper_v4/{tables/*.tex, figures/*.pdf, numbers.tex, all.json}
Every number in the paper comes from here: means over the three training seeds of the per-seed mean over the test
episodes (30 test seeds; CarRacing with obstacles: test tracks 10-29), +- the standard deviation over the seeds.
File names are matched exactly (<name>_s<k>.json), so e.g. <name>_shape_s<k>.json is never counted as <name>."""
import glob
import json
import os
import re
import sys

import numpy as np

if os.environ.get("PAPER_TRACE") == "1":                  # record every input file read -> paper_v4/inputs.txt (release)
    import atexit
    import builtins
    _READ = set()
    _open, _npload = builtins.open, np.load

    def _rec(f, mode="r"):
        if isinstance(f, (str, os.PathLike)) and "r" in str(mode) and os.path.isfile(f):
            _READ.add(os.path.relpath(os.path.abspath(f)))

    def _traced_open(f, mode="r", *a, **k):
        _rec(f, mode)
        return _open(f, mode, *a, **k)

    def _traced_npload(f, *a, **k):
        _rec(f)
        return _npload(f, *a, **k)
    builtins.open, np.load = _traced_open, _traced_npload
    atexit.register(lambda: _open("paper_v4/inputs.txt", "w").write("\n".join(sorted(_READ)) + "\n"))

OUT = "paper_v4"
TAB, FIG = f"{OUT}/tables", f"{OUT}/figures"
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
NUM = {}          # macro name -> text
# random-init DINOv2 control (DINO_RANDOM_INIT=1): readers results/<R>/readers/<DR>[_seed<S>] and
# results/vlmft/<DR>_obst_nz[_seed<S>], planners results/<R>/<DR>/planner_<DR>..., CarRacing students ob_<DR>nz_wmpriv_...
DR = os.environ.get("DINORAND", "dinorand")
# the same control at the learning rate chosen per task on seed 0's validation R^2 (jobs/submit_dinorand_sweep.sh, then
# jobs/submit_dinorand_tuned.sh: lr in {1e-4, 3e-5, 1e-5}, gradient-norm clip 1.0, three times the epochs), and the
# pretrained DINOv2 with all weights trained like the random-init control, no LoRA (DINO_FULL_FT=1; jobs/submit_dinoft.sh),
# and the frozen pretrained DINOv2, only the head trained (DINO_FROZEN=1; jobs/submit_dinofz.sh): family "dinofz"
DRT = {"obst": "dinorand_lr3e5", "lunar": "dinorand_lr1e4", "reacher": "dinorand_lr1e4", "bic": "dinorand_lr1e5"}
SWEEP = ("1e-4", "3e-5", "1e-5")
ALL = {}          # everything, for checking


# ------------------------------------------------------------------------------------------------ loading
def episodes(d, name, tracks=None):
    """episodes of <d>/<name>_s<k>.json (exact name), k in tracks (None: all)."""
    E = []
    for f in glob.glob(os.path.join(d, f"{glob.escape(name)}_s*.json")):
        m = re.fullmatch(re.escape(name) + r"_s(\d+)\.json", os.path.basename(f))
        if not m or (tracks is not None and int(m[1]) not in tracks):
            continue
        try:
            E += json.load(open(f)).get("episodes", [])
        except (ValueError, OSError):
            BAD.add(f)                    # unreadable (e.g. empty after a crash): left out and listed at the end
    return E


BAD = set()


def dreamer(game, s, aug, mode):
    d = f"results/dreamerv3/{game}_size50m{'_aug' if aug else ''}_seed{s}"
    f = f"{d}/test_{mode}.jsonl"
    if not os.path.exists(f):
        return []
    E = {}
    for line in open(f):
        e = json.loads(line); E.setdefault(e["seed"], e)
    n = 20 if game == "carobst" else 30
    return [E[k] for k in sorted(E)][:n]


CAR_TRACKS = set(range(10, 30))
GAMES = ["obst", "lunar", "reacher", "bic"]
GNAME = {"obst": "CarRacing + obstacles", "lunar": "LunarLander", "reacher": "Reacher", "bic": "Ball-in-Cup"}
METRIC = {"obst": "ret", "lunar": "landed", "reacher": "landed", "bic": "ret"}     # main metric per task
N_EP = {"obst": 20, "lunar": 30, "reacher": 30, "bic": 30}


def seed_files(game, row, mode):
    """[(dir, name, tracks)] for seeds 0, 1, 2 of a row; mode '' (training colours) or '_rc' (unseen colours)."""
    rc = mode
    if game == "obst":
        T = CAR_TRACKS
        S = lambda s: "" if s == 0 else f"_seed{s}"  # noqa: E731
        main = lambda s: "results/main_obst" if s == 0 else "results/seeds/obst"  # noqa: E731
        table = {
            "planner_vlm": lambda s: ("results/seeds/obst", f"ob_vlmnz_wm_seed{s}{rc}", T),
            "planner_cnn": lambda s: ("results/seeds/obst", f"ob_cnnnz_wm_seed{s}{rc}", T),
            "planner_true": lambda s: ("results/seeds/obst", f"ob_true_wm_seed{s}", T),
            "student_vlm": lambda s: (main(s), f"ob_vlmnz_wmpriv{S(s)}_student{rc}", T),
            "student_cnn": lambda s: (main(s), f"ob_cnnnz_wmpriv{S(s)}_student{rc}", T),
            "student_gemma": lambda s: (main(s), f"ob_gemmanz_wmpriv{S(s)}_student{rc}", T),
            "student_dino": lambda s: ("results/seeds/obst", f"ob_dinonz_wmpriv_seed{s}_student{rc}", T),
            "planner_dino": lambda s: ("results/dino/obst", f"ob_dino_wm_seed{s}{rc}", T),
            "student_dinorand": lambda s: ("results/seeds/obst", f"ob_{DR}nz_wmpriv_seed{s}_student{rc}", T),
            "student_dinort": lambda s: ("results/seeds/obst", f"ob_{DRT['obst']}nz_wmpriv_seed{s}_student{rc}", T),
            "student_dinoft": lambda s: ("results/seeds/obst", f"ob_dinoftnz_wmpriv_seed{s}_student{rc}", T),
            "student_dinofz": lambda s: ("results/seeds/obst", f"ob_dinofznz_wmpriv_seed{s}_student{rc}", T),
            "imag_vlm": lambda s: ("results/seeds/obst", f"ob_vlmnz_dream_seed{s}{rc}", T),
            "imag_cnn": lambda s: ("results/seeds/obst", f"ob_cnnnz_dream_seed{s}{rc}", T),
            "imag_true": lambda s: ("results/seeds/obst", f"ob_true_dream_seed{s}", T),
            "vae": lambda s: (main(s), f"ob_vae_wm{S(s)}{rc}", T),
            "vaedr": lambda s: (main(s), f"ob_vaedr_wm{S(s)}{rc}", T),
            "norc_vlm": lambda s: ("results/norc/obst", f"ob_vlm_norc_wm_seed{s}{rc}", T),
            "norc_cnn": lambda s: ("results/norc/obst", f"ob_cnn_norc_wm_seed{s}{rc}", T),
            "cfaug_vlm": lambda s: ("results/cfaug/obst", f"ob_vlm_cfaug_wm_seed{s}{rc}", T),
            "cfaug_cnn": lambda s: ("results/cfaug/obst", f"ob_cnn_cfaug_wm_seed{s}{rc}", T),
        }
        for p in ("noise", "blur", "shape"):
            if mode == f"_{p}":
                table = {f"student_{k}": (lambda s, k=k, p=p: (main(s), f"ob_{k}nz_wmpriv{S(s)}_student_{p}", T))
                         for k in ("vlm", "cnn", "gemma")}
                table["student_dino"] = (lambda s, p=p: ("results/seeds/obst", f"ob_dinonz_wmpriv_seed{s}_student_{p}", T))
        return {k: [f(s) for s in range(3)] for k, f in table.items()}.get(row)
    R = game
    V, C = ("vlm2", "cnn2") if game == "lunar" else ("vlm", "cnn")
    S = lambda s: "" if s == 0 else f"_seed{s}"  # noqa: E731
    main = lambda s: f"results/{R}/main" if s == 0 else f"results/seeds/{R}"  # noqa: E731
    fix = lambda s: f"results/{R}/fix/main" if s == 0 else f"results/seeds/{R}/fix"  # noqa: E731
    img = lambda s: f"results/{R}/imag/main" if s == 0 else f"results/seeds/{R}/imag"  # noqa: E731
    vn = lambda s: V if s == 0 else "vlm"  # noqa: E731
    cn = lambda s: C if s == 0 else "cnn"  # noqa: E731
    table = {
        # the planner as tuned on the tuning seeds (fix: P / candidates / lam / world model; LunarLander: unchanged)
        "planner_vlm": lambda s: (fix(s), f"planner_{vn(s)}{S(s)}{rc}", None),
        "planner_cnn": lambda s: (fix(s), f"planner_{cn(s)}{S(s)}{rc}", None),
        "planner_true": lambda s: (fix(s), f"planner_true{S(s)}", None),
        # the first planner settings (all readers alike; the backbone comparison uses these)
        # Identical LunarLander settings use the later implementation's run in
        # both contexts; do not mix the legacy seed-0 run with later seeds.
        # Historical inputs remain released. See docs/lunar-provenance.json.
        "planner0_vlm": lambda s: (fix(s) if game == "lunar" else main(s), f"planner_{vn(s)}{S(s)}{rc}", None),
        "planner0_cnn": lambda s: (main(s), f"planner_{cn(s)}{S(s)}{rc}", None),
        "planner0_gemma": lambda s: (f"results/seeds/{R}", f"planner_gemma_seed{s}{rc}", None),
        "planner0_dino": lambda s: (f"results/{R}/dino", f"planner_dino{S(s)}{rc}", None),
        "planner0_dinorand": lambda s: (f"results/{R}/{DR}", f"planner_{DR}{S(s)}{rc}", None),
        "planner0_dinort": lambda s: (f"results/{R}/{DRT[R]}", f"planner_{DRT[R]}{S(s)}{rc}", None),
        "planner0_dinoft": lambda s: (f"results/{R}/dinoft", f"planner_dinoft{S(s)}{rc}", None),
        "planner0_dinofz": lambda s: (f"results/{R}/dinofz", f"planner_dinofz{S(s)}{rc}", None),
        "planner0_true": lambda s: (main(s), f"planner_true{S(s)}", None),
        "student_vlm": lambda s: (main(s), f"{V}_wmpriv{S(s)}_student{rc}", None),
        "student_cnn": lambda s: (main(s), f"{C}_wmpriv{S(s)}_student{rc}", None),
        "student_gemma": lambda s: (f"results/seeds/{R}", f"gemma_wmpriv_seed{s}_student{rc}", None),
        "imag_vlm": lambda s: (img(s), f"actor_{vn(s)}{S(s)}{rc}", None),
        "imag_cnn": lambda s: (img(s), f"actor_{cn(s)}{S(s)}{rc}", None),
        "imag_true": lambda s: (img(s), f"actor_true{S(s)}", None),
        "vae": lambda s: (main(s), f"vae_wm{rc}" if s == 0 else f"vae_seed{s}_wm{rc}", None),
        "vaedr": lambda s: (main(s), f"vaedr_wm{rc}" if s == 0 else f"vaedr_seed{s}_wm{rc}", None),
        "norc_vlm": lambda s: (f"results/{R}/norc", f"planner_vlm_norc{S(s)}{rc}", None),
        "norc_cnn": lambda s: (f"results/{R}/norc", f"planner_cnn_norc{S(s)}{rc}", None),
        # readers trained with moved scenes (seed 0 only; first planner settings)
        "cfaug_vlm": lambda s: (f"results/{R}/cfaug", f"planner_{V}_cfaug{rc}" if s == 0 else f"planner_vlm_cfaug_seed{s}{rc}", None),
        "cfaug_cnn": lambda s: (f"results/{R}/cfaug", f"planner_{C}_cfaug{rc}" if s == 0 else f"planner_cnn_cfaug_seed{s}{rc}", None),
    }
    return [table[row](s) for s in range(3)] if row in table else None


def stat(game, row, mode="", metric=None):
    """(mean over seeds, sd over seeds, per-seed means, episodes per seed) or None."""
    metric = metric or METRIC[game]
    if row in ("dreamer", "dreamer_aug"):
        g = {"obst": "carobst"}.get(game, game)
        per = [dreamer(g, s, row == "dreamer_aug", "rc" if mode == "_rc" else "std") for s in range(3)]
    else:
        spec = seed_files(game, row, mode)
        if spec is None:
            return None
        per = [episodes(d, n, t) for d, n, t in spec]
    vals, ns = [], []
    for E in per:
        if len(E) < N_EP[game]:           # incomplete runs are left out (never averaged in silently)
            ns.append(len(E)); continue
        v = [float(e[metric]) for e in E[:N_EP[game]]] if metric != "landed" else [float(bool(e["landed"])) for e in E[:N_EP[game]]]
        vals.append(np.mean(v) * (100 if metric == "landed" else 1)); ns.append(len(E))
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals)), vals, ns


def cell(game, row, mode="", bold=False, metric=None):
    r = stat(game, row, mode, metric)
    key = f"{game}/{row}{mode}/{metric or METRIC[game]}"
    ALL[key] = r
    if r is None:
        return "--"
    m, sd, vals, _ = r
    dec = 1 if (game == "reacher" and (metric or METRIC[game]) == "ret") else 0      # Reacher returns are small
    txt = (f"{m:.{dec}f}".replace("-", "$-$") + (f"$\\pm${sd:.{dec}f}" if len(vals) > 1 else "")
           + ("" if len(vals) == 3 else f"$^{{{len(vals)}}}$"))
    return f"\\textbf{{{txt}}}" if bold else txt


def macro(name, value):
    NUM[name] = value


def mval(game, row, mode=""):
    r = stat(game, row, mode)
    return None if r is None else r[0]


# ------------------------------------------------------------------------------------------------ main table
def table_main():
    rows = [("(Ours) planner, VLM reader", "planner_vlm"),
            ("(control) planner, CNN reader~\\citep{ha2018worldmodels}", "planner_cnn"),
            ("(Ours) DAgger student, VLM reader", "student_vlm"),
            ("(control) DAgger student, CNN reader~\\citep{ha2018worldmodels}", "student_cnn"),
            ("(Ours) imagination actor, VLM reader", "imag_vlm"),
            ("World Models VAE + planner", "vae"),
            ("VAE with recolouring + planner", "vaedr"),
            ("DreamerV3", "dreamer"),
            ("DreamerV3 with recolouring", "dreamer_aug"),
            ("\\emph{Planner on the simulator state}", "planner_true")]
    best = {}
    for g in GAMES:
        for mode in ("", "_rc"):
            vals = [(mval(g, r, mode) if r != "planner_true" else None) for _, r in rows]
            vals = [v if v is not None else -1e9 for v in vals]
            dec = 1 if g == "reacher" and METRIC[g] == "ret" else 0       # ties at the printed precision all bold
            best[(g, mode)] = {k for k, v in enumerate(vals) if round(v, dec) == round(max(vals), dec)}
    L = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{GNAME[g]}}}" for g in GAMES) + " \\\\",
         " & " + " & ".join(["\\multicolumn{2}{c}{return}", "\\multicolumn{2}{c}{landed (\\%)}",
                             "\\multicolumn{2}{c}{on target (\\%)}", "\\multicolumn{2}{c}{return}"]) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
         " & " + " & ".join(["train", "unseen"] * 4) + " \\\\", "\\midrule"]
    for i, (lab, r) in enumerate(rows):
        if r == "planner_true":
            L.append("\\midrule")
        cells = []
        for g in GAMES:
            for mode in ("", "_rc"):
                if r in ("planner_true", "imag_true") and mode == "_rc":
                    cells.append(""); continue
                cells.append(cell(g, r, mode, bold=(i in best[(g, mode)])))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/main.tex", "w", newline="\n").write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ backbones
def table_backbone():
    """Qwen vs Gemma vs CNN with the same downstream (games: the first planner settings; CarRacing: the student)."""
    rows = [("Qwen3-VL-2B (LoRA)", "vlm"), ("Gemma 4 E2B (LoRA)", "gemma"), ("DINOv2-base (LoRA)", "dino"),
            ("DINOv2-base, frozen", "dinofz"), ("DINOv2-base, all weights", "dinoft"),
            ("DINOv2-base, random init", "dinorand"),
            ("DINOv2-base, random init, tuned lr", "dinort"), ("CNN from scratch~\\citep{ha2018worldmodels}", "cnn")]
    key = {"obst": "student_{}", "lunar": "planner0_{}", "reacher": "planner0_{}", "bic": "planner0_{}"}
    L = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{GNAME[g]}}}" for g in GAMES) + " \\\\",
         " & " + " & ".join(["\\multicolumn{2}{c}{student: return}", "\\multicolumn{2}{c}{planner: landed (\\%)}",
                             "\\multicolumn{2}{c}{planner: on target (\\%)}", "\\multicolumn{2}{c}{planner: return}"]) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
         " & " + " & ".join(["train", "unseen"] * 4) + " \\\\", "\\midrule"]
    for lab, r in rows:
        lab += " (Ours)" if r in ("vlm", "gemma", "dino") else " (control)"
        cells = []
        for g in GAMES:
            for mode in ("", "_rc"):
                vals = {rr: mval(g, key[g].format(rr), mode) for _, rr in rows}
                b = max(vals, key=lambda k: -1e9 if vals[k] is None else vals[k])
                cells.append(cell(g, key[g].format(r), mode, bold=(b == r)))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/backbone.tex", "w", newline="\n").write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ what-if
def j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def whatif():
    out = {}
    # (1) world model on the simulator state: median relative effect error at h = 10 over all interventions, seeds 0-2
    # (relative to the true effect; Ball-in-Cup: relative to the size of the change, since its effect dies out: the
    # cup is pulled back, |E_10| -> 0)
    for g in ("lunar", "reacher", "bic"):
        errs, pers, zero = [], [], []
        for s in range(3):
            d = j(f"results/counterfactual/{g}_wm_seed{s}.json")
            if d is None:
                continue
            if g == "bic":
                z = np.load(f"results/counterfactual/{g}_wm_seed{s}.npz")
                e_k, p_k, z_k = [], [], []
                for k in d["kinds"]:
                    E, Eh, B = z[f"{k}_E"], z[f"{k}_Ehat"], z[f"{k}_base"]
                    n0 = np.linalg.norm(B[:, 0], axis=1) + 1e-9
                    e_k.append(np.median(np.linalg.norm(Eh[:, 9] - E[:, 9], axis=1) / n0))
                    p_k.append(np.median(np.linalg.norm(B[:, 9] - E[:, 9], axis=1) / n0))
                    z_k.append(np.median(np.linalg.norm(E[:, 9], axis=1) / n0))   # predicting no effect: |E| / |Delta|
                errs.append(np.mean(e_k)); pers.append(np.mean(p_k)); zero.append(np.mean(z_k))
                continue
            errs.append(np.mean([k["rel_err_median"]["10"] for k in d["kinds"].values()]))
            pers.append(np.mean([k["rel_err_persist_median"]["10"] for k in d["kinds"].values()]))
        out[f"wm_{g}"] = (errs, pers)
        out[f"wm_{g}_zero"] = zero if g == "bic" else [1.0]          # |E|-normalised: no effect scores exactly 1
    errs, pers = [], []
    for s in range(3):
        d = j(f"results/counterfactual/whatif_ext/ms_seed{s}.json")        # CarRacing, rich state, multi-step trained
        d0 = j(f"results/counterfactual/whatif_ext/base_seed{s}.json")     # the planner's one-step MLP
        if d and d0:
            errs.append((np.mean([k["rel_err_median"]["10"] for k in d0["kinds"].values()]),
                         np.mean([k["rel_err_median"]["10"] for k in d["kinds"].values()])))
            pers.append(np.mean([k["rel_err_persist_median"]["10"] for k in d["kinds"].values()]))
    out["wm_obst"] = (errs, pers)
    dp = j("results/counterfactual/whatif_ext/phys_aug_ms_seed0.json")
    out["wm_obst_phys"] = [np.mean([k["rel_err_median"]["10"] for k in j(f"results/counterfactual/whatif_ext/phys_aug_ms_seed{s}.json")["kinds"].values()])
                           for s in range(3) if j(f"results/counterfactual/whatif_ext/phys_aug_ms_seed{s}.json")] if dp else []
    # (2) the reader: correlation of its change with the true change; spurious change of the other variables / own error
    def reader_scores(path, fam):
        d = j(path)
        if d is None:
            return None
        rs = [r for r in d["readers"] if r.startswith(fam) and ("cfaug" in fam or "cfaug" not in r) and "norc" not in r]
        corr = [np.mean([np.mean([v["corr"] for v in x["changed"].values()]) for x in d["readers"][r].values()]) for r in rs]
        spur = [np.mean([np.mean([v["reader_change"] / max(v["reader_error"], 1e-6) for v in x["unchanged"].values()])
                         for x in d["readers"][r].values()]) for r in rs]
        return corr, spur
    for g in ("lunar", "reacher", "bic"):
        p = f"results/counterfactual/reader_{g}_all_scores.json"
        if not os.path.exists(p):
            p = f"results/counterfactual/reader_{g}_scores.json"
        for fam in ("vlm", "cnn", "gemma"):
            out[f"reader_{g}_{fam}"] = reader_scores(p, fam)
        ds = [reader_scores(f"results/counterfactual/reader_{g}_dino_seed{k}_scores.json", "dino") for k in range(3)]
        ds = [d_ for d_ in ds if d_ and d_[0]]
        out[f"reader_{g}_dino"] = ([x for d_ in ds for x in d_[0]], [x for d_ in ds for x in d_[1]]) if ds else None
        V = "vlm2" if g == "lunar" else "vlm"
        cs = [reader_scores(f"results/counterfactual/reader_{g}_cfaug_scores.json", V + "_cfaug")]
        cs += [reader_scores(f"results/counterfactual/reader_{g}_cfaug_seed{k}_scores.json", f"vlm_cfaug_seed{k}") for k in (1, 2)]
        cs = [c for c in cs if c and c[0]]
        out[f"reader_{g}_vlm_cfaug"] = ([x for c in cs for x in c[0]], [x for c in cs for x in c[1]]) if cs else None
    # CarRacing: blocks mirrored; obs_lat correlation and road-variable change / own error
    for fam, pat in (("vlm", "qwen2b_obst_nz*"), ("gemma", "gemma4_obst_nz*"), ("dino", "dino_obst_nz*"), ("cnn", "cnn_obst_nz*")):
        corr, spur = [], []
        for f in sorted(glob.glob(f"results/counterfactual/obst_reader_{pat}.json")):
            if "_norc" in f or "_cfaug" in f:
                continue
            d = j(f)
            corr.append(d["obs_lat_change_corr"])
            spur.append(np.mean([d["road_change_std"][k] / max(d["road_err_std"][k], 1e-6) for k in d["road_change_std"]]))
        out[f"reader_obst_{fam}"] = (corr, spur) if corr else None
    corr, spur = [], []
    for f in sorted(glob.glob("results/counterfactual/obst_reader_qwen2b_obst_nz_cfaug*.json")):
        d = j(f)
        corr.append(d["obs_lat_change_corr"])
        spur.append(np.mean([d["road_change_std"][k] / max(d["road_err_std"][k], 1e-6) for k in d["road_change_std"]]))
    out["reader_obst_vlm_cfaug"] = (corr, spur) if corr else None
    # (3) the whole method from pixels: median error at h = 10 relative to the size of the change, all interventions
    def pipe(path, srcs):
        d = j(path)
        if d is None:
            return {}
        res = {}
        for s in srcs:
            ks = [k for k in d["sources"] if (k == s or re.fullmatch(s + r"(_seed\d)?", k))]
            vals = [d["sources"][k]["all"].get("err_vs_change_median", d["sources"][k]["all"]["rel_err_median"])["10"] for k in ks]
            res[s] = vals
        return res
    for g in ("lunar", "reacher", "bic"):
        V, C = ("vlm2", "cnn2") if g == "lunar" else ("vlm", "cnn")
        p = f"results/counterfactual/pipe_{g}_all_scores.json"
        a = pipe(p if os.path.exists(p) else f"results/counterfactual/pipe_{g}_cfaug_scores.json", ["oracle", "vlm", "cnn", "gemma", V, C])
        b = pipe(f"results/counterfactual/pipe_{g}_cfaug_scores.json", [V + "_cfaug", C + "_cfaug"])
        bs = [pipe(f"results/counterfactual/pipe_{g}_cfaug_seed{k}_scores.json", [f"vlm_cfaug_seed{k}", f"cnn_cfaug_seed{k}"]) for k in (1, 2)]
        dz = j(p if os.path.exists(p) else f"results/counterfactual/pipe_{g}_cfaug_scores.json")
        tz = (dz or {}).get("sources", {}).get("oracle", {}).get("all", {}).get("true_effect_vs_change_median")
        out[f"pipe_{g}_zero"] = [tz["10"]] if tz else []
        out[f"pipe_{g}"] = {"oracle": a.get("oracle", []),
                            "vlm": a.get("vlm", []) + (a.get(V, []) if V != "vlm" else []),
                            "cnn": a.get("cnn", []) + (a.get(C, []) if C != "cnn" else []),
                            "gemma": a.get("gemma", []),
                            "dino": [x for k in range(3) for x in pipe(f"results/counterfactual/pipe_{g}_dino_seed{k}_scores.json",
                                                                         ["dino"]).get("dino", [])],
                            "vlm_cfaug": b.get(V + "_cfaug", []) + [x for k, d_ in zip((1, 2), bs) for x in d_.get(f"vlm_cfaug_seed{k}", [])],
                            "cnn_cfaug": b.get(C + "_cfaug", []) + [x for k, d_ in zip((1, 2), bs) for x in d_.get(f"cnn_cfaug_seed{k}", [])]}
    d = j("results/counterfactual/pipe_obst_scores.json")
    if d:
        res = {}
        for fam, pat in (("oracle", "oracle"), ("vlm", "qwen2b_obst_nz"), ("gemma", "gemma4_obst_nz"), ("cnn", "cnn_obst_nz")):
            vals = {"multistep_mlp": [], "planner_mlp": [], "persist": []}
            for kind, srcs in d["results"].items():
                for src, wms in srcs.items():
                    if (fam == "oracle" and src == "oracle") or (fam != "oracle" and pat in src
                                                                 and "_norc" not in src and "_cfaug" not in src):
                        vals["multistep_mlp"].append((kind, wms["multistep_mlp"]["rel_err_median"]["10"]))
                        vals["planner_mlp"].append((kind, wms["planner_mlp"]["rel_err_median"]["10"]))
                        vals["persist"].append((kind, wms["multistep_mlp"]["rel_err_persist_median"]["10"]))
            res[fam] = vals
        vd = {"multistep_mlp": [], "planner_mlp": [], "persist": []}
        for f in sorted(glob.glob("results/counterfactual/pipe_obst_dino_seed*_scores.json")):
            for kind, srcs in j(f)["results"].items():
                for src, wms in srcs.items():
                    if "dino_obst_nz" in src:
                        vd["multistep_mlp"].append((kind, wms["multistep_mlp"]["rel_err_median"]["10"]))
                        vd["planner_mlp"].append((kind, wms["planner_mlp"]["rel_err_median"]["10"]))
        res["dino"] = vd
        vals = []
        for f in sorted(glob.glob("results/counterfactual/pipe_obst_cfaug_seed*_scores.json")):
            for kind, srcs in j(f)["results"].items():
                for src, wms in srcs.items():
                    if "qwen2b_obst_nz_cfaug" in src:
                        vals.append((kind, wms["multistep_mlp"]["rel_err_median"]["10"]))
        res["vlm_cfaug"] = {"multistep_mlp": vals, "planner_mlp": [], "persist": []}
        out["pipe_obst"] = res
    ALL["whatif"] = out
    return out


def table_whatif(W):
    f = lambda v: "--" if not v else (f"{np.mean(v):.2f}" + (f"$\\pm${np.std(v):.2f}" if len(v) > 1 else ""))  # noqa: E731
    L = ["\\begin{tabular}{lcccc}", "\\toprule",
         " & " + " & ".join(GNAME[g] for g in GAMES) + " \\\\", "\\midrule",
         "\\multicolumn{5}{l}{\\emph{World model on the simulator state} (error of the predicted effect after 10 decisions)} \\\\"]
    e_o = [x[0] for x in W["wm_obst"][0]]                 # the planner's own (one-step) world model, as for the games
    L.append("\\quad world model (Ours) & " + " & ".join([f(e_o)] + [f(W[f"wm_{g}"][0]) for g in ("lunar", "reacher", "bic")]) + " \\\\")
    L.append("\\quad change persists (reference) & " + " & ".join([f(W["wm_obst"][1])] + [f(W[f"wm_{g}"][1]) for g in ("lunar", "reacher", "bic")]) + " \\\\")
    L.append("\\quad no effect predicted (reference) & " + " & ".join([f([1.0])] + [f(W.get(f"wm_{g}_zero", [])) for g in ("lunar", "reacher", "bic")]) + " \\\\")
    L.append("\\multicolumn{5}{l}{\\emph{Reader on a changed image} (correlation of its change with the true change)} \\\\")
    for fam, lab in (("vlm", "Qwen3-VL-2B"), ("gemma", "Gemma 4 E2B"), ("dino", "DINOv2-base"), ("cnn", "CNN~\\citep{ha2018worldmodels}")):
        lab += " (control)" if fam == "cnn" else " (Ours)"
        L.append(f"\\quad {lab} & " + " & ".join(f(W.get(f"reader_{g}_{fam}", ([], []))[0] if W.get(f"reader_{g}_{fam}") else [])
                                                 for g in GAMES) + " \\\\")
    L.append("\\multicolumn{5}{l}{\\emph{\\quad\\ldots\\ change of the other readings, relative to the reader's own error}} \\\\")
    for fam, lab in (("vlm", "Qwen3-VL-2B"), ("gemma", "Gemma 4 E2B"), ("dino", "DINOv2-base"), ("cnn", "CNN~\\citep{ha2018worldmodels}")):
        lab += " (control)" if fam == "cnn" else " (Ours)"
        L.append(f"\\quad {lab} & " + " & ".join(f(W.get(f"reader_{g}_{fam}")[1] if W.get(f"reader_{g}_{fam}") else [])
                                                 for g in GAMES) + " \\\\")
    L.append("\\quad Qwen3-VL-2B, moved-scene training (Ours) & " + " & ".join(
        f(W.get(f"reader_{g}_vlm_cfaug")[1] if W.get(f"reader_{g}_vlm_cfaug") else []) for g in GAMES) + " \\\\")
    L.append("\\multicolumn{5}{l}{\\emph{Whole method from pixels} (error of the predicted effect after 10 decisions, relative to the change)} \\\\")
    po = W.get("pipe_obst", {})
    blk = lambda fam: [v for k, v in po.get(fam, {}).get("multistep_mlp", []) if k == "block_mirror"]  # noqa: E731
    for fam, lab in (("oracle", "simulator state (reference)"), ("vlm", "Qwen3-VL-2B reader"), ("gemma", "Gemma 4 E2B reader"),
                     ("dino", "DINOv2-base reader"),
                     ("cnn", "CNN reader~\\citep{ha2018worldmodels}")):
        if fam != "oracle":
            lab += " (control)" if fam == "cnn" else " (Ours)"
        L.append(f"\\quad {lab} & " + " & ".join([f(blk(fam))] + [f(W[f"pipe_{g}"].get(fam, [])) for g in ("lunar", "reacher", "bic")]) + " \\\\")
        if fam == "oracle":                               # CarRacing block is |E|-normalised (no effect = 1), the games |Delta|
            L.append("\\quad no effect predicted (reference) & " + " & ".join([f([1.0])] + [f(W.get(f"pipe_{g}_zero", [])) for g in ("lunar", "reacher", "bic")]) + " \\\\")
    L.append("\\quad Qwen3-VL-2B reader, moved-scene training (Ours) & " + " & ".join(
        [f(blk("vlm_cfaug"))] + [f(W[f"pipe_{g}"].get("vlm_cfaug", [])) for g in ("lunar", "reacher", "bic")]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/whatif.tex", "w", newline="\n").write("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ data
STEPS_PER_EP = {"lunar": None, "reacher": 50, "bic": 1000}       # simulator steps per episode of our offline data
REPEAT = {"lunar": 2, "reacher": 1, "bic": 4, "obst": 4}


def data_steps(game, n_eps_total):
    """simulator steps (the env's own step: LunarLander / CarRacing frames, Reacher / Ball-in-Cup control steps) of the
    offline data of n episodes (mean episode length of the training data)."""
    return int(n_eps_total * steps_per_episode(game))


DATA_SUMMARY = "results/data_summary.json"     # mean simulator steps per offline episode, so the paper can be rebuilt
                                               # from the released result files without the frame data (data/)


def steps_per_episode(game):
    S = json.load(open(DATA_SUMMARY)) if os.path.exists(DATA_SUMMARY) else {}
    d = {"lunar": "data/lunar/train", "reacher": "data/reacher/train", "bic": "data/bic/train"}.get(game)
    if game == "obst" and os.path.exists("data/states_truerich_obst.npz"):
        z = np.load("data/states_truerich_obst.npz")
        S[game] = float(z["n_act"].mean() * 4 + 50)
    elif game != "obst" and glob.glob(f"{d}/ep_*.npz"):
        fs = sorted(glob.glob(f"{d}/ep_*.npz"))[:200]
        S[game] = float(np.mean([len(np.load(f)["actions"]) for f in fs]) * REPEAT[game])
    elif game not in S:
        raise FileNotFoundError(f"neither the offline data of {game} nor {DATA_SUMMARY}")
    else:
        return S[game]
    json.dump(S, open(DATA_SUMMARY, "w"), indent=1)
    return S[game]


def dreamer_curve(game, aug=False):
    """training-episode scores vs simulator steps (DreamerV3 counts decisions; x REPEAT for our games adapter)."""
    g = {"obst": "carobst"}.get(game, game)
    curves = []
    for s in range(3):
        f = f"results/dreamerv3/{g}_size50m{'_aug' if aug else ''}_seed{s}/train/scores.jsonl"
        if not os.path.exists(f):
            continue
        E = [json.loads(l) for l in open(f)]
        st = np.array([e["step"] for e in E], float) * (1 if game == "bic" else REPEAT[game])
        sc = np.array([e["episode/score"] for e in E], float)
        curves.append((st, sc))
    return curves


def scale_points(game):
    """(simulator steps, mean, sd, n seeds) per data size for the VLM and the CNN reader (games: planner with lam
    re-tuned per data size; CarRacing: the DAgger student), metric: return."""
    pts = {"vlm": [], "cnn": [], "true": []}
    if game == "obst":
        for F in ("0.1", "0.25", "0.5", "1"):
            n = int(round(float(F) * 270)) + 30
            for r in ("vlm", "cnn"):
                vals = []
                for s in range(3):
                    if F == "1":
                        d, nm = ("results/main_obst" if s == 0 else "results/seeds/obst"), f"ob_{r}nz_wmpriv{'' if s == 0 else f'_seed{s}'}_student"
                    else:
                        d, nm = "results/scale/obst", f"ob_{r}nz_f{F}{'' if s == 0 else f'_seed{s}'}_student"
                    E = episodes(d, nm, CAR_TRACKS)
                    if len(E) == 20:
                        vals.append(np.mean([e["ret"] for e in E]))
                if vals:
                    pts[r].append((data_steps(game, n), float(np.mean(vals)), float(np.std(vals)), len(vals)))
        return pts
    sizes = {"lunar": [50, 150, 400], "reacher": [25, 75, 150], "bic": [20, 50, 100]}[game]
    full = {"lunar": 970, "reacher": 370, "bic": 170}[game]
    for n in sizes + ["full"]:
        dirs = [f"results/{game}/scale/n{n}{'' if s == 0 else f'_seed{s}'}/tuned/main" for s in range(3)]
        for r in ("vlm", "cnn", "true"):
            vals = []
            for d in dirs:
                E = episodes(d, f"planner_{r}")
                if len(E) == 30:
                    vals.append(np.mean([e["ret"] for e in E]))
            if vals:
                pts[r].append((data_steps(game, (full if n == "full" else n) + 30), float(np.mean(vals)), float(np.std(vals)), len(vals)))
    return pts


# ------------------------------------------------------------------------------------------------ figures
def figures(W):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import figstyle as S
    S.apply()
    TITLE = {"obst": "CarRacing + obstacles", "lunar": "LunarLander", "reacher": "Reacher", "bic": "Ball-in-Cup"}
    XLAB = {"obst": "return", "lunar": "landed (%)", "reacher": "on target (%)", "bic": "return"}
    # main results: one row per system, filled = training colours, open = unseen colours, bars = sd over seeds
    ROWS = [("planner_vlm", "VLM planner (Ours)", S.VLM), ("student_vlm", "VLM DAgger student (Ours)", S.VLM),
            ("planner_cnn", "CNN planner (control)", S.CNN), ("vae", "World Models VAE", S.VAE),
            ("vaedr", "VAE + recolouring", S.VAE), ("dreamer", "DreamerV3", S.DREAMER),
            ("dreamer_aug", "DreamerV3 + recolouring", S.DREAMER)]
    ys = np.array([0, 1, 2, 3.5, 4.5, 5.5, 6.5])          # gap between ours and the baselines
    fig, axs = plt.subplots(1, 4, figsize=(S.TEXT_W, 2.05), sharey=True)
    for ax, g in zip(axs, GAMES):
        ref = stat(g, "planner_true")
        if ref:
            ax.axvline(ref[0], color=S.REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for y, (r, _, col) in zip(ys, ROWS):
            st = [stat(g, r, m) for m in ("", "_rc")]
            if st[0] and st[1]:
                ax.plot([st[0][0], st[1][0]], [y, y], color=col, lw=1.0, alpha=0.45, zorder=2, solid_capstyle="round")
            for k, s_ in enumerate(st):
                if s_ is None:
                    continue
                dy = -0.13 if k == 0 else 0.13
                ax.errorbar(s_[0], y + dy, xerr=s_[1], fmt="none", ecolor=col, elinewidth=0.6, capsize=0, zorder=3)
                ax.plot(s_[0], y + dy, "o", ms=4.2, mfc=col if k == 0 else "white", mec=col, mew=1.0, zorder=4)
        ax.set_title(TITLE[g])
        ax.set_xlabel(XLAB[g], labelpad=1)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x"); ax.set_axisbelow(True)
        if METRIC[g] == "landed":
            ax.set_xlim(-5, 105); ax.set_xticks([0, 50, 100])
        elif g == "bic":
            ax.set_xticks([0, 500, 1000])
    axs[0].set_yticks(ys); axs[0].set_yticklabels([lab for _, lab, _ in ROWS]); axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", labelcolor=S.INK)
    handles = [Line2D([], [], ls="none", marker="o", ms=4.2, mfc=S.MUTED, mec=S.MUTED, label="training colours"),
               Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=S.MUTED, mew=1.0, label="unseen colours"),
               Line2D([], [], color=S.REF, lw=0.7, ls=(0, (3, 2)), label="planner on the simulator state (reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.6, -0.1), handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(f"{FIG}/main_results.pdf", bbox_inches="tight"); plt.close(fig)
    # data
    fig, axs = plt.subplots(1, 4, figsize=(S.TEXT_W, 1.45))
    for ax, g in zip(axs, GAMES):
        for aug, ls, lab in ((False, "-", "DreamerV3 (training episodes)"), (True, (0, (4, 1.5)), "DreamerV3 + recolouring")):
            cv = dreamer_curve(g, aug)
            if cv:
                grid = np.linspace(0, min(c[0].max() for c in cv), 60)
                ys_ = []
                for st, sc in cv:
                    k = 20
                    sm = np.convolve(sc, np.ones(k) / k, mode="valid"); stm = st[k - 1:]
                    ys_.append(np.interp(grid, stm, sm))
                ax.plot(grid, np.mean(ys_, 0), color=S.DREAMER, lw=1.1, ls=ls, label=lab, zorder=2)
        P = scale_points(g)
        for r, col, mk, lab in (("vlm", S.VLM, "o", "VLM reader (Ours)"), ("cnn", S.CNN, "s", "CNN reader (control)"),
                                ("true", S.REF, "D", "simulator state (reference)")):
            if P.get(r):
                xs, ms, sds, _ = zip(*P[r])
                ax.errorbar(xs, ms, yerr=sds, color=col, marker=mk, ms=3.2, mfc=col, mec="white", mew=0.5, lw=1.0,
                            elinewidth=0.6, capsize=0, label=lab, zorder=3)
        ax.set_xscale("log"); ax.set_title(TITLE[g])
        ax.set_xlabel("steps of data", labelpad=1)
        ax.grid(axis="y"); ax.set_axisbelow(True)
    axs[0].set_ylabel("return", labelpad=1)
    hs = {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    order = ["VLM reader (Ours)", "CNN reader (control)", "simulator state (reference)", "DreamerV3 (training episodes)",
             "DreamerV3 + recolouring"]
    fig.legend([hs[l] for l in order if l in hs], [l for l in order if l in hs], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.2), handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(f"{FIG}/data.pdf", bbox_inches="tight"); plt.close(fig)
    ALL["scale"] = {g: scale_points(g) for g in GAMES}




# ------------------------------------------------------------------------------------------------ appendix tables
def table_full(game):
    rows = [("planner, VLM reader (Qwen3-VL-2B)", "planner_vlm"), ("planner, CNN reader", "planner_cnn"),
            ("planner, simulator state", "planner_true")]
    if game != "obst":
        rows += [("planner, first settings, VLM reader", "planner0_vlm"), ("planner, first settings, Gemma reader", "planner0_gemma"),
                 ("planner, first settings, DINOv2 reader", "planner0_dino"),
                 ("planner, first settings, CNN reader", "planner0_cnn"), ("planner, first settings, simulator state", "planner0_true")]
    if game == "obst":
        rows += [("planner, DINOv2 reader", "planner_dino"), ("DAgger student, DINOv2 reader", "student_dino")]
    rows += [("DAgger student, VLM reader (Qwen3-VL-2B)", "student_vlm"), ("DAgger student, Gemma reader", "student_gemma"),
             ("DAgger student, CNN reader", "student_cnn"), ("actor in imagination, VLM reader", "imag_vlm"),
             ("actor in imagination, CNN reader", "imag_cnn"), ("actor in imagination, simulator state", "imag_true"),
             ("planner, first settings, VLM reader without recolouring", "norc_vlm"), ("planner, first settings, CNN reader without recolouring", "norc_cnn"),
             ("planner, first settings, VLM reader with moved scenes", "cfaug_vlm"),
             ("planner, first settings, CNN reader with moved scenes", "cfaug_cnn"),
             ("World Models VAE + planner", "vae"), ("VAE with recolouring + planner", "vaedr"),
             ("DreamerV3", "dreamer"), ("DreamerV3 with recolouring", "dreamer_aug")]
    two = game in ("lunar", "reacher")
    head = "& \\multicolumn{2}{c}{return} " + ("& \\multicolumn{2}{c}{success (\\%)} " if two else "") + "\\\\"
    L = ["\\begin{tabular}{l" + ("rrrr" if two else "rr") + "}", "\\toprule", head,
         "& train & unseen " + ("& train & unseen " if two else "") + "\\\\", "\\midrule"]
    if game == "obst":
        rows = [(lab.replace("planner, first settings,", "planner,"), r) for lab, r in rows]
    for lab, r in rows:
        if r not in ("vae", "vaedr", "dreamer", "dreamer_aug"):
            lab += " (reference)" if r.endswith("true") else (" (control)" if r.endswith("_cnn") else " (Ours)")
            if r.endswith("_cnn"):
                lab = lab.replace("CNN reader", "CNN reader~\\citep{ha2018worldmodels}")
        cs = []
        for metric in (["ret", "landed"] if two else ["ret"]):
            for mode in ("", "_rc"):
                cs.append("" if (r.endswith("true") and mode) else cell(game, r, mode, metric=metric))
        if all(c in ("--", "") for c in cs):
            continue
        L.append(lab + " & " + " & ".join(cs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/full_{game}.tex", "w", newline="\n").write("\n".join(L) + "\n")


def table_perturb():
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule", " & train & unseen colours & pixel noise & blur & triangular blocks \\\\", "\\midrule"]
    for lab, r in (("DAgger student, Qwen3-VL-2B reader", "vlm"), ("DAgger student, Gemma reader", "gemma"),
                   ("DAgger student, DINOv2 reader", "dino"), ("DAgger student, CNN reader~\\citep{ha2018worldmodels}", "cnn")):
        lab += " (control)" if r == "cnn" else " (Ours)"
        cs = [cell("obst", f"student_{r}", m) for m in ("", "_rc", "_noise", "_blur", "_shape")]
        L.append(lab + " & " + " & ".join(cs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/perturb.tex", "w", newline="\n").write("\n".join(L) + "\n")


def numbers():
    """inline numbers of the text"""
    def put(name, game, row, mode="", metric=None):
        r = stat(game, row, mode, metric)
        fmt = "{:.1f}" if (game == "reacher" and metric == "ret") else "{:.0f}"
        f = lambda v: fmt.format(v).replace("-", "$-$")  # noqa: E731
        macro(name, "--" if r is None else f(r[0]))
        macro(name + "Sd", "--" if r is None else f(r[1]))
        macro(name + "N", "--" if r is None else str(len(r[2])))          # seeds behind the number
    for g, G in (("obst", "Obst"), ("lunar", "Lunar"), ("reacher", "Reacher"), ("bic", "Bic")):
        for row, R in (("planner_vlm", "PlanVlm"), ("planner_cnn", "PlanCnn"), ("planner_true", "PlanTrue"),
                       ("student_vlm", "StudVlm"), ("student_cnn", "StudCnn"), ("student_gemma", "StudGemma"),
                       ("imag_vlm", "ImagVlm"), ("imag_true", "ImagTrue"), ("vae", "Vae"), ("vaedr", "Vaedr"),
                       ("dreamer", "Dream"), ("dreamer_aug", "DreamAug"), ("planner0_vlm", "PlanZVlm"),
                       ("planner0_gemma", "PlanZGemma"), ("planner0_cnn", "PlanZCnn"), ("norc_vlm", "NorcVlm"), ("norc_cnn", "NorcCnn"),
                       ("planner0_dino", "PlanZDino"), ("student_dino", "StudDino"), ("planner_dino", "PlanDino"),
                       ("planner0_dinorand", "PlanZDinorand"), ("student_dinorand", "StudDinorand"),
                       ("planner0_dinort", "PlanZDinort"), ("student_dinort", "StudDinort"),
                       ("planner0_dinoft", "PlanZDinoft"), ("student_dinoft", "StudDinoft"),
                       ("planner0_dinofz", "PlanZDinofz"), ("student_dinofz", "StudDinofz")):
            for mode, M in (("", ""), ("_rc", "Rc")):
                put(f"{G}{R}{M}", g, row, mode)
                if g in ("lunar", "reacher"):
                    put(f"{G}{R}{M}Ret", g, row, mode, metric="ret")


def numbers_whatif(W):
    m = lambda v: "--" if not v else f"{np.mean(v):.2f}"  # noqa: E731
    G = {"obst": "Obst", "lunar": "Lunar", "reacher": "Reacher", "bic": "Bic"}
    for g in ("lunar", "reacher", "bic"):
        macro(f"WmErr{G[g]}", m(W[f"wm_{g}"][0])); macro(f"WmPersist{G[g]}", m(W[f"wm_{g}"][1]))
        macro(f"WmZero{G[g]}", m(W.get(f"wm_{g}_zero", []))); macro(f"PipeZero{G[g]}", m(W.get(f"pipe_{g}_zero", [])))
        for k in ("oracle", "vlm", "cnn", "gemma", "dino", "vlm_cfaug", "cnn_cfaug"):
            macro(f"Pipe{G[g]}{k.replace('_cfaug', 'Aug').capitalize()}", m(W[f"pipe_{g}"].get(k, [])))
    macro("WmErrObst", m([x[0] for x in W["wm_obst"][0]])); macro("WmErrObstMs", m([x[1] for x in W["wm_obst"][0]]))
    macro("WmPersistObst", m(W["wm_obst"][1])); macro("WmErrObstPhys", m(W["wm_obst_phys"]))
    for g in GAMES:
        for fam in ("vlm", "cnn", "gemma", "dino", "vlm_cfaug"):
            r = W.get(f"reader_{g}_{fam}")
            nm = fam.replace("_cfaug", "Aug").capitalize()
            macro(f"RdCorr{G[g]}{nm}", m(r[0]) if r else "--"); macro(f"RdSpur{G[g]}{nm}", m(r[1]) if r else "--")
    po = W.get("pipe_obst", {})
    for fam in ("oracle", "vlm", "cnn", "gemma", "dino", "vlm_cfaug"):
        for kind, K in (("block_mirror", "Block"), ("lat_shift", "Lat"), ("fwd_faster", "Fwd")):
            v = [x for k, x in po.get(fam, {}).get("multistep_mlp", []) if k == kind]
            v0 = [x for k, x in po.get(fam, {}).get("planner_mlp", []) if k == kind]
            pr = [x for k, x in po.get(fam, {}).get("persist", []) if k == kind]
            F = fam.replace("_cfaug", "aug").capitalize()
            macro(f"PipeObst{K}{F}", m(v)); macro(f"PipeObst{K}{F}One", m(v0))
            if fam == "oracle":
                macro(f"PipeObst{K}Persist", m(pr))


def r2fmt(v):
    """R^2 with two decimals and a typographic minus; values that round to zero print as 0.00 (never -0.00)."""
    v = round(float(v), 2)
    return f"{0.0 if v == 0 else v:.2f}".replace("-", "$-$")


READER_FAMS = (("Qwen3-VL-2B", "vlm"), ("Gemma 4 E2B", "gemma"), ("DINOv2-base", "dino"),
               ("DINOv2-base, frozen", "dinofz"), ("DINOv2-base, all weights", "dinoft"),
               ("DINOv2-base, random init", "dinorand"),
               ("DINOv2-base, random init, tuned lr", "dinort"), ("CNN~\\citep{ha2018worldmodels}", "cnn"))
APPENDIX_ONLY = ("dinofz", "dinoft", "dinort")     # DINOv2 controls shown per variable only (Tables readers_full*), not in readers.tex
VEL = {"obst": ["fwd_speed", "yaw_rate"], "lunar": ["vx", "vy", "angvel"], "reacher": ["dq1", "dq2"],
       "bic": ["cup_vx", "cup_vz", "dvx", "dvz"]}


def reader_dir(g, fam, s):
    """result directory of the reader of family fam, task g, training seed s."""
    if g == "obst":
        base = {"vlm": "qwen2b_obst_nz", "gemma": "gemma4_obst_nz", "dino": "dino_obst_nz", "cnn": "cnn_obst_nz",
                "dinorand": f"{DR}_obst_nz", "dinort": f"{DRT['obst']}_obst_nz", "dinoft": "dinoft_obst_nz",
                "dinofz": "dinofz_obst_nz"}[fam]
        return f"results/vlmft/{base}{'' if s == 0 else f'_seed{s}'}"
    name = DR if fam == "dinorand" else DRT[g] if fam == "dinort" else (
        {"vlm": "vlm2", "cnn": "cnn2"}.get(fam, fam) if (g == "lunar" and s == 0) else fam)
    suf = "_seed0" if (fam == "gemma" and s == 0) else ("" if s == 0 else f"_seed{s}")
    return f"results/{g}/readers/{name}{suf}"


def reader_r2(g, fam, s, mode):
    """{variable: R^2} of one reader on held-out episodes; mode 'val' (training colours) or 'rc' (unseen colours);
    CarRacing: frames on the road (on_grass is constant there and left out)."""
    p = os.path.join(reader_dir(g, fam, s), "metrics.json")
    if not os.path.exists(p):
        return {}
    m = json.load(open(p))
    key = {"obst": {"val": "val_onroad_r2", "rc": "dr_onroad_r2"}}.get(g, {"val": "val_r2", "rc": "rc_r2"})[mode]
    return {k: v for k, v in m.get(key, {}).items() if k != "on_grass" and v == v}


def table_readers():
    """reader accuracy: R^2 on held-out episodes (CarRacing: frames on the road), mean over the state variables and over
    the three training seeds; training colours / unseen colours. Velocity-like variables separately."""
    G = {"obst": "Obst", "lunar": "Lunar", "reacher": "Reacher", "bic": "Bic"}
    L = ["\\begin{tabular}{l" + "cc" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{GNAME[g]}}}" for g in GAMES) + " \\\\",
         " & " + " & ".join(["all", "velocities"] * 4) + " \\\\", "\\midrule"]
    for lab, fam in READER_FAMS:
        lab += " (Ours)" if fam in ("vlm", "gemma", "dino") else " (control)"
        for mode, ML in (("val", "train"), ("rc", "unseen")):
            cells = []
            for g in GAMES:
                a_all, a_vel = [], []
                for s in range(3):
                    r2 = reader_r2(g, fam, s, mode)
                    if not r2:
                        continue
                    a_all.append(np.mean(list(r2.values()))); a_vel.append(np.mean([r2[k] for k in VEL[g] if k in r2]))
                ALL[f"readers/{g}/{fam}/{mode}"] = (a_all, a_vel)
                for v in (a_all, a_vel):
                    cells.append("--" if not v else r2fmt(np.mean(v)) + ("" if len(v) == 3 else f"$^{{{len(v)}}}$"))
                M = "" if mode == "val" else "Rc"
                macro(f"Rtwo{G[g]}{fam.capitalize()}{M}", "--" if not a_all else r2fmt(np.mean(a_all)))
            if fam not in APPENDIX_ONLY:
                L.append(f"{lab}, {ML} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/readers.tex", "w", newline="\n").write("\n".join(L) + "\n")
    table_readers_full()


def table_readers_full():
    """appendix: R^2 of every state variable, mean +- sd over the three training seeds, per reader; one table for the
    training colours and one for the unseen colours (held-out episodes; CarRacing: frames on the road)."""
    fmt = r2fmt
    for mode, fn in (("val", "readers_full"), ("rc", "readers_full_rc")):
        L = ["\\begin{tabular}{l" + "r" * len(READER_FAMS) + "}", "\\toprule",
             "variable & " + " & ".join("\\shortstack{" + lab.replace(", ", "\\\\")
                                                + ("\\\\(Ours)" if fam in ("vlm", "gemma", "dino") else "\\\\(control)")
                                                + "}" for lab, fam in READER_FAMS) + " \\\\", "\\midrule"]
        for gi, g in enumerate(GAMES):
            per = {fam: [reader_r2(g, fam, s, mode) for s in range(3)] for _, fam in READER_FAMS}
            names = [k for k in max((d for v in per.values() for d in v), key=len, default={})]
            if gi:
                L.append("\\midrule")
            L.append("\\multicolumn{" + str(1 + len(READER_FAMS)) + "}{l}{\\emph{" + GNAME[g] + "}} \\\\")
            for n_, var in enumerate(names):
                cells = []
                for _, fam in READER_FAMS:
                    v = [d[var] for d in per[fam] if var in d]
                    ALL[f"readers_full/{g}/{fam}/{mode}/{var}"] = v
                    cells.append("--" if not v else fmt(np.mean(v)) + f"$\\pm${np.std(v):.2f}"
                                 + ("" if len(v) == 3 else f"$^{{{len(v)}}}$"))
                L.append(f"\\texttt{{{var.replace('_', chr(92) + '_')}}} & " + " & ".join(cells) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(f"{TAB}/{fn}.tex", "w", newline="\n").write("\n".join(L) + "\n")


def table_sweep():
    """appendix: learning-rate sweep of the random-init DINOv2, training seed 0: validation R^2 (training-colour held-out
    episodes, mean over the state variables; CarRacing: frames on the road) per learning rate; the chosen one in bold."""
    def r2(d, g):
        p = os.path.join(d, "metrics.json")
        if not os.path.exists(p):
            return None
        m = json.load(open(p))
        v = [x for n, x in m.get("val_onroad_r2" if g == "obst" else "val_r2", {}).items() if n != "on_grass" and x == x]
        return float(np.mean(v)) if v else None
    def where(g, tag):                    # seed-0 reader: the sweep's (tag "1e4" ...) or the first schedule's (None)
        n = DR if tag is None else f"dinorand_lr{tag}"
        return f"results/vlmft/{n}_obst_nz" if g == "obst" else f"results/{g}/readers/{n}"
    def lab(lr):
        m_, e = lr.split("e-")
        return "$" + ("" if m_ == "1" else m_ + "\\cdot") + "10^{-" + e + "}$"
    rows = [("$2\\cdot10^{-4}$, first schedule", None)] + [(lab(lr) + ", clip, $3\\times$ epochs", lr.replace("-", ""))
                                                         for lr in SWEEP]
    L = ["\\begin{tabular}{l" + "c" * len(GAMES) + "}", "\\toprule",
         "learning rate & " + " & ".join(GNAME[g] for g in GAMES) + " \\\\", "\\midrule"]
    vals = {(g, t): r2(where(g, t), g) for g in GAMES for _, t in rows}
    for g in GAMES:
        sw = {t: vals[(g, t)] for _, t in rows if t is not None and vals[(g, t)] is not None}
        best = max(sw, key=sw.get) if sw else None
        if best is not None and f"dinorand_lr{best}" != DRT[g]:
            print(f"WARNING sweep {g}: best validation R^2 at {best}, but DRT uses {DRT[g]}")
        ALL[f"sweep/{g}"] = {str(t): vals[(g, t)] for _, t in rows}
    for name, t in rows:
        cells = []
        for g in GAMES:
            v = vals[(g, t)]
            c = "--" if v is None else r2fmt(v)
            cells.append(f"\\textbf{{{c}}}" if t is not None and f"dinorand_lr{t}" == DRT[g] else c)
        L.append(name + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/sweep.tex", "w", newline="\n").write("\n".join(L) + "\n")


def table_controls():
    """Supplementary controls of 15-17 December (protocols in docs/): controller choice on validation resets, explicit
    state vs. pre-head visual features as the DAgger student's input, matched ResNet-18 scratch vs. ImageNet readers,
    linear probes of the frozen DreamerV3 latent, and a fresh replay of the seed-0 LunarLander planner. Inputs: the
    summaries written by code/summarize_revision.py and code/summarize_controls.py (every seed checked there), and the
    LunarLander replay's per-episode files."""
    R = "results/revision20261215"
    pm = lambda m, sd, dec=0: f"{m:.{dec}f}".replace("-", "$-$") + f"$\\pm${sd:.{dec}f}"  # noqa: E731
    one = lambda v: f"{v:.0f}".replace("-", "$-$")  # noqa: E731
    sel = j(f"{R}/controller_selection.json")
    bot = j(f"{R}/bottleneck_summary.json")
    rn = j("results/resnet18_controls/summary.json")
    dp = j("results/dreamer_latent_probes/summary.json")
    if None in (sel, bot, rn, dp):
        print("WARNING supplementary controls: a summary is missing; tables not written"); return
    assert sel["test_results_used"] is False
    # (1) controller chosen on 12 validation resets (standard colours), mean validation return over three seeds
    L = ["\\begin{tabular}{lrrlrr}", "\\toprule",
         " & \\multicolumn{2}{c}{validation return} & & \\multicolumn{2}{c}{test, chosen controller} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}", "task & planner & student & chosen & train & unseen \\\\", "\\midrule"]
    for g in GAMES:
        c = sel["tasks"][g]["candidates"]; ch = sel["tasks"][g]["selected"]
        dec = 1 if g == "reacher" else 0
        cells = [pm(c[a]["mean"], c[a]["population_sd"], dec) for a in ("planner_vlm", "student_vlm")]
        cells = [f"\\textbf{{{x}}}" if a == ch else x for x, a in zip(cells, ("planner_vlm", "student_vlm"))]
        L.append(f"{GNAME[g]} & " + " & ".join(cells) + f" & {ch.split('_')[0]} & {cell(g, ch)} & {cell(g, ch, '_rc')} \\\\")
        macro(f"Sel{g.capitalize()}", ch.split("_")[0]); ALL[f"controls/selection/{g}"] = sel["tasks"][g]
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{TAB}/controls_selection.tex", "w", newline="\n").write("\n".join(L) + "\n")
    # (2) explicit read state vs. pre-head visual features as the DAgger student's input, same frozen DINOv2 reader
    assert bot["state_supervised_shared_encoder"] and bot["encoder_frozen_during_dagger"]
    head = ["return", "landed (\\%)", "on target (\\%)", "return"]
    L = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{GNAME[g]}}}" for g in GAMES) + " \\\\",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in head) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
         "student input & " + " & ".join(["train", "unseen"] * 4) + " \\\\", "\\midrule"]
    for arm, lab in (("state", "read state $(s_t, s_{t-1})$"), ("visual", "pre-head visual features")):
        cells = []
        for g in GAMES:
            for mode in ("standard", "unseen"):
                x = bot["tasks"][g][arm][mode]
                key = "success" if METRIC[g] == "landed" else "return"
                m, sd = x[f"{key}_mean"], x[f"{key}_population_sd"]
                cells.append(pm(m, sd))
                macro(f"Bn{g.capitalize()}{arm.capitalize()}{'Rc' if mode == 'unseen' else ''}", one(m))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    ALL["controls/bottleneck"] = bot
    open(f"{TAB}/controls_bottleneck.tex", "w", newline="\n").write("\n".join(L) + "\n")
    # (3) matched ResNet-18 readers, scratch vs. ImageNet initialisation, planner with the first settings
    lr = lambda v: {1e-4: "$10^{-4}$", 3e-4: "$3\\cdot10^{-4}$", 1e-3: "$10^{-3}$"}[round(v, 6)]  # noqa: E731
    L = ["\\begin{tabular}{l" + "rr" * 4 + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{GNAME[g]}}}" for g in GAMES) + " \\\\",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in head) + " \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
         "ResNet-18 & " + " & ".join(["train", "unseen"] * 4) + " \\\\", "\\midrule"]
    def rn_r2(g, init, s):                            # mean R^2 over the state variables, as reader_r2 (training colours)
        d = rn["rows"][f"{g}/{init}"]["selection"]["chosen"]["reader"] if s == 0 else \
            f"results/resnet18_controls/{g}/{init}/seed{s}/reader"
        m = j(f"{d}/metrics.json")
        r2 = {k: v for k, v in m["val_onroad_r2" if g == "obst" else "val_r2"].items() if k != "on_grass" and v == v}
        return float(np.mean(list(r2.values())))
    rnr2 = {(g, i): [rn_r2(g, i, s) for s in range(3)] for g in GAMES for i in ("scratch", "imagenet")}
    gem = {g: ALL[f"readers/{g}/gemma/val"][0] for g in GAMES}
    for g in ("lunar", "reacher", "bic"):             # text: Gemma 4 reads these more accurately in every seed
        assert min(gem[g]) > max(rnr2[(g, "imagenet")]) and min(gem[g]) > max(rnr2[(g, "scratch")]), g
    assert np.mean(rnr2[("obst", "imagenet")]) > np.mean(gem["obst"])   # text: the ResNet reads CarRacing better
    for g in GAMES:
        for i in ("scratch", "imagenet"):
            macro(f"RnRtwo{g.capitalize()}{i.capitalize()}", r2fmt(np.mean(rnr2[(g, i)])))
    ALL["controls/resnet18_r2"] = {f"{g}/{i}": v for (g, i), v in rnr2.items()}
    for init, lab in (("scratch", "from scratch"), ("imagenet", "ImageNet init")):
        cells, lrs = [], []
        for g in GAMES:
            row = rn["rows"][f"{g}/{init}"]
            assert row["selection"]["test_results_used"] is False
            lrs.append(lr(row["selection"]["chosen"]["lr"]))
            for mode in ("std", "rc"):
                x = row["scores"][mode]["success_percent" if METRIC[g] == "landed" else "return"]
                assert x["n_defined"] == 3
                cells.append(pm(x["mean"], x["population_sd"]))
                macro(f"Rn{g.capitalize()}{init.capitalize()}{'Rc' if mode == 'rc' else ''}", one(x["mean"]))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
        L.append("\\quad reader $R^2$ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{r2fmt(np.mean(rnr2[(g, init)]))}}}"
                                                    for g in GAMES) + " \\\\")
        L.append("\\quad chosen lr & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{v}}}" for v in lrs) + " \\\\")
    L.append("\\midrule")                          # reference: Gemma 4 E2B (LoRA) with the same planner settings
    cells = ["\\multicolumn{2}{c}{--}"]
    for g in ("lunar", "reacher", "bic"):
        for mode in ("", "_rc"):
            x = stat(g, "planner0_gemma", mode)
            cells.append(pm(x[0], x[1]) if x else "--")
    L.append("Gemma 4 E2B (Ours) & " + " & ".join(cells) + " \\\\")
    ratio = stat("lunar", "planner0_gemma")[0] / rn["rows"]["lunar/imagenet"]["scores"]["std"]["success_percent"]["mean"]
    assert 3.5 <= ratio < 4.5, ratio                  # text: Gemma lands "four times as often" as the ImageNet ResNet-18
    L.append("\\quad reader $R^2$ & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{r2fmt(np.mean(gem[g]))}}}" for g in GAMES) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    ALL["controls/resnet18"] = rn["rows"]
    open(f"{TAB}/controls_resnet.tex", "w", newline="\n").write("\n".join(L) + "\n")
    # (4) linear probes of the frozen DreamerV3 latent: mean R^2 over the state variables; the main reader for reference
    L = ["\\begin{tabular}{l" + "rr" * 3 + "}", "\\toprule",
         " & \\multicolumn{2}{c}{DreamerV3} & \\multicolumn{2}{c}{DreamerV3 + recolouring} & "
         "\\multicolumn{2}{c}{Qwen3-VL reader} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "task & train & unseen & train & unseen & train & unseen \\\\", "\\midrule"]
    for g in GAMES:
        cells = []
        for aug in (0, 1):
            m = dp["rows"][f"{g}/aug{aug}"]["mean_state_r2"]
            for mode in ("std", "rc"):
                assert m[mode]["n_defined"] == 3
                cells.append(r2fmt(m[mode]["mean"]) + "$\\pm$" + f"{m[mode]['population_sd']:.2f}")
                macro(f"Dp{g.capitalize()}{'Aug' if aug else ''}{'Rc' if mode == 'rc' else ''}", r2fmt(m[mode]["mean"]))
        for mode in ("val", "rc"):
            per = [reader_r2(g, "vlm", s, mode) for s in range(3)]
            v = [np.mean(list(d.values())) for d in per if d]
            cells.append((r2fmt(np.mean(v)) + "$\\pm$" + f"{np.std(v):.2f}") if len(v) == 3 else "--")
        L.append(f"{GNAME[g]} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    ALL["controls/dreamer_probes"] = {k: v["mean_state_r2"] for k, v in dp["rows"].items()}
    open(f"{TAB}/controls_probes.tex", "w", newline="\n").write("\n".join(L) + "\n")
    # (5) fresh replay of the seed-0 LunarLander Qwen3-VL planner (canonical evaluation: results/lunar/fix/main)
    for mode, M in (("", ""), ("_rc", "Rc")):
        fresh = [json.load(open(f"{R}/lunar_replay/planner_vlm{mode}_s{k}.json"))["episodes"][0] for k in range(30)]
        old = [json.load(open(f"results/lunar/fix/main/planner_vlm2{mode}_s{k}.json"))["episodes"][0] for k in range(30)]
        assert [e["seed"] for e in fresh] == [e["seed"] for e in old] == [1000000 + k for k in range(30)]
        lf, lo = 100 * np.mean([bool(e["landed"]) for e in fresh]), 100 * np.mean([bool(e["landed"]) for e in old])
        macro(f"ReplayLunar{M}", one(lf)); macro(f"ReportedLunarZero{M}", one(lo))
        macro(f"ReplayLunarDisagree{M}", str(sum(bool(a["landed"]) != bool(b["landed"]) for a, b in zip(fresh, old))))
        leg = [json.load(open(f"results/lunar/main/planner_vlm2{mode}_s{k}.json"))["episodes"][0] for k in range(30)]
        assert [e["seed"] for e in leg] == [e["seed"] for e in fresh]
        macro(f"ReplayLunarLegacyMatch{M}", str(sum(abs(a["ret"] - c["ret"]) <= 1e-6 for a, c in zip(fresh, leg))))
        r = stat("lunar", "planner_vlm", mode)
        if r is not None and len(r[2]) == 3:
            macro(f"ReplayLunarMean{M}", one(np.mean([lf] + list(r[2][1:]))))
        ALL[f"controls/lunar_replay{mode}"] = dict(fresh_landed=lf, reported_landed=lo)


def numbers_data():
    """our data size (simulator steps) and DreamerV3's training score at that point of its training (mean of the 3 seeds,
    running mean over 20 training episodes), and the steps DreamerV3 took to pass our VLM agent's test score."""
    G = {"obst": "Obst", "lunar": "Lunar", "reacher": "Reacher", "bic": "Bic"}
    for g in GAMES:
        P = scale_points(g)
        full = P["vlm"][-1][0] if P["vlm"] else None
        macro(f"Steps{G[g]}", "--" if full is None else f"{full / 1000:.0f}k")
        for aug, A in ((False, ""), (True, "Aug")):
            cv = dreamer_curve(g, aug)
            if not cv or full is None:
                macro(f"DreamAt{A}{G[g]}", "--"); macro(f"DreamTotal{A}{G[g]}", "--"); continue
            at, tot = [], []
            for st, sc in cv:
                k = 20; sm = np.convolve(sc, np.ones(k) / k, mode="valid"); stm = st[k - 1:]
                at.append(np.interp(full, stm, sm)); tot.append(st.max())
            macro(f"DreamAt{A}{G[g]}", f"{np.mean(at):.0f}".replace("-", "$-$")); macro(f"DreamTotal{A}{G[g]}", f"{np.mean(tot) / 1000:.0f}k")


def numbers_cfaug():
    """seed-0 comparison of the planner (first settings) on the reader trained with moved scenes vs. the usual reader of
    the same training seed: Cf<Game><Vlm|Cnn>[Rc] and Cf<Game><Vlm|Cnn>[Rc]Base (seed 0 of planner0)."""
    G = {"lunar": ("Lunar", "landed"), "reacher": ("Reacher", "landed"), "bic": ("Bic", "ret"), "obst": ("Obst", "ret")}
    for g, (n, m) in G.items():
        for r, R in (("vlm", "Vlm"), ("cnn", "Cnn")):
            for rc, RC in (("", ""), ("_rc", "Rc")):
                base = "planner" if g == "obst" else "planner0"
                a, b = ALL.get(f"{g}/cfaug_{r}{rc}/{m}"), ALL.get(f"{g}/{base}_{r}{rc}/{m}")
                # per-seed means list only the complete seeds; a[3] / b[3] hold the episode count of each seed 0-2
                ok = lambda x: [s_ for s_ in range(3) if x[3][s_] >= N_EP[g]] if x else []  # noqa: E731
                sa, sb = ok(a), ok(b)
                both = [s_ for s_ in sa if s_ in sb]
                va = [a[2][sa.index(s_)] for s_ in both]; vb = [b[2][sb.index(s_)] for s_ in both]
                macro(f"Cf{n}{R}{RC}", f"{np.mean(va):.0f}" if both else "--")
                macro(f"Cf{n}{R}{RC}Base", f"{np.mean(vb):.0f}" if both else "--")
                macro(f"Cf{n}{R}{RC}N", str(len(both)))


def numbers_value():
    """planner + terminal value (games_value / obst_value): seed-0 tuning returns for w = 0 (the planner as it is) and the
    best w > 0, from choice_w.txt (first field: the chosen w)."""
    G = {"obst": ("Obst", "results/value_obst/choice_w.txt"), "lunar": ("Lunar", "results/lunar/value/choice_w.txt"),
         "reacher": ("Reacher", "results/reacher/value/choice_w.txt"), "bic": ("Bic", "results/bic/value/choice_w.txt")}
    for g, (n, f) in G.items():
        if not os.path.exists(f):
            for k in ("ValChosen", "ValBase", "ValBest", "ValBestW"):
                macro(f"{k}{n}", "--")
            continue
        w, js = open(f).read().split(" ", 1)
        d = {k: v[0] for k, v in json.loads(js).items()}
        bw = max((k for k in d if k != "0"), key=lambda k: d[k])
        fmt = (lambda v: f"{v:.2f}") if g == "reacher" else (lambda v: f"{v:.0f}")
        macro(f"ValChosen{n}", w); macro(f"ValBase{n}", fmt(d["0"]).replace("-", "$-$"))
        macro(f"ValBest{n}", fmt(d[bw]).replace("-", "$-$")); macro(f"ValBestW{n}", bw)
        ALL[f"value/{g}"] = d


if __name__ == "__main__":
    table_main(); table_backbone(); numbers_data(); table_readers(); table_sweep(); table_controls()
    W = whatif(); table_whatif(W); numbers_whatif(W)
    for g in GAMES:
        table_full(g)
    table_perturb(); numbers(); numbers_cfaug(); numbers_value()
    figures(W)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paper_assets import build as build_assets
    NUM.update(build_assets(OUT))
    with open(f"{OUT}/numbers.tex", "w", newline="\n") as fh:
        fh.write("% generated by code/paper_v4.py from the result files - do not edit\n")
        for k, v in sorted(NUM.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    json.dump(ALL, open(f"{OUT}/all.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("written", OUT)
    if BAD:
        print(f"{len(BAD)} unreadable result files (left out):")
        for f in sorted(BAD):
            print("  ", f)
