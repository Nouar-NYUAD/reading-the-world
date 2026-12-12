"""Tables of the world-model paper (paper/tables/wm_*.tex) from the per-seed result files on the cluster.
python code/paper_wm_tables.py   (run in /scratch/$USER/carracing)"""
import collections
import glob
import json
import os
import re

import numpy as np

OUT = "paper/tables"


def load(d):
    g = collections.defaultdict(dict)
    for f in glob.glob(f"{d}/*.json"):
        m = re.search(r"^(.*)_s(\d+)\.json$", os.path.basename(f))
        if not m:
            continue
        for e in json.load(open(f))["episodes"]:
            g[m.group(1)][int(m.group(2))] = e
    return g


def cell(G, k, field="ret", fmt="{:.0f}", ci=True, n_expect=30, extra=None):
    if k not in G or not G[k]:
        return "--"
    v = np.array([e[field] for e in G[k].values()], float)
    s = fmt.format(v.mean())
    if ci and len(v) > 1:
        s += r"\,$\pm$\," + fmt.format(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
    if len(v) != n_expect:
        s += f"$^{{n={len(v)}}}$"
    if extra:
        s += extra(G[k])
    return s


def landed(G, k):
    if k not in G or not G[k]:
        return "--"
    return f"{100 * np.mean([e['landed'] for e in G[k].values()]):.0f}\\%"


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")
    print(f"--- {name}"); print("\n".join(lines))


def carracing():
    G = load("results/main_vlm")
    rows = [
        (r"\multicolumn{3}{l}{\emph{Pixel-latent world models (World Models VAE~\citep{ha2018worldmodels}, same MLP dynamics and planner)}}", None, None),
        ("VAE", "vae_mlp_p200", "vae_mlp_p200_rc"),
        ("VAE trained with recolouring~\\citep{tobin2017domain}", "vaedr_mlp_p200", "vaedr_mlp_p200_rc"),
        (r"\multicolumn{3}{l}{\emph{Policy learned in imagination (Dreamer-style~\citep{hafner2020dreamer}), same world model}}", None, None),
        ("on simulator state (reference)", "true_dream", None),
        ("on CNN-read state", "cnn5_dream", "cnn5_dream_rc"),
        ("on VLM-read state", "vlm5_dream", "vlm5_dream_rc"),
        (r"\multicolumn{3}{l}{\emph{Ours: world model on the interpretable state, planner (CEM~\citep{rubinstein1999cem})}}", None, None),
        ("on CNN-read state", "cnn5_wmtrue_mlp", "cnn5_wmtrue_mlp_rc"),
        ("on VLM-read state", "vlm5_wmtrue_mlp", "vlm5_wmtrue_mlp_rc"),
        (r"\multicolumn{3}{l}{\emph{Ours: fast policy taught by the world-model planner (DAgger~\citep{ross2011dagger})}}", None, None),
        ("CNN reader", "cnn5_wmpriv_student", "cnn5_wmpriv_student_rc"),
        ("VLM reader", "vlm5_wmpriv_student", "vlm5_wmpriv_student_rc"),
    ]
    L = [r"\begin{tabular}{lcc}", r"\toprule", r"& standard colours & unseen colours \\", r"\midrule"]
    for lab, a, b in rows:
        if a is None:
            L.append(lab + r" \\"); continue
        L.append(f"\\quad {lab} & {cell(G, a)} & {cell(G, b) if b else '--'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("wm_carracing.tex", L)


def obstacles():
    G = load("results/main_obst")
    hits = lambda d: f" ({np.mean([e['hits'] for e in d.values()]):.1f})"
    rows = [
        (r"\multicolumn{6}{l}{\emph{Pixel-latent world models (World Models VAE~\citep{ha2018worldmodels}, same MLP dynamics and planner)}}", None),
        ("VAE", "ob_vae_wm"),
        ("VAE trained with recolouring~\\citep{tobin2017domain}", "ob_vaedr_wm"),
        (r"\multicolumn{6}{l}{\emph{Policy learned in imagination (Dreamer-style~\citep{hafner2020dreamer}), same world model}}", None),
        ("on CNN-read state", "ob_cnn_dream"),
        ("on VLM-read state", "ob_vlm_dream"),
        (r"\multicolumn{6}{l}{\emph{Ours: world model on the interpretable state, planner (CEM~\citep{rubinstein1999cem})}}", None),
        ("on simulator state (reference)", "ob_true_wm"),
        ("on CNN-read state", "ob_cnn_wm"),
        ("on VLM-read state", "ob_vlm_wm"),
        (r"\multicolumn{6}{l}{\emph{Ours: fast policy taught by the world-model planner (DAgger~\citep{ross2011dagger})}}", None),
        ("CNN reader", "ob_cnn_wmpriv_student"),
        ("VLM reader", "ob_vlm_wmpriv_student"),
        ("CNN reader, trained with pixel noise", "ob_cnnnz_wmpriv_student"),
        ("VLM reader, trained with pixel noise", "ob_vlmnz_wmpriv_student"),
    ]
    L = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"& standard & unseen colours & pixel noise & blur & triangular blocks \\", r"\midrule"]
    for lab, k in rows:
        if k is None:
            L.append(lab + r" \\"); continue
        cs = [cell(G, k, extra=hits), cell(G, k + "_rc", extra=hits)] + [cell(G, f"{k}_{p}", ci=False) for p in ("noise", "blur", "shape")]
        L.append(f"\\quad {lab} & " + " & ".join(cs) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("wm_obstacles.tex", L)


def lunar():
    G = load("results/lunar/main")
    rows = [
        (r"\multicolumn{5}{l}{\emph{Pixel-latent world models (World Models VAE~\citep{ha2018worldmodels}, learned reward, same planner)}}", None),
        ("VAE", "vae_wm"), ("VAE trained with recolouring~\\citep{tobin2017domain}", "vaedr_wm"),
        (r"\multicolumn{5}{l}{\emph{Ours: world model on the interpretable state, planner (CEM~\citep{rubinstein1999cem})}}", None),
        ("on simulator state (reference)", "planner_true"),
        ("on CNN-read state", "planner_cnn2"), ("on VLM-read state", "planner_vlm2"),
        (r"\multicolumn{5}{l}{\emph{Ours: fast policy taught by the world-model planner (DAgger~\citep{ross2011dagger})}}", None),
        ("CNN reader", "cnn2_wmpriv_student"), ("VLM reader", "vlm2_wmpriv_student"),
    ]
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"& \multicolumn{2}{c}{standard colours} & \multicolumn{2}{c}{unseen colours} \\",
         r"& return & landed & return & landed \\", r"\midrule"]
    for lab, k in rows:
        if k is None:
            L.append(lab + r" \\"); continue
        L.append(f"\\quad {lab} & {cell(G, k)} & {landed(G, k)} & {cell(G, k + '_rc')} & {landed(G, k + '_rc')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("wm_lunar.tex", L)


def reacher():
    G = load("results/reacher/main")
    rows = [
        (r"\multicolumn{5}{l}{\emph{Pixel-latent world models (World Models VAE~\citep{ha2018worldmodels}, learned reward, same planner)}}", None),
        ("VAE", "vae_wm"), ("VAE trained with recolouring~\\citep{tobin2017domain}", "vaedr_wm"),
        (r"\multicolumn{5}{l}{\emph{Ours: world model on the interpretable state, planner (CEM~\citep{rubinstein1999cem})}}", None),
        ("on simulator state (reference)", "planner_true"),
        ("on CNN-read state", "planner_cnn"), ("on VLM-read state", "planner_vlm"),
        (r"\multicolumn{5}{l}{\emph{Ours: fast policy taught by the world-model planner (DAgger~\citep{ross2011dagger})}}", None),
        ("CNN reader", "cnn_wmpriv_student"), ("VLM reader", "vlm_wmpriv_student"),
    ]
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"& \multicolumn{2}{c}{standard colours} & \multicolumn{2}{c}{unseen colours} \\",
         r"& return & on target & return & on target \\", r"\midrule"]
    for lab, k in rows:
        if k is None:
            L.append(lab + r" \\"); continue
        L.append(f"\\quad {lab} & {cell(G, k, fmt='{:.1f}')} & {landed(G, k)} & {cell(G, k + '_rc', fmt='{:.1f}')} & "
                 f"{landed(G, k + '_rc')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("wm_reacher.tex", L)


def readers():
    """reader R2 (on-road frames for CarRacing), standard / unseen colours."""
    def m(d):
        p = os.path.join(d, "metrics.json")
        return json.load(open(p)) if os.path.exists(p) else None
    L = [r"\begin{tabular}{llcccccc}", r"\toprule"]
    L += [r"& & \multicolumn{6}{c}{$R^2$, standard / unseen colours} \\",
          r"\multicolumn{2}{l}{CarRacing with obstacles} & offset & heading & road ahead (12) & speed & block ahead & block side \\",
          r"\midrule"]
    for lab, d in (("CNN", "cnn_obst"), ("VLM", "qwen2b_obst"), ("CNN, 25\\% labels", "cnn_obst_f0.25"),
                   ("VLM, 25\\% labels", "qwen2b_obst_f0.25"), ("CNN, 50\\% labels", "cnn_obst_f0.5"),
                   ("VLM, 50\\% labels", "qwen2b_obst_f0.5")):
        z = m(f"results/vlmft/{d}")
        if z is None:
            L.append(f"& {lab} & " + " & ".join(["--"] * 6) + r" \\"); continue
        a, b = z["val_onroad_r2"], z["dr_onroad_r2"]
        L.append(f"& {lab} & " + " & ".join(f"{a[n]:.2f} / {b[n]:.2f}" for n in
                                           ("offset", "heading", "ang12", "fwd_speed", "obs_fwd", "obs_lat")) + r" \\")
    L += [r"\midrule", r"\multicolumn{2}{l}{LunarLander} & $x$ & $y$ & $v_x$ & $v_y$ & angle & angular vel. \\", r"\midrule"]
    for lab, d in (("CNN (2 frames)", "cnn"), ("VLM (2 frames)", "vlm"), ("CNN (3 frames)", "cnn2"), ("VLM (3 frames)", "vlm2")):
        z = m(f"results/lunar/readers/{d}")
        if z is None:
            continue
        a, b = z["val_r2"], z["rc_r2"]
        L.append(f"& {lab} & " + " & ".join(f"{a[n]:.2f} / {b[n]:.2f}" for n in ("x", "y", "vx", "vy", "angle", "angvel")) + r" \\")
    L += [r"\midrule",
          r"\multicolumn{2}{l}{Reacher} & target $x$ & target $y$ & tip$-$target $x$ & tip$-$target $y$ & joint 1 vel. & joint 2 vel. \\",
          r"\midrule"]
    for lab, d in (("CNN (3 frames)", "cnn"), ("VLM (3 frames)", "vlm")):
        z = m(f"results/reacher/readers/{d}")
        if z is None:
            continue
        a, b = z["val_r2"], z["rc_r2"]
        L.append(f"& {lab} & " + " & ".join(f"{a[n]:.2f} / {b[n]:.2f}" for n in ("tx", "ty", "dx", "dy", "dq1", "dq2")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("wm_readers.tex", L)


if __name__ == "__main__":
    carracing(); obstacles(); lunar(); reacher(); readers()
