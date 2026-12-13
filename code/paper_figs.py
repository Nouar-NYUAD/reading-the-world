"""Figures of the world-model paper (paper/figures/*.pdf) and the compact summary table (paper/tables/wm_summary.tex)
from the per-seed result files and the stored frames on the cluster.
python code/paper_figs.py   (run in /scratch/$USER/carracing)"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_wm_tables import load

FIG = "paper/figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
                     "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42})
INK, MUTED, GRID = "#222222", "#666666", "#e4e4e4"
# colour = family of method (identity is also carried by the tick labels)
C_VAE, C_VAEDR, C_DREAM, C_CNN, C_VLM = "#a3a3a3", "#5f5f5f", "#eda100", "#eb6834", "#2a78d6"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", name)


# ----------------------------------------------------------------------------------------------- 1. environments
def pick_obstacle_frame(z):
    """a frame with the car on the road and a block 4-12 m ahead (from the stored rich state)."""
    R = z["rich"]
    ok = np.where((R[:, 9] > 4) & (R[:, 9] < 12) & (R[:, 8] < 0.5) & (np.abs(R[:, 0]) < 0.6))[0]
    ok = ok[ok > 20]
    return int(ok[len(ok) // 2]) if len(ok) else len(R) // 2


def pick_road_frame(z):
    S = z["states"]
    return min(len(S) - 1, 80)


def frame_of(d, ep, how, big="frames96"):
    if how == "obst":                                  # first episode from ep on with a block ahead on the road
        for e in range(ep, ep + 30):
            z = np.load(os.path.join(d, f"ep_{e:04d}.npz"))
            R = z["rich"]
            ok = np.where((R[:, 9] > 4) & (R[:, 9] < 12) & (R[:, 8] < 0.5) & (np.abs(R[:, 0]) < 0.6))[0]
            if (ok > 20).any():
                break
    z = np.load(os.path.join(d, f"ep_{ep:04d}.npz")) if how != "obst" else z
    F = z[big] if big in z else z["frames"]
    if how == "obst":
        return F[pick_obstacle_frame(z)]
    if how == "road":
        return F[pick_road_frame(z)]
    if how == "lunar":
        return F[int(0.45 * len(F))]
    if how == "reacher":
        return F[4]
    raise ValueError(how)


def fig_envs():
    tasks = [("CarRacing", "data/rollouts_v2", "data/rollouts_dr_eval", "road", (3, 3)),
             ("CarRacing with obstacles", "data/rollouts_obst", "data/rollouts_obst_dreval", "obst", (0, 2)),
             ("LunarLander", "data/lunar/train", "data/lunar/val_rc", "lunar", (0, 0)),
             ("Reacher (MuJoCo)", "data/reacher/train", "data/reacher/val_rc", "reacher", (0, 0))]
    states = ["offset, heading, road\nangle at 4 distances,\nspeed, yaw rate, grass (9)",
              "as left + nearest block:\ndistance ahead and\nlateral offset (11)",
              "position, velocity, angle,\nangular velocity, leg\ncontacts (8; 3 frames)",
              "joint angles, velocities,\ntarget, fingertip-to-\ntarget offset (10; 3 frames)"]
    fig = plt.figure(figsize=(6.9, 4.05))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.42], hspace=0.08, wspace=0.06)
    for j, (name, dstd, drc, how, (e1, e2)) in enumerate(tasks):
        for i, (d, ep, lab) in enumerate(((dstd, e1, "training colours"), (drc, e2, "unseen colours (test)"))):
            ax = fig.add_subplot(gs[i, j])
            img = frame_of(d, ep, how)
            ax.imshow(img, interpolation="nearest" if img.shape[0] <= 96 else "bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.5)
            ax.set_aspect("auto")
            if i == 0:
                ax.set_title(name, color=INK, fontweight="bold")
            if j == 0:
                ax.set_ylabel(lab, color=MUTED)
        ax = fig.add_subplot(gs[2, j]); ax.axis("off")
        ax.text(0.5, 0.95, states[j], ha="center", va="top", fontsize=6.3, color=MUTED, transform=ax.transAxes)
    save(fig, "envs")


def fig_pipeline():
    """Figure 1 (top): the agent at test time (frames only) and, dashed, what is used only in training (review: show the
    simulator labels and the privileged DAgger teacher). Drawn at the text width (5.5 in): font sizes are printed sizes."""
    fig, ax = plt.subplots(figsize=(5.5, 1.38))
    ax.set_xlim(-0.5, 100.5); ax.set_ylim(-0.3, 14.2); ax.axis("off")
    w, gap = 16.0, 5.0                                   # five boxes of equal width, equal gaps
    boxes = [("camera\nframes", "#f2f2f2"), ("pretrained reader\n+ LoRA (VLM\nor DINOv2)", "#dce9f8"),
             ("interpretable\nstate (offset,\nheading, ...)", "#dce9f8"),
             ("world model\n(MLP) +\nCEM planner", "#f2f2f2"), ("fast policy\n(DAgger\nstudent)", "#f2f2f2")]
    xs = [k * (w + gap) for k in range(len(boxes))]
    y0, h = 6.2, 6.0
    for x, (t, c) in zip(xs, boxes):
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=c, ec="#999999", lw=0.6))
        ax.text(x + w / 2, y0 + h / 2, t, ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.1)
    for k in range(len(boxes) - 1):
        ax.annotate("", (xs[k + 1] - 0.6, y0 + h / 2), (xs[k] + w + 0.6, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    ax.text(xs[3] + w + gap / 2, y0 + h + 1.1, "teaches", ha="center", va="center", fontsize=6.3, color=MUTED, style="italic")
    ax.text(xs[2] + w / 2, y0 + h + 1.1, "readable: set a variable, ask what if", ha="center", va="center", fontsize=6.3,
            color=MUTED, style="italic")
    ax.text(xs[0] + w / 2, y0 + h + 1.1, "test time: frames only", ha="center", va="center", fontsize=6.3, color=MUTED,
            style="italic")
    # training only (dashed): simulator labels -> reader and world model; planner on the simulator state -> student
    ax.add_patch(FancyBboxPatch((xs[1] - 1.0, 0.2), xs[4] + w - xs[1] + 2.0, 3.9, boxstyle="round,pad=0.2,rounding_size=1.0",
                                fc="white", ec="#aaaaaa", lw=0.6, ls=(0, (3, 2))))
    ax.text(xs[0] + w / 2, 2.15, "training only", ha="center", va="center", fontsize=6.5, color=MUTED, fontweight="bold")
    notes = [(1, "simulator state labels\nsupervise the reader"), (3, "learned on simulator\nstates of expert data"),
             (4, "teacher: planner on\nthe simulator state")]
    for b, t in notes:
        cx = xs[b] + w / 2
        ax.text(cx, 2.15, t, ha="center", va="center", fontsize=6, color=MUTED, linespacing=1.05)
        ax.annotate("", (cx, y0 - 0.5), (cx, 4.3), arrowprops=dict(arrowstyle="-|>", color="#aaaaaa", lw=0.6, ls=(0, (3, 2))))
    save(fig, "pipeline")


# ----------------------------------------------------------------------------------------------- 2. main results
METHODS = [("World Models VAE\n(Ha & Schmidhuber 2018)", C_VAE), ("VAE + recolouring\n(Tobin et al. 2017)", C_VAEDR),
           ("Dreamer-style, VLM\n(Hafner et al. 2020)", C_DREAM),
           ("ours planner\nCNN reader", C_CNN), ("ours planner\nVLM reader", C_VLM),
           ("ours student\nCNN reader", C_CNN), ("ours student\nVLM reader", C_VLM)]
TASKS = {
    "CarRacing": ("results/main_vlm", "ret",
                  ["vae_mlp_p200", "vaedr_mlp_p200", "vlm5_dream", "cnn5_wmtrue_mlp", "vlm5_wmtrue_mlp",
                   "cnn5_wmpriv_student", "vlm5_wmpriv_student"], None),
    "CarRacing with obstacles": ("results/main_obst", "ret",
                                 ["ob_vae_wm", "ob_vaedr_wm", "ob_vlm_dream", "ob_cnn_wm", "ob_vlm_wm",
                                  "ob_cnnnz_wmpriv_student", "ob_vlmnz_wmpriv_student"], "ob_true_wm"),
    "LunarLander": ("results/lunar/main", "landed",
                    ["vae_wm", "vaedr_wm", None, "planner_cnn2", "planner_vlm2", "cnn2_wmpriv_student",
                     "vlm2_wmpriv_student"], "planner_true"),
    "Reacher": ("results/reacher/main", "landed",
                ["vae_wm", "vaedr_wm", None, "planner_cnn", "planner_vlm", "cnn_wmpriv_student", "vlm_wmpriv_student"],
                "planner_true"),
}


def stat(G, k, field):
    """mean and 95% half-width (return: mean +- 1.96 standard errors; success: Wilson score interval as (lo, hi))."""
    if k is None or k not in G or not G[k]:
        return None
    v = np.array([float(e[field]) for e in G[k].values()])
    n = len(v)
    if field == "landed":
        p, zz = v.mean(), 1.96
        c = (p + zz * zz / (2 * n)) / (1 + zz * zz / n)
        h = zz * np.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n)) / (1 + zz * zz / n)
        return 100 * p, 100 * (p - (c - h)), 100 * ((c + h) - p), n
    h = 1.96 * v.std(ddof=1) / np.sqrt(n)
    return v.mean(), h, h, n


def bars(ax, vals, colours, ylim=None, floor=None):
    """vals[m] = (std stat, unseen stat); solid bar = training colours, hatched = unseen colours."""
    x = np.arange(len(vals)); w = 0.38
    for m, ((a, b), c) in enumerate(zip(vals, colours)):
        for off, s, solid in ((-w / 2 - 0.01, a, True), (w / 2 + 0.01, b, False)):
            if s is None:
                ax.text(m + off, 0, "n/a", ha="center", va="bottom", fontsize=5.5, color=MUTED, rotation=90)
                continue
            mu, lo, hi, _ = s
            shown = mu if floor is None else max(mu, floor)
            ax.bar(m + off, shown, w, color=c if solid else "white", edgecolor=c, lw=0.9,
                   hatch=None if solid else "/////", zorder=2)
            if floor is not None and mu < floor:
                ax.text(m + off, floor, f"{mu:.0f}", ha="center", va="top", fontsize=5.5, color=INK, rotation=90)
            else:
                ax.errorbar(m + off, mu, yerr=[[lo], [hi]], fmt="none", ecolor="#333333", elinewidth=0.6,
                            capsize=1.2, zorder=3)
    ax.axhline(0, color="#888888", lw=0.6, zorder=1)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(*ylim)


def fig_main():
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 4.9), sharex=True)
    lims = {"CarRacing": (-150, 950), "CarRacing with obstacles": (-150, 700), "LunarLander": (0, 100),
            "Reacher": (0, 100)}
    for ax, (name, (d, field, keys, ref)) in zip(axs.flat, TASKS.items()):
        G = load(d)
        vals = [(stat(G, k, field), stat(G, k + "_rc", field) if k else None) for k in keys]
        bars(ax, vals, [c for _, c in METHODS], lims[name], floor=lims[name][0] if field == "ret" else None)
        r = stat(G, ref, field)
        if r is not None:
            ax.axhline(r[0], color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_title(name, color=INK, fontweight="bold", loc="left")
        ax.set_ylabel("return" if field == "ret" else ("landed (%)" if name == "LunarLander" else "on target (%)"))
    for ax in axs[1]:
        ax.set_xticks(range(len(METHODS)))
        ax.set_xticklabels([m for m, _ in METHODS], rotation=55, ha="right", rotation_mode="anchor", fontsize=6)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc="#777777", ec="#777777", label="training colours"),
         Patch(fc="white", ec="#777777", hatch="/////", label="unseen colours"),
         Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 2)), label="planner on the simulator state (reference)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "main_results")


# ----------------------------------------------------------------------------------------------- 3. robustness
def fig_robust():
    """grouped bars: 5 test conditions x 4 controllers (conditions are categories, not an ordered axis)."""
    G = load("results/main_obst")
    conds = [("training\ncolours", ""), ("unseen\ncolours", "_rc"), ("pixel\nnoise", "_noise"), ("blur", "_blur"),
             ("triangular\nblocks", "_shape")]
    rows = [("World Models VAE (Ha & Schmidhuber 2018)", "ob_vae_wm", C_VAE),
            ("VAE + recolouring (Tobin et al. 2017)", "ob_vaedr_wm", C_VAEDR),
            ("ours, student, CNN reader", "ob_cnnnz_wmpriv_student", C_CNN),
            ("ours, student, VLM reader", "ob_vlmnz_wmpriv_student", C_VLM)]
    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    x = np.arange(len(conds)); w = 0.2
    for j, (lab, k, c) in enumerate(rows):
        S = [stat(G, k + suf, "ret") for _, suf in conds]
        mu = np.array([s[0] for s in S]); e = np.array([s[1] for s in S])
        ax.bar(x + (j - 1.5) * w, mu, w * 0.9, color=c, label=lab, zorder=2)
        ax.errorbar(x + (j - 1.5) * w, mu, yerr=e, fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.2, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([c for c, _ in conds])
    ax.set_ylabel("return")
    ax.axhline(0, color="#888888", lw=0.6, zorder=1)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, 1.25))
    fig.tight_layout()
    save(fig, "robustness")


# ----------------------------------------------------------------------------------------------- 4. readers
def metrics(d):
    p = os.path.join(d, "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fig_readers():
    groups = [("CarRacing with obstacles", "results/vlmft/cnn_obst", "results/vlmft/qwen2b_obst", "val_onroad_r2", "dr_onroad_r2",
               [("offset", "offset"), ("heading", "heading"), ("road\nahead", "ang12"), ("block\nahead", "obs_fwd")]),
              ("LunarLander", "results/lunar/readers/cnn2", "results/lunar/readers/vlm2", "val_r2", "rc_r2",
               [("$v_x$", "vx"), ("$v_y$", "vy"), ("angle", "angle"), ("ang.\nvel.", "angvel")]),
              ("Reacher", "results/reacher/readers/cnn", "results/reacher/readers/vlm", "val_r2", "rc_r2",
               [("target\n$x$", "tx"), ("tip to\ntarget $x$", "dx"), ("tip to\ntarget $y$", "dy"), ("joint\nvel.", "dq1")])]
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.3), gridspec_kw={"width_ratios": [1, 1, 1, 0.85]})
    floor = -0.8
    for ax, (name, dc, dv, ks, kr, vars_) in zip(axs, groups):
        mc, mv = metrics(dc), metrics(dv)
        x = np.arange(len(vars_)); w = 0.2
        for j, (m, c, kk, solid, off) in enumerate(((mc, C_CNN, ks, True, -1.5), (mc, C_CNN, kr, False, -0.5),
                                                    (mv, C_VLM, ks, True, 0.5), (mv, C_VLM, kr, False, 1.5))):
            v = np.array([m[kk][n] for _, n in vars_])
            ax.bar(x + off * w, np.maximum(v, floor), w * 0.92, color=c if solid else "white", edgecolor=c, lw=0.7,
                   hatch=None if solid else "////", zorder=2)
            for xi, vi in zip(x, v):
                if vi < floor:
                    ax.text(xi + off * w, floor + 0.02, f"{vi:.1f}", rotation=90, ha="center", va="bottom", fontsize=5,
                            color=INK)
        ax.set_xticks(x); ax.set_xticklabels([l for l, _ in vars_], fontsize=6, linespacing=1.0)
        ax.set_ylim(floor, 1.02); ax.axhline(0, color="#888888", lw=0.6)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(name, color=INK, fontweight="bold", loc="left", fontsize=7.5)
        if ax is axs[0]:
            ax.set_ylabel("reader $R^2$")
        else:
            ax.set_yticklabels([])
    # label efficiency (obstacles, heading)
    ax = axs[3]
    fr = [0.25, 0.5, 1.0]
    for arch, c, mk in (("cnn", C_CNN, "o"), ("qwen2b", C_VLM, "D")):
        for key, ls, fill in (("val_onroad_r2", "-", True), ("dr_onroad_r2", "--", False)):
            v = []
            for f in fr:
                m = metrics(f"results/vlmft/{arch}_obst" + ("" if f == 1.0 else f"_f{f}"))
                v.append(m[key]["heading"] if m else np.nan)
            ax.plot(fr, np.maximum(v, floor), color=c, ls=ls, lw=1.6, marker=mk, ms=4,
                    mfc=c if fill else "white", mec=c, zorder=3)
    ax.set_xticks(fr); ax.set_xticklabels(["25%", "50%", "100%"])
    ax.set_xlabel("labelled episodes", fontsize=6.5)
    ax.set_ylim(floor, 1.02); ax.axhline(0, color="#888888", lw=0.6)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_yticklabels([])
    ax.set_title("obstacles: heading\nvs. labelled data", color=INK, fontweight="bold", loc="left", fontsize=7.5)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc=C_CNN, ec=C_CNN, label="CNN, training colours"), Patch(fc="white", ec=C_CNN, hatch="////", label="CNN, unseen colours"),
         Patch(fc=C_VLM, ec=C_VLM, label="VLM, training colours"), Patch(fc="white", ec=C_VLM, hatch="////", label="VLM, unseen colours"),
         Line2D([], [], color=MUTED, ls="--", marker="o", mfc="white", ms=3.5, label="right: dashed = unseen colours")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    save(fig, "readers")


# ----------------------------------------------------------------------------------------------- compact table
def table_summary():
    names = [r"World Models VAE~\citep{ha2018worldmodels}", r"VAE + recolouring~\citep{tobin2017domain}",
             r"Dreamer-style, VLM reader~\citep{hafner2020dreamer}",
             "ours, planner, CNN reader", "ours, planner, VLM reader", "ours, student, CNN reader",
             "ours, student, VLM reader"]
    cols = ["CarRacing with obstacles", "LunarLander", "Reacher", "CarRacing"]
    loaded = {t: load(TASKS[t][0]) for t in cols}
    L = [r"\begin{tabular}{lcccccccc}", r"\toprule",
         r"& \multicolumn{2}{c}{CarRacing + obstacles} & \multicolumn{2}{c}{LunarLander} & \multicolumn{2}{c}{Reacher} & \multicolumn{2}{c}{CarRacing} \\",
         r"& \multicolumn{2}{c}{return} & \multicolumn{2}{c}{landed (\%)} & \multicolumn{2}{c}{on target (\%)} & \multicolumn{2}{c}{return} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"& train & unseen & train & unseen & train & unseen & train & unseen \\", r"\midrule"]
    best = {}
    cells = []
    for i, nm in enumerate(names):
        row = []
        for t in cols:
            d, field, keys, _ = TASKS[t]
            k = keys[i]
            for suf in ("", "_rc"):
                s = stat(loaded[t], k + suf, field) if k else None
                row.append(None if s is None else s[0])
        cells.append(row)
    A = np.array([[np.nan if v is None else v for v in r] for r in cells])
    mx = np.nanmax(A, 0)
    for i, nm in enumerate(names):
        out = []
        for j, v in enumerate(cells[i]):
            if v is None:
                out.append("--"); continue
            s = f"{v:.0f}".replace("-", "$-$")
            out.append(r"\textbf{" + s + "}" if abs(v - mx[j]) < 0.5 else s)
        if i == 3:
            L.append(r"\midrule")
        L.append(nm + " & " + " & ".join(out) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open("paper/tables/wm_summary.tex", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:] == ["pipeline"]:                     # only Figure 1's diagram (needs no result files)
        fig_pipeline(); sys.exit()
    for name, (d, field, keys, ref) in TASKS.items():      # check every key is complete
        G = load(d)
        for k in keys + ([ref] if ref else []):
            for suf in ("", "_rc"):
                if k and not (suf and k == ref):
                    n = len(G.get(k + suf, {}))
                    if n != 30:
                        print(f"WARNING {name}: {k + suf} has {n} episodes")
    fig_envs(); fig_pipeline(); fig_main(); fig_robust(); fig_readers(); table_summary()
