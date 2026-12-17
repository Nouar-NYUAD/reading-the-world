"""Rebuild Figure 1 and the screening/compute tables from released source inputs.

No training or simulator access is needed. Called by paper_v4.py after its main
result aggregation. Input provenance is in assets/input_provenance.json.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
INK, MUTED = S.INK, S.MUTED


def texnum(x, places=2):
    x = round(float(x), places)
    return f'{0.0 if x == 0 else x:.{places}f}'.replace('-', '$-$')


def environment_figure(out):
    frames = np.load('assets/figure1_frames.npz')
    names = [('obst', 'CarRacing\nwith obstacles'), ('lunar', '\nLunarLander'),
             ('reacher', 'Reacher\n(MuJoCo)'), ('bic', 'Ball-in-Cup\n(DMC)')]
    labels = ['road geometry,\nspeed, yaw rate,\ngrass, next block\n(11 variables)',
              'position, velocity,\nangle, angular rate,\nleg contacts\n(8; 3 frames)',
              'joint angles/rates,\ntarget and\nfingertip offset\n(10; 3 frames)',
              'cup position/rate;\nrelative ball\nposition/rate\n(8; 3 frames)']
    S.apply()
    fig = plt.figure(figsize=(S.TEXT_W, 3.2))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, .53], hspace=.08, wspace=.10)
    for j, (key, name) in enumerate(names):
        for i, mode in enumerate(['train', 'unseen']):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(frames[key + '_' + mode], interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('auto')
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_color(S.FAINT); spine.set_linewidth(.5)
            if not i: ax.set_title(name, fontsize=8)
            if not j: ax.set_ylabel(['training colours', 'unseen colours'][i], fontsize=7.5, color=MUTED)
        ax = fig.add_subplot(grid[2, j]); ax.axis('off')
        ax.text(.5, .94, labels[j], ha='center', va='top', fontsize=7, color=MUTED, transform=ax.transAxes,
                linespacing=1.1)
    fig.savefig(out/'figures/envs.pdf', bbox_inches='tight'); plt.close(fig)


def screening_table(out):
    lines = [r'\begin{tabular}{lrrrrrrr}\toprule',
             r'Encoder & dim & offset & heading & curvature & speed & jitter & ms/frame \\', r'\midrule']
    for folder, suffix in [('standard', ''), ('hires', r' (600$\times$400)')]:
        for path in sorted(Path('results/screening', folder).glob('*.json')):
            d = json.loads(path.read_text())
            cells = [str(d['dim'])] + [texnum(max(d['r2_road'][k], d['r2_nl_road'][k]))
                                      for k in ['offset', 'heading', 'curv_ahead', 'fwd_speed']]
            cells += [texnum(d['jitter_ratio'], 1), texnum(1000*d['s_per_frame'], 1)]
            lines.append(d['encoder'] + suffix + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (out/'tables/screening.tex').write_text('\n'.join(lines)+'\n', newline='\n')


def span(values):
    a, b = min(values), max(values)
    return str(a) if a == b else f'{a}--{b}'


def compute_table(out):
    raw = json.loads(Path('results/compute_allocations.json').read_text())
    rows = raw['allocations']
    good = [r for r in rows if r['state'] == 'COMPLETED']
    groups = []
    def add(label, patterns, ranges=False):
        subsets = [[r for r in good if re.fullmatch(pattern, r['name'])] for pattern in patterns]
        if not all(subsets): raise ValueError(f'No accounting records for {label}: {patterns}')
        selected = [r for group in subsets for r in group]
        secs = [r['elapsed_seconds'] / 3600 for r in selected]
        times = (texnum(min(secs), 1) + '--' + texnum(max(secs), 1) if ranges else
                 ' / '.join(texnum(np.median([r['elapsed_seconds']/3600 for r in group]), 1) for group in subsets))
        groups.append(dict(label=label, patterns=patterns, job_ids=[r['job_id'] for r in selected],
                           cores=span([r['cpus'] for r in selected]), memory_gb=span([r['memory_gb'] for r in selected]),
                           gpus=span([r['gpus'] for r in selected]), wall_hours=times))
    add('CarRacing reader: Qwen / Gemma / DINOv2 / random DINOv2 / CNN',
        [r'ob_rd_vlm(?:_seed[12])?', r'ob_rd_gemma(?:_seed[12])?', r'dino_rd_obst_seed[0-2]',
         r'dinorand_rd_obst_seed[0-2]', r'ob_rd_cnn(?:_seed[12])?'])
    add('CarRacing reader: frozen DINOv2 / DINOv2 all weights / random DINOv2, tuned lr / its lr sweep',
        [r'dinofz_rd_obst_seed[0-2]', r'dinoft_rd_obst_seed[0-2]', r'dinorand_lr3e5_rd_obst_seed[12]', r'sw_dinorand_lr(?:1e4|3e5|1e5)_obst'])
    add('CarRacing DAgger students (Ours and controls)', [r'ob_dag_(?:ob_(?:vlm|cnn)nz|(?:vlmnz|cnnnz)_seed[12]|(?:gemma|dino|dinorand|dinoft|dinofz|dinorand_lr3e5)(?:_seed[0-2])?)'], True)
    add('CarRacing planner: 20 test tracks, both colourings', [r'ob_planner_seed[0-2]'])
    add('Games: world model, Qwen/CNN readers and planner tests', [r'seed_'+g+r'_[12]' for g in ['ll','rc','bic']])
    add('Games: Gemma reader and planner tests', [r'gm_'+g+r'_seed[0-2]' for g in ['lunar','reacher','bic']])
    add('Games: DINOv2 reader, what-if and planner tests', [r'dino_'+g+r'_s[0-2]' for g in ['ll','rc','bic']])
    add('Games: random DINOv2 reader, what-if and planner tests', [r'dinorand_'+g+r'_s[0-2]' for g in ['ll','rc','bic']])
    add('Games: random DINOv2 lr sweep, reader only (seed 0)', [r'sw_dinorand_lr(?:1e4|3e5|1e5)_'+g for g in ['ll','rc','bic']])
    add('Games: random DINOv2 at the tuned lr, same jobs', [r'dinorand_lr1e4_ll_s[0-2]', r'dinorand_lr1e4_rc_s[0-2]', r'dinorand_lr1e5_bic_s[0-2]'])
    add('Games: DINOv2 all weights, same jobs', [r'dinoft_'+g+r'_s[0-2]' for g in ['ll','rc','bic']])
    add('Games: frozen DINOv2, same jobs', [r'dinofz_'+g+r'_s[0-2]' for g in ['ll','rc','bic']])
    add('Supplementary controls: controller validation / LunarLander replay',
        [r'rtw_val_(?:obst|lunar|reacher|bic)', r'rtw_replay_ll'])
    add('Supplementary controls: read state vs. visual features as student input', [r'rtw_ab_(?:obst|lunar|reacher|bic)'], True)
    add('Supplementary controls: ResNet-18 from scratch / ImageNet init, reader and planner tests',
        [r'r18_(?:obst|lunar|reacher|bic)_scratch', r'r18_(?:obst|lunar|reacher|bic)_imagenet'])
    add('Supplementary controls: DreamerV3 probe data / linear probes',
        [r'probe_data_(?:obst|lunar|reacher|bic)', r'probe_(?:obst|lunar|reacher|bic)_aug[01]'])
    add('Games: standalone DAgger jobs', [r'(?:ll_dagger|rc_dagger|bic_dagger|gm_dg_(?:lunar|reacher|bic)_seed[0-2])'], True)
    add('DreamerV3: CarRacing / LunarLander / Reacher / Ball-in-Cup',
        [r'dreamer_'+g+r'_s[0-2]' for g in ['carobst','lunar','reacher']] + [r'dreamer_bic(?:_s[12])?'])
    add('DreamerV3 with recolouring: same task order',
        [r'dreamer_aug_'+g+r'_s[0-2]' for g in ['carobst','lunar','reacher']] + [r'dreamer_bic_aug_s[0-2]'])
    add('World Models VAE baseline: CarRacing (mixed CPU/GPU jobs)', [r'ob_vae(?:_seed[12])?'])
    add('World Models VAE baseline: games, with/without recolouring', [g+r'_vae(?:dr)?(?:_seed[12])?' for g in ['ll','rc','bic']])
    add('Bundled what-if tests, all seeds', [r'cf_all_seeds'])
    add('CarRacing whole-method what-if', [r'cf_pipe_obst'])
    add('Data-size and no-recolouring ablations', [r'(?:scale_(?:ll|rc|bic)_n.+|norc_(?:ll|rc|bic)_s[0-2]|norc_(?:rd_.+|planner_obst_seed[0-2]))'], True)
    add('Offline data collection', [r'(?:ob_collect|obst_collect|ll_collect|lunar_collect|rc_data|bic_data|bic_expert)'], True)
    lines = [r'\begin{tabular}{p{6.3cm}p{2.5cm}cp{2.8cm}}', r'\toprule',
             r'run & cores / memory (GB) & GPUs & wall time (h) \\', r'\midrule']
    for g in groups:
        lines.append(f"{g['label']} & {g['cores']} / {g['memory_gb']} & {g['gpus']} & {g['wall_hours']}" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (out/'tables/compute.tex').write_text('\n'.join(lines)+'\n', newline='\n')
    cpu = sum(r['cpus'] * r['elapsed_seconds'] for r in rows)/3600
    gpu = sum(r['gpus'] * r['elapsed_seconds'] for r in rows)/3600
    audit = dict(captured_on_utc=raw['captured_on_utc'], allocation_count=len(rows), gpu_hours=gpu, cpu_core_hours=cpu,
                 scope='All project allocations in the frozen accounting snapshot, including preliminary and failed jobs.', groups=groups)
    (out/'compute_summary.json').write_text(json.dumps(audit, indent=2))
    return {'TotalGpuHours':f'{gpu:,.0f}', 'TotalCpuHours':f'{cpu:,.0f}'}


def build(output):
    out = Path(output)
    (out/'figures').mkdir(parents=True, exist_ok=True); (out/'tables').mkdir(exist_ok=True)
    environment_figure(out); pipeline_figure(out); screening_table(out)
    numbers = compute_table(out)
    text = json.loads(Path('results/screening/answers.json').read_text())
    numbers['ScreenFrames'] = str(text['frames_per_run'])
    numbers['ScreenUniqueAnswers'] = str(max(len({tuple(row) for row in v}) for v in text['numeric_predictions'].values()))
    return numbers


# The diagram is defined below; it has no dependence on experiment outputs.


def draw_pipeline():
    """Figure 1 (top): the agent at test time (frames only) and, dashed, what is used only in training (review: show the
    simulator labels and the privileged DAgger teacher). The axes fill a figure of the text width (5.5 in) and one data
    unit is the same length on both axes, so font sizes are printed sizes. Returns (figure, axes, the box patches with
    their texts, the training frame with its notes)."""
    S.apply()
    W = 5.5 * 72 / 102                                   # points per data unit (x from -1 to 101)
    y_lo, y_hi = -0.8, 31.0
    fig = plt.figure(figsize=(5.5, (y_hi - y_lo) * W / 72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1, 101); ax.set_ylim(y_lo, y_hi); ax.axis("off")
    ax.text(50, 29.0, "State-reader world model (Ours)", ha="center", va="center", fontsize=8.5, fontweight="bold",
            color=INK)
    GREY = "#f3f2ef"
    boxes = [(11, "camera\nframes", GREY), (20, "pretrained\nreader + LoRA\n(VLM or DINOv2)", S.VLM_LIGHT),
             (18, "interpretable\nstate (offset,\nheading, ...)", S.VLM_LIGHT),
             (16, "world model\n(MLP) +\nCEM planner", GREY), (15, "fast policy\n(DAgger\nstudent)", GREY)]
    gap = (100 - sum(b[0] for b in boxes)) / (len(boxes) - 1)
    xs = [sum(b[0] for b in boxes[:k]) + k * gap for k in range(len(boxes))]
    y0, h = 13.0, 10.0
    drawn = []
    for x, (w, t, c) in zip(xs, boxes):
        b = ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=c,
                                        ec=S.VLM if c == S.VLM_LIGHT else S.FAINT, lw=0.7))
        drawn.append((b, ax.text(x + w / 2, y0 + h / 2, t, ha="center", va="center", fontsize=7.5, color=INK,
                                 linespacing=1.1)))
    for k in range(len(boxes) - 1):
        ax.annotate("", (xs[k + 1] - 0.4, y0 + h / 2), (xs[k] + boxes[k][0] + 0.4, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=8))
    lab = dict(va="center", fontsize=7, color=MUTED, style="italic")
    ax.text(0, 25.0, "test time: frames only", ha="left", **lab)
    ax.text(xs[2] + boxes[2][0] / 2, 25.0, "readable: set a variable, ask what if", ha="center", **lab)
    ax.text(xs[3] + boxes[3][0] + gap / 2, 25.0, "teaches", ha="center", **lab)
    # training only (dashed): simulator labels -> reader and world model; planner on the simulator state -> student
    fx0, fx1, fy0, fy1 = xs[1] - 1.0, 100.5, 0.0, 9.0
    frame = ax.add_patch(FancyBboxPatch((fx0, fy0), fx1 - fx0, fy1 - fy0, boxstyle="round,pad=0,rounding_size=1.5",
                                        fc="white", ec=S.FAINT, lw=0.7, ls=(0, (3, 2))))
    ax.text(xs[0] + boxes[0][0] / 2, (fy0 + fy1) / 2, "training\nonly", ha="center", va="center", fontsize=7.2,
            color=MUTED, fontweight="bold", linespacing=1.1)
    notes = []
    for b, t in [(1, "simulator state\nlabels supervise\nthe reader"), (3, "learned from\nsimulator states\nin expert data"),
                 (4, "teacher plans\non simulator\nstate")]:
        cx = xs[b] + boxes[b][0] / 2
        notes.append(ax.text(cx, (fy0 + fy1) / 2, t, ha="center", va="center", fontsize=6.8, color=MUTED,
                             linespacing=1.05))
        ax.annotate("", (cx, y0 - 0.3), (cx, fy1 + 0.3), arrowprops=dict(arrowstyle="-|>", color=S.FAINT, lw=0.7,
                                                                       mutation_scale=7))
    return fig, ax, drawn, (frame, notes)


def pipeline_figure(out):
    fig = draw_pipeline()[0]
    fig.savefig(out / "figures/pipeline.pdf"); plt.close(fig)
