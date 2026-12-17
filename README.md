<div align="center">

# Reading the World

### Pretrained Vision Models as Supervised State Readers

**Nouar AlDahoul · Yasir Zaki** (New York University Abu Dhabi)

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Readers](https://img.shields.io/badge/readers-Qwen3--VL%20%7C%20Gemma%204%20%7C%20DINOv2%20%2B%20LoRA-7B61FF)
![Tasks](https://img.shields.io/badge/tasks-CarRacing%20%7C%20LunarLander%20%7C%20Reacher%20%7C%20Ball--in--Cup-0081A5)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/media/ob.gif" width="620" alt="Our student driving CarRacing with obstacles in the training colours and in unseen colours">

*Example test episode: the fast policy taught by our world model, reading the state with the fine-tuned VLM, on a test
track with obstacles, in the training colours (left) and in colours never seen in training (right).*

</div>

---

## The idea

<p align="center"><img src="docs/media/pipeline.png" width="760" alt="pipeline"></p>

World models that learn from pixels usually predict in the latent space of an encoder trained on the target task.
Those coordinates have no prescribed physical meanings, making named physical interventions harder to specify.

We fine-tune a large **pretrained vision model** (Qwen3-VL-2B, Gemma 4 E2B or DINOv2-base, each with LoRA and a
regression head) to **read an interpretable state** from the camera frames: positions, velocities, the road ahead, the
next obstacle. A world model (MLP) learned on that state from offline expert trajectories with simulator state labels (on CarRacing
also the recorded rewards) **plans** with the cross-entropy
method and a data-support penalty, and **teaches a fast policy** with DAgger. Because the state has a fixed meaning, we
can test **what-if** queries against the simulator.

## Tasks

<p align="center"><img src="docs/media/envs.png" width="760" alt="environments"></p>

| Task | State read from pixels |
|---|---|
| CarRacing with obstacles (blue blocks cover half the road) | offset, heading, road angle at 4 distances, speed, yaw rate, on grass, next block |
| LunarLander | position, velocity, angle, angular velocity, leg contacts (3 frames) |
| MuJoCo Reacher | joint angles and velocities, target, fingertip-to-target offset (3 frames) |
| DeepMind Control Ball-in-Cup | cup position, ball relative to cup, both velocities (3 frames) |

Every system is tested on 30 test seeds (CarRacing: 20 test tracks) in the training colours and in colours never seen
in training. Readers, world models and policies are trained with **three training seeds**; we report mean ± sd over
seeds (population sd; with three seeds, differences are descriptive).

## Results

<p align="center"><img src="docs/media/main_results.png" width="760" alt="main results"></p>

Training colours / unseen colours (from `tables/main.tex`):

| | CarRacing return | LunarLander landed % | Reacher on target % | Ball-in-Cup return |
|---|:---:|:---:|:---:|:---:|
| (Ours) planner, VLM reader (Qwen3-VL-2B) | 404 / 445 | 29 / 20 | 44 / 27 | 925 / 908 |
| (control) planner, CNN reader (World Models encoder [Ha & Schmidhuber 2018](https://doi.org/10.48550/arXiv.1803.10122)) | 238 / 193 | 1 / 1 | 13 / 2 | 868 / 648 |
| (Ours) DAgger student, VLM reader | 572 / 580 | 52 / 38 | 19 / 11 | 164 / 153 |
| (Ours) actor in imagination, VLM reader | 217 / 222 | 13 / 13 | 48 / 28 | 607 / 606 |
| World Models VAE + planner | 430 / −54 | 0 / 0 | 0 / 0 | 29 / 56 |
| VAE with recolouring + planner | 294 / 329 | 0 / 0 | 1 / 2 | 43 / 18 |
| DreamerV3 | 827 / −15 | 83 / 0 | 99 / 0 | 928 / 656 |
| DreamerV3 with recolouring | 688 / 746 | 83 / 64 | 83 / 20 | 968 / 966 |

Reader backbones, same recipe (CarRacing: DAgger student; the others: planner; from `tables/backbone.tex`):

| | CarRacing return | LunarLander landed % | Reacher on target % | Ball-in-Cup return |
|---|:---:|:---:|:---:|:---:|
| Qwen3-VL-2B | 572 / 580 | 29 / 20 | 43 / 30 | 704 / 632 |
| Gemma 4 E2B | 597 / 611 | 53 / 39 | 56 / 43 | 781 / 722 |
| DINOv2-base | 631 / 625 | 26 / 22 | 58 / 39 | 629 / 555 |
| DINOv2-base, pretrained, frozen (only the head trained) | 279 / 249 | 0 / 0 | 6 / 1 | 411 / 226 |
| DINOv2-base, pretrained, all weights trained (no LoRA) | 87 / −28 | 1 / 0 | 61 / 36 | 407 / 421 |
| DINOv2-base, random init (all weights trained) | 41 / −32 | 0 / 0 | 0 / 0 | 33 / 33 |
| DINOv2-base, random init, tuned learning rate | 579 / 345 | 0 / 0 | 1 / 1 | 99 / 33 |
| CNN from scratch (control, World Models encoder) | 525 / 549 | 2 / 0 | 11 / 2 | 408 / 264 |

What we find:

- Under the shared controller settings, every pretrained reader fine-tuned with LoRA has higher mean performance than the CNN (World Models encoder) on every task, and the
  vision-only DINOv2 is about as good as the VLMs, so a language model is not required. The same DINOv2-base
  architecture trained from random weights under the same schedule reads the state far less accurately (mean R² −0.09
  to 0.47 against 0.85 to 0.96 pretrained) and fails in control on every task. With its learning rate tuned on
  validation R² (and 3x the epochs) its CarRacing student nearly matches the pretrained one in the training colours
  (579 vs 631) but not in unseen colours (345 vs 625), and it still fails on the other three tasks. Training all weights
  of the pretrained DINOv2 the same way (no LoRA) is worse than LoRA on three tasks. The frozen pretrained DINOv2 with
  only the head trained reads every task less accurately than with LoRA or the CNN in the training colours (mean R²
  0.25 to 0.74) and is worse than LoRA in control on every task. In these tested DINOv2 configurations, pretraining and
  encoder adaptation improve control on three tasks and colour robustness on CarRacing; broader training from scratch
  remains untested. Gemma's batch 8 gives it 4x the updates on the three smaller tasks.
- The World Models VAE baseline fails on the three tasks that depend on a few-pixel object.
- DreamerV3 is stronger in the training colours on three tasks and on par on Ball-in-Cup. In unseen colours it collapses
  unless it gets colour augmentation. With recolouring it exceeds all three Qwen-based controllers on three tasks;
  on Reacher the planner and imagination actor have higher means. Each controller is reported separately. Robustness comes largely
  from augmentation, but without augmentation the pretrained reader keeps much of it on two tasks, while the CNN reader loses most of it on all four.
- What if (`tables/whatif.tex`): after a push or a moved object, our world model predicts the effect after ten
  decisions with a median error of 0.08 (LunarLander) and 0.07 (Reacher) of the effect, against 0.21 and 0.63 for assuming
  the change persists (predicting no effect scores 1). On Ball-in-Cup the effect dies out within ten steps, and our
  world model does not beat predicting no effect. From pixels, reading errors dominate; training the reader on moved
  scenes reduces them.
- A learned terminal value for the planner (as in TD-MPC) lowered the tuning return on every task and is not used.

## Data budgets

<img src="docs/media/data.png" width="760" alt="Returns against simulator data steps for the four tasks">

Expert-data test returns for our agents and online training returns for DreamerV3 use different measurements.
This figure describes data budgets; it is not a controlled sample-efficiency comparison.

## Reproducing the tables and numbers

The [results-v6 release](https://github.com/Nouar-NYUAD/reading-the-world/releases/tag/results-v6) contains the main result files and original frozen-screening arrays. Small inputs, example frames and the accounting snapshot are tracked here. [Read the manuscript](main.pdf).

Download `reading-the-world-results.tar.gz`, then run:

```bash
python -m pip install -r requirements-reproduce.txt
python code/build_paper.py --archive reading-the-world-results.tar.gz --compile
```

Compilation requires [Tectonic](https://tectonic-typesetting.github.io/). Omit `--compile` to rebuild the 18 tables,
four figure PDFs and numerical macros. Add `--check` to compare all generated TeX files against the canonical paper.
The archive is read in memory, avoiding thousands of small-file writes on Windows. Ordinary unpacked use
(`tar xzf reading-the-world-results.tar.gz`, then `python code/paper_v4.py`) also works.

Scores reproduce at the printed precision. GPU training was not repeated during this final audit. Original
screening scores/features, direct numeric answers and example frames are preserved; the accounting snapshot
regenerates the compute table. Full training trajectories and checkpoints are regenerated by the collection/training
scripts. See [the audit record](docs/research-audit.json) and [the input manifest](assets/reproduction_manifest.json).

## Repository layout

```
code/      CarRacing with obstacles: data, readers (VLM / DINOv2 / CNN), world model, planner, DAgger, baselines,
           what-if tests, paper generator (paper_v4.py + paper_assets.py: every table, figure and numerical macro)
lunar/     LunarLander, Reacher, Ball-in-Cup (GAME=ll_common | rc_common | bic_common): data, readers, planner,
           DAgger, actor in imagination, VAE baseline, what-if tests
dreamer/   wrappers to run the official DreamerV3 on our tasks and test seeds
jobs/      Slurm job files (NYU Abu Dhabi Jubail cluster, A100 GPUs)
main.tex   Canonical manuscript; references.bib, numbers.tex, main.pdf, tables/ and figures/ are adjacent
assets/    Original example frames, provenance and reproduction manifest
results/   all.json (per-seed summaries, written by code/paper_v4.py), data_summary.json, reader_training_steps.txt
docs/      images and animations of this page
```

## Main scripts

| Step | CarRacing (`code/`) | LunarLander / Reacher / Ball-in-Cup (`lunar/`) |
|---|---|---|
| Collect data | `collect.py` (`CR_OBST=1`) | `ll_collect.py`, `bic_data.py` |
| Fine-tune the reader | `vlm_finetune.py --arch vlm\|dino\|cnn` | `ll_reader.py --arch vlm\|dino\|cnn --nf 3 --gap 2` |
| World model + CEM planner | `dynamics.py`, `mpc_drive.py` | `ll_plan.py train_wm` / `drive` |
| Fast policy (DAgger) | `distill.py` | `ll_plan.py label` / `train_st` |
| Actor in imagination | `dream.py` | `imagine_ac.py` |
| What-if tests | `cf_wm_obst.py`, `cf_reader_obst.py`, `cf_pipe_obst.py` | `counterfactual.py`, `cf_reader.py`, `cf_pipeline.py` |
| Baselines | `train_vae.py`, `make_recoloured.py` | `ll_vae.py`, `dreamer/` |
| Tables, figures, numbers | `build_paper.py`, `paper_v4.py`, `paper_assets.py` | |

## Citation

```bibtex
@misc{aldahoul2026readingworld,
  title  = {Reading the World: Pretrained Vision Models as Supervised State Readers},
  author = {AlDahoul, Nouar and Zaki, Yasir},
  year   = {2026},
  note   = {Research manuscript}
}
```

<div align="center"><sub>MIT licence · built with Gymnasium, MuJoCo, DeepMind Control, PyTorch, Hugging Face Transformers and PEFT</sub></div>

## Training and evaluation

`requirements-training.txt` records the reader/control environment observed during finalization; historical runs
were not made with an original locked environment. DreamerV3 uses its separate environment and the official
implementation pinned in `dreamer/README.md`. Slurm scripts retain the original cluster paths and allocations.
Adapt paths and module names for your cluster; GPU work belongs on compute nodes.

Main recipe entry points: `jobs/submit_seeds.sh`, `submit_bic_seeds_gemma.sh`, `submit_dino.sh`,
`submit_dinorand.sh` and `submit_obst_*`. Initial data/reader jobs and game settings are in `jobs/`.
The data-size, no-recolouring, moved-scene and unsuccessful tuning variants are retained because the paper reports
them. Unreported pilot models, stale generators and temporary jobs were removed. The final tree has one branch,
`main`, and one canonical manuscript layout shared with Overleaf.

## December 15 revision and prospective controls

The manuscript is an empirical study of supervised state readers. It uses each controller's reported row separately,
without selecting a combined agent from test performance. The identical LunarLander Qwen configurations now share the
later implementation's evaluation in both tables; see `docs/lunar-provenance.json`. The earlier records remain in the results release.

`code/revision_evaluations.py` runs independent controller selection on 12 standard-colour tuning resets per task and
training seed, and a fresh LunarLander replay. `code/bottleneck_ablation.py` implements a paired DAgger comparison
between explicit physical-state and pre-head visual-feature inputs. Both heads share the frozen, state-supervised
DINOv2+LoRA checkpoint and exactly the same collected observations and privileged teacher labels. This isolates the
bottleneck conditional on that supervision; it does not train an encoder from action labels alone. The two heads have
the same 128-unit hidden layers, optimizer, batches, fixed epochs and episode-level validation split. New rollouts
store executed actions to permit image reconstruction. Protocol: `docs/bottleneck-protocol.json`.

The new jobs were submitted on 15 December 2026 and completed; see `docs/revision-jobs.json`.

On 16 December, matched **ResNet-18 scratch versus ImageNet controls** and **frozen DreamerV3 latent probes** were
also submitted, with seeds 0–2 on all four tasks. The ResNet control trains the full backbone and an identical head
at 224 pixels per frame; validation selects the learning rate before testing. It uses the planner for both
initializations, including CarRacing, so its results cannot directly replace the student-based CarRacing backbone row.
Protocol: [`docs/resnet18-protocol.json`](docs/resnet18-protocol.json).

The Dreamer probes fit a linear readout of named physical states from the existing standard and colour-augmented
checkpoints, while verifying that the encoder and RSSM parameters stay frozen. They include paired unseen colours
and render-only moved-object interventions. Their limited fitting budget and extra temporal context differ from the
main readers; they diagnose state decoding rather than ten-step imagined counterfactual dynamics. Protocol:
[`docs/dreamer-probes-protocol.json`](docs/dreamer-probes-protocol.json).

No new Dreamer RL training or additional training seeds were used. Job IDs, source hashes, dependencies and the
submission snapshot are in [`docs/control-jobs-20261216.json`](docs/control-jobs-20261216.json).

### Outcomes (all jobs completed 17 December; manuscript Appendix C, release results-v6)

- **Controller choice on validation** (12 resets, no test data): the student on CarRacing and LunarLander, the planner
  on Reacher and Ball-in-Cup.
- **Read state vs. visual features** (same frozen DINOv2 reader): the visual-feature student matches or beats the
  read-state student in training colours except on Reacher; in unseen colours the read state is better on
  LunarLander (36% vs. 26% landed) and Reacher (19% vs. 10% on target).
- **ResNet-18** (planner, train / unseen): from scratch CarRacing 394 / 409, LunarLander 4% / 0%, Reacher 53% / 17%,
  Ball-in-Cup 690 / 661; ImageNet init 514 / 497, 13% / 6%, 51% / 38%, 760 / 765. From scratch it is comparable to the
  pretrained readers except on LunarLander; ImageNet initialisation helps in unseen colours on all four tasks.
  Gemma 4 still reads LunarLander, Reacher and Ball-in-Cup more accurately in every seed (mean R² 0.96 / 0.97 / 0.87
  vs. 0.94 / 0.96 / 0.86 for the ImageNet ResNet-18) and lands four times as often on LunarLander (53% vs. 13%); the
  ResNet-18 reads CarRacing better (0.93 vs. 0.86).
- **DreamerV3 linear probes** (mean R², train / unseen colours): CarRacing 0.42 / −0.42, LunarLander 0.74 / 0.16,
  Reacher 0.91 / −0.02, Ball-in-Cup 0.89 / 0.55; the recoloured DreamerV3 is also far lower in unseen colours.
- **LunarLander replay**: a fresh seed-0 run lands 50% (unseen 30%) and matches the legacy `results/lunar/main`
  evaluation episode for episode, not the reported `fix/main` files (40% / 23%). The reported files are kept and the
  discrepancy is stated in the paper.

The reproduction `--check` mode compares all generated TeX byte for byte and checks both aggregate JSON files
with a 1e-9 absolute / 1e-12 relative floating-point tolerance for cross-platform roundoff.

The repeat audit on 15 December checked 44 references and 79 citation-key uses, regenerated all 14 tables and four
figure components, and independently recomputed 285 control aggregates. The main paper remains nine pages; Figure 2
and Table 1 follow the Results heading. See `docs/research-audit.json` for the checks and their limits.
