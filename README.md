<div align="center">

# Reading the World

### Pretrained Vision Models as State Readers for Interpretable World Models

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

World models that learn from pixels usually predict in the latent space of an encoder trained on the target task. That
latent has no fixed meaning: one cannot read a variable, set it, or ask what would happen if it were different.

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

Training colours / unseen colours (from `paper/tables/main.tex`):

| | CarRacing return | LunarLander landed % | Reacher on target % | Ball-in-Cup return |
|---|:---:|:---:|:---:|:---:|
| Ours: planner, VLM reader (Qwen3-VL-2B) | 404 / 445 | 29 / 20 | 44 / 27 | 925 / 908 |
| Ours: planner, CNN reader | 238 / 193 | 1 / 1 | 13 / 2 | 868 / 648 |
| Ours: DAgger student, VLM reader | 572 / 580 | 52 / 38 | 19 / 11 | 164 / 153 |
| Ours: actor in imagination, VLM reader | 217 / 222 | 13 / 13 | 48 / 28 | 607 / 606 |
| World Models VAE + planner | 430 / −54 | 0 / 0 | 0 / 0 | 29 / 56 |
| VAE with recolouring + planner | 294 / 329 | 0 / 0 | 1 / 2 | 43 / 18 |
| DreamerV3 | 827 / −15 | 83 / 0 | 99 / 0 | 928 / 656 |
| DreamerV3 with recolouring | 688 / 746 | 83 / 64 | 83 / 20 | 968 / 966 |

Reader backbones, same recipe (CarRacing: DAgger student; the others: planner; from `paper/tables/backbone.tex`):

| | CarRacing return | LunarLander landed % | Reacher on target % | Ball-in-Cup return |
|---|:---:|:---:|:---:|:---:|
| Qwen3-VL-2B | 572 / 580 | 32 / 22 | 43 / 30 | 704 / 632 |
| Gemma 4 E2B | 597 / 611 | 53 / 39 | 56 / 43 | 781 / 722 |
| DINOv2-base | 631 / 625 | 26 / 22 | 58 / 39 | 629 / 555 |
| DINOv2-base, random init (all weights trained) | 41 / −32 | 0 / 0 | 0 / 0 | 33 / 33 |
| CNN from scratch | 525 / 549 | 2 / 0 | 11 / 2 | 408 / 264 |

What we find:

- Every tested pretrained reader beats our CNN reader trained from scratch on every task, and the vision-only DINOv2 is
  about as good as the VLMs, so a language model is not required. The same DINOv2-base architecture trained from random
  weights under the same schedule reads the state far less accurately (mean R² −0.09 to 0.47 against 0.85 to 0.96
  pretrained) and fails in control on every task: pretrained initialisation is effective with our data and budget,
  which does not show that training from scratch cannot work (the random one trains all weights, the pretrained one LoRA). Gemma's
  batch 8 gives it 4x the updates on the three smaller tasks.
- The World Models VAE baseline fails on the three tasks that depend on a few-pixel object.
- DreamerV3 is stronger in the training colours on three tasks and on par on Ball-in-Cup. In unseen colours it collapses
  unless it gets the same kind of colour augmentation; with it, it is as robust as our agent. Robustness comes largely
  from augmentation, but without augmentation the pretrained reader keeps much of it on two tasks, while the CNN reader loses most of it on all four.
- What if (`paper/tables/whatif.tex`): after a push or a moved object, our world model predicts the effect after ten
  steps with a median error of 0.08 (LunarLander) and 0.07 (Reacher) of the effect, against 0.21 and 0.63 for assuming
  the change persists (predicting no effect scores 1). On Ball-in-Cup the effect dies out within ten steps, and our
  world model does not beat predicting no effect. From pixels, reading errors dominate; training the reader on moved
  scenes reduces them.
- A learned terminal value for the planner (as in TD-MPC) lowered the tuning return on every task and is not used.

## Reproducing the tables and numbers

The release [`results-v2`](https://github.com/Nouar-NYUAD/reading-the-world/releases/tag/results-v2) holds the 17,112
result files the paper generator reads (28 MB). From the repository root:

```bash
tar xzf reading-the-world-results.tar.gz
python code/paper_v4.py        # -> paper_v4/{tables, figures, numbers.tex, all.json}
```

This reproduces every generated table and number byte for byte (tested in an empty directory without the offline
frame data, `jobs/paper_replay_test.sbatch`). Not included: the offline frame data and checkpoints (regenerated by the
scripts), and the inputs of the frozen-encoder screening (Table 10). Reader update counts: `results/reader_training_steps.txt`.

## Repository layout

```
code/      CarRacing with obstacles: data, readers (VLM / DINOv2 / CNN), world model, planner, DAgger, baselines,
           what-if tests, paper generator (paper_v4.py: every table, figure and number of the paper)
lunar/     LunarLander, Reacher, Ball-in-Cup (GAME=ll_common | rc_common | bic_common): data, readers, planner,
           DAgger, actor in imagination, VAE baseline, what-if tests
dreamer/   wrappers to run the official DreamerV3 on our tasks and test seeds
jobs/      Slurm job files (NYU Abu Dhabi Jubail cluster, A100 GPUs)
paper/     LaTeX source, generated tables / figures / numbers, PDF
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
| Tables, figures, numbers | `paper_v4.py`, `paper_figs.py` (Figure 1) | |

## Citation

```bibtex
@misc{aldahoul2026readingworld,
  title  = {Reading the World: Pretrained Vision Models as State Readers for Interpretable World Models},
  author = {AlDahoul, Nouar and Zaki, Yasir},
  year   = {2026},
  note   = {Manuscript under submission}
}
```

<div align="center"><sub>MIT licence · built with Gymnasium, MuJoCo, DeepMind Control, PyTorch, Hugging Face Transformers and PEFT</sub></div>
