#!/bin/bash
# Smoke test of the pretrained full fine-tuning arm (DINO_FULL_FT=1, code/dino_reader.py): pretrained weights, no LoRA,
# every parameter trainable; DINO_FULL_FT=1 with DINO_RANDOM_INIT=1 must fail; game reader training + its loader
# (Ball-in-Cup) and the CarRacing reader training (vlm_finetune --arch dino) + its loader ('dinostate:'), both saving
# the whole encoder (full/, no adapter/).
#SBATCH --job-name=dinoft_smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy MUJOCO_GL=egl OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; mkdir -p $SNAP/code; cp code/*.py $SNAP/code/
T=results/smoke_dinoft; rm -rf $T; mkdir -p $T
python - <<'PY'
import os, sys, torch
sys.path.insert(0, "code")
import dino_reader as DR
from transformers import Dinov2Model
os.environ["DINO_FULL_FT"] = "1"
r = DR.DINOReader("cuda", 5, size=(224, 224), train=True)
ref = Dinov2Model.from_pretrained(DR.DINO).to("cuda")
n_all = sum(x.numel() for x in r.model.parameters()); n_tr = sum(x.numel() for x in r.model.parameters() if x.requires_grad)
same = all(torch.equal(a, b) for a, b in zip(r.model.state_dict().values(), ref.state_dict().values()))
print("full ft: trainable", n_tr, "of", n_all, "| equals pretrained:", same, "| peft:", hasattr(r.model, "peft_config"))
assert r.full_ft and not r.random_init and n_tr == n_all and same and not hasattr(r.model, "peft_config")
os.environ["DINO_RANDOM_INIT"] = "1"
try:
    DR.DINOReader("cuda", 5, size=(224, 224), train=True); raise SystemExit("both options accepted")
except ValueError as e:
    print("both options refused:", e)
PY
export DINO_FULL_FT=1
GAME=bic_common python $SNAP/ll_reader.py --arch dino --data data/bic/train --val_rc data/bic/val_rc --nf 3 --gap 2 \
    --p_rc 0.5 --max_steps 5 --out $T/bic | tail -2
ls $T/bic; test -d $T/bic/full && test ! -d $T/bic/adapter
unset DINO_FULL_FT
GAME=bic_common python - <<'PY'
import sys, glob, numpy as np; sys.path.insert(0, "lunar"); sys.path.insert(0, "code")
import ll_reader as LR
r = LR.Reader("results/smoke_dinoft/bic"); f = np.load(sorted(glob.glob("data/bic/train/ep_*.npz"))[0])["frames"]
r.reset(f[0]); print("game Reader (full ft, loaded) ok", r.step(f[1]).shape)
PY
export DINO_FULL_FT=1
cd $SNAP/code
CR_OBST=1 python -W ignore vlm_finetune.py --arch dino --size 224 --target sincos --loss huber --lr 2e-4 --p_rc 0.5 \
    --p_noise 0.3 --w_grass 3 --n_train_eps 270 --rollouts ../../data/rollouts_obst --labels ../../data/states_truerich_obst.npz \
    --max_steps 20 --out ../../$T/obst | tail -1 | cut -c1-300
ls ../../$T/obst; test -d ../../$T/obst/full && test ! -d ../../$T/obst/adapter
unset DINO_FULL_FT
CR_OBST=1 python - <<'PY'
import numpy as np, encoders as E
e = E.make_encoder("dinostate:../../results/smoke_dinoft/obst")
f = np.load("../../data/rollouts_obst/ep_0000.npz")["frames96"][:4]
print("CarRacing dinostate (full ft, loaded) ok", e.encode_batch(f, None).shape)
PY
echo "$(date) smoke OK"
