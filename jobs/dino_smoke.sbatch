#!/bin/bash
# DINOv2 readers: download facebook/dinov2-base into the HF cache (once), then smoke-test every new code path:
# game reader training (LunarLander 3-frame panel, Reacher), its test-time loader (ll_reader.Reader), the CarRacing
# reader training (vlm_finetune --arch dino) and its loader (encoders 'dinostate:').
#SBATCH --job-name=dino_smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy MUJOCO_GL=egl OMP_NUM_THREADS=4
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; mkdir -p $SNAP/code; cp code/*.py $SNAP/code/
python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("facebook/dinov2-base", allow_patterns=["*.json", "*.safetensors", "*.txt"]))
PY
export HF_HUB_OFFLINE=1
T=results/smoke_dino; rm -rf $T; mkdir -p $T
GAME=ll_common python $SNAP/ll_reader.py --arch dino --data data/lunar/train --val_rc data/lunar/val_rc --nf 3 --gap 2 \
    --p_rc 0.5 --max_steps 5 --out $T/lunar | tail -2
GAME=rc_common python $SNAP/ll_reader.py --arch dino --data data/reacher/train --val_rc data/reacher/val_rc --nf 3 --gap 2 \
    --p_rc 0.5 --max_steps 5 --out $T/reacher | tail -2
GAME=ll_common python - <<'PY'
import sys, numpy as np; sys.path.insert(0, "lunar"); sys.path.insert(0, "code")
import ll_reader as LR
r = LR.Reader("results/smoke_dino/lunar"); f = np.load(sorted(__import__("glob").glob("data/lunar/train/ep_*.npz"))[0])["frames"]
r.reset(f[0]); print("game Reader ok", r.step(f[1]).shape)
PY
cd $SNAP/code
CR_OBST=1 python -W ignore vlm_finetune.py --arch dino --size 224 --target sincos --loss huber --lr 2e-4 --p_rc 0.5 \
    --p_noise 0.3 --w_grass 3 --n_train_eps 270 --rollouts ../../data/rollouts_obst --labels ../../data/states_truerich_obst.npz \
    --max_steps 20 --out ../../$T/obst | tail -1 | cut -c1-300
CR_OBST=1 python - <<'PY'
import numpy as np, encoders as E
e = E.make_encoder("dinostate:../../results/smoke_dino/obst")
f = np.load("../../data/rollouts_obst/ep_0000.npz")["frames96"][:4]
print("CarRacing dinostate ok", e.encode_batch(f, None).shape)
PY
echo "$(date) smoke OK"
