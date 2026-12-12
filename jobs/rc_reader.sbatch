#!/bin/bash
# Reacher (GAME=rc_common) reader: 3 frames (t-4, t-2, t decisions), data/reacher/train (last 30 episodes = validation),
# then the planner (results/reacher/wm_mlp.pt, $PL) on the new read state, 12 TUNING seeds. ARCH, EPOCHS, NAME, PL.
#SBATCH --job-name=rc_rd
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 GAME=rc_common MUJOCO_GL=egl
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
COMMON="--arch $ARCH --data data/reacher/train --val_rc data/reacher/val_rc --nf 3 --gap 2 --p_rc 0.5"
python "$SNAP/ll_reader.py" $COMMON --max_steps 5 --out results/reacher/readers/smoke_$NAME
echo "$(date) smoke OK"
python "$SNAP/ll_reader.py" $COMMON --epochs $EPOCHS --out results/reacher/readers/$NAME
O=results/reacher/tune; mkdir -p $O
seq 0 11 | xargs -P 6 -I{} sh -c "python $SNAP/ll_plan.py drive --controller planner $PL --state reader:results/reacher/readers/$NAME --seed0 1000100 --seeds {} --out $O/${NAME}_s{}.json | grep -E '^seed|Error'" || true
python - <<PY
import json, glob, numpy as np
e = [x for f in glob.glob("results/reacher/tune/${NAME}_s*.json") for x in json.load(open(f))["episodes"]]
print("planner on $NAME, tuning seeds: return %.1f landed %.2f n=%d" % (np.mean([x["ret"] for x in e]), np.mean([x["landed"] for x in e]), len(e)))
PY
echo "$(date) finished"
