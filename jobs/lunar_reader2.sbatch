#!/bin/bash
# LunarLander reader v2: 3 frames (t-4, t-2, t decisions) side by side, train + extra data (1000 episodes; validation =
# last 30 episodes of data/lunar/train), then the planner (WM v2, P15, lam 10) on the new read state, 12 TUNING seeds.
# ARCH vlm|cnn, EPOCHS, NAME.
#SBATCH --job-name=ll_rd2
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
COMMON="--arch $ARCH --data data/lunar/train,data/lunar/extra --val_rc data/lunar/val_rc --nf 3 --gap 2 --p_rc 0.5"
python "$SNAP/ll_reader.py" $COMMON --max_steps 5 --out results/lunar/readers/smoke_$NAME
echo "$(date) smoke OK"
python "$SNAP/ll_reader.py" $COMMON --epochs $EPOCHS --out results/lunar/readers/$NAME
PL="--wm results/lunar/wm_mlp_v2.pt --P 15 --lam 10"; O=results/lunar/diag; mkdir -p $O
seq 0 11 | xargs -P 6 -I{} sh -c "python $SNAP/ll_plan.py drive --controller planner $PL --state reader:results/lunar/readers/$NAME --seed0 1000100 --seeds {} --out $O/${NAME}_s{}.json | grep -E '^seed|Error'" || true
python - <<PY
import json, glob, numpy as np
e = [x for f in glob.glob("results/lunar/diag/${NAME}_s*.json") for x in json.load(open(f))["episodes"]]
print("planner on $NAME, tuning seeds: return %.1f landed %.2f n=%d" % (np.mean([x["ret"] for x in e]), np.mean([x["landed"] for x in e]), len(e)))
PY
echo "$(date) finished"
