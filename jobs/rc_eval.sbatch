#!/bin/bash
# Reacher (GAME=rc_common): planner on the simulator state, on the VLM- and CNN-read state (standard + unseen colours),
# and the expert (reference), 30 TEST seeds -> results/reacher/main. PL = planner args incl. --wm.
#SBATCH --job-name=rc_eval
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 GAME=rc_common MUJOCO_GL=egl
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
O=results/reacher/main; mkdir -p $O
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller expert --seeds $k --out $O/expert_s$k.json" >> $T
  echo "--controller planner $PL --seeds $k --out $O/planner_true_s$k.json" >> $T
  for r in vlm cnn; do
    echo "--controller planner $PL --state reader:results/reacher/readers/$r --seeds $k --out $O/planner_${r}_s$k.json" >> $T
    echo "--controller planner $PL --state reader:results/reacher/readers/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P ${PAR:-6} -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py results/reacher/main
echo "$(date) finished"
