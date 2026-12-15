#!/bin/bash
# Immutable SOURCE snapshot; fresh outputs under results/revision20261215.
# TASK=validation GAME_NAME=<obst|lunar|reacher|bic>, or TASK=lunar-replay.
#SBATCH --job-name=rtw_revision
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONWARNINGS=ignore
cd /scratch/$USER/carracing
echo "$(date -Is) task $TASK source $SOURCE node $(hostname)"
if [ "$TASK" = lunar-replay ]; then
  python "$SOURCE/code/revision_evaluations.py" lunar-replay --workers 3
elif [ "$TASK" = validation ]; then
  pids=()
  for seed in 0 1 2; do
    python "$SOURCE/code/revision_evaluations.py" validation --game "$GAME_NAME" --seed "$seed" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  [ "$status" = 0 ]
else
  echo "Unknown TASK=$TASK" >&2; exit 2
fi
echo "$(date -Is) completed"
