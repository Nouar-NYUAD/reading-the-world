#!/bin/bash
# SOURCE is an immutable code snapshot; GAME_NAME selects one task.
# SMOKE=1 tests collection, feature capture, both heads, and both colourings.
#SBATCH --job-name=rtw_bottleneck
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONWARNINGS=ignore
unset DINO_RANDOM_INIT DINO_FULL_FT DINO_FROZEN || true
cd /scratch/$USER/carracing
echo "$(date -Is) source $SOURCE game ${GAME_NAME:-smoke} smoke ${SMOKE:-0} node $(hostname)"
if [ "${SMOKE:-0}" = 1 ]; then
  for game in reacher bic lunar obst; do
    python "$SOURCE/code/bottleneck_ablation.py" --game "$game" --smoke \
      --out "results/revision20261215/bottleneck_smoke/$game"
  done
else
  pids=()
  for seed in 0 1 2; do
    python "$SOURCE/code/bottleneck_ablation.py" --game "$GAME_NAME" --seed "$seed" \
      --out "results/revision20261215/bottleneck/$GAME_NAME/seed$seed" \
      > "logs/bottleneck_${GAME_NAME}_seed${seed}_${SLURM_JOB_ID}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  [ "$status" = 0 ]
fi
echo "$(date -Is) completed"
