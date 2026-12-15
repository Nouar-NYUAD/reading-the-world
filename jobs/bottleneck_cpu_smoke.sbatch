#!/bin/bash
# CPU functional check while GPU resources are queued. Full experiments use A100.
#SBATCH --job-name=rtw_ab_cpu_smoke
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false MUJOCO_GL=egl SDL_VIDEODRIVER=dummy
export PYTHONDONTWRITEBYTECODE=1
cd /scratch/$USER/carracing
pids=()
for game in obst lunar reacher bic; do
  /scratch/$USER/conda-envs/carracing-vlm/bin/python "$SOURCE/code/bottleneck_ablation.py" \
    --game "$game" --device cpu --smoke --out "results/revision20261215/cpu_smoke_v2/$game" \
    > "logs/cpu_smoke_${game}_${SLURM_JOB_ID}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
