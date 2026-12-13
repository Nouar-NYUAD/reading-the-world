#!/bin/bash
# GPU batch (one A100): run every line of $TASKS as its own process, $NPAR at a time, on one node.
# Each line is a python command line relative to code/. Per-task logs: logs/<job>_task<k>.out.
# Usage: sbatch --export=ALL,TASKS=jobs/tasks_cpu1.txt,NPAR=16 jobs/cpu_batch.sbatch
#SBATCH --job-name=cr_gpubatch
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1   # scratch file-count quota: no .pyc caches
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/${CENV:-carracing-vlm}
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=${NTHR:-2} MKL_NUM_THREADS=${NTHR:-2} OPENBLAS_NUM_THREADS=${NTHR:-2} SDL_VIDEODRIVER=dummy
cd /scratch/$USER/carracing
mkdir -p results/runs
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname), $(wc -l < "$TASKS") tasks, ${NPAR:-6} in parallel"
run_one(){ k=$1; shift; out=logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_task$k.out
  if python -W ignore "$SNAP"/$* > "$out" 2>&1; then echo "task $k OK: $(grep -c '^seed ' "$out") episodes"
  else echo "task $k FAILED (see $out): $(tail -1 "$out" | cut -c1-200)"; fi; }
export -f run_one; export SNAP SLURM_JOB_NAME SLURM_JOB_ID
nl -ba -w1 -s' ' "$TASKS" | xargs -P "${NPAR:-6}" -L 1 bash -c 'run_one "$@"' _
echo "$(date) finished"
