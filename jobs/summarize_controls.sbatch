#!/bin/bash
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/naa9497/carracing/logs/%x_%j.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/$USER/carracing
/scratch/$USER/conda-envs/carracing-vlm/bin/python "${SUMMARY_SOURCE:?}" --kind "${KIND:?}" --out "${SUMMARY_OUTPUT:?}"
