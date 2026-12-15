#!/bin/bash
# Two-dimensional tasks run on CPU; override partition/GRES for MuJoCo rendering.
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/naa9497/carracing/logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
set -u
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl
cd /scratch/$USER/carracing
python "${SOURCE:?}/dreamer/probe_data.py" --game "${CONTROL_GAME:?}" --out "results/dreamer_latent_probes/data/$CONTROL_GAME"
