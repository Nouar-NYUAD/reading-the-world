#!/bin/bash
# Source is an immutable snapshot supplied at submission; three seeds per condition.
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/naa9497/carracing/logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
set -u
export PYTHONDONTWRITEBYTECODE=1 TORCH_HOME=/scratch/$USER/.cache/torch
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONWARNINGS=ignore
cd /scratch/$USER/carracing
PY=/scratch/$USER/conda-envs/carracing-vlm/bin/python
SOURCE=${SOURCE:?immutable source snapshot required}
if [ "${SMOKE:-0}" = 1 ]; then
  "$PY" "$SOURCE/code/resnet_integration.py"
else
  "$PY" "$SOURCE/code/resnet_controls.py" --game "${CONTROL_GAME:?}" --initialization "${INITIALIZATION:?}"
fi
