#!/bin/bash
# Frozen Dreamer state probes; existing three-seed checkpoints only.
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/naa9497/carracing/logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
set -u
export PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy MUJOCO_GL=egl
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /scratch/$USER/carracing
SOURCE=${SOURCE:?};G=${CONTROL_GAME:?}
CPY=/scratch/$USER/conda-envs/carracing-vlm/bin/python
JPY=/scratch/$USER/conda-envs/dreamerv3/bin/python
if [ "${STAGE:?}" = data ]; then
  "$CPY" "$SOURCE/dreamer/probe_data.py" --game "$G" --out "results/dreamer_latent_probes/data/$G"
elif [ "$STAGE" = smoke ]; then
  for G in obst lunar reacher bic; do
    D=results/dreamer_latent_probes/integration_v2/data/$G
    O=results/dreamer_latent_probes/integration_v2/probes/$G
    "$CPY" "$SOURCE/dreamer/probe_data.py" --smoke --game "$G" --out "$D"
    "$JPY" "$SOURCE/dreamer/extract_probes.py" --smoke --game "$G" --seed 0 --aug 0 --data "$D" --out "$O" --source /scratch/$USER/dreamerv3
    "$CPY" "$SOURCE/dreamer/fit_probes.py" --directory "$O"
  done
else
  for S in 0 1 2; do
    O=results/dreamer_latent_probes/$G/aug${AUG:?}/seed$S
    "$JPY" "$SOURCE/dreamer/extract_probes.py" --game "$G" --seed "$S" --aug "$AUG" --data "results/dreamer_latent_probes/data/$G" --out "$O" --source /scratch/$USER/dreamerv3
    "$CPY" "$SOURCE/dreamer/fit_probes.py" --directory "$O"
  done
fi
