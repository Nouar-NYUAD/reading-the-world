#!/bin/bash
# CarRacing with obstacles: moved-scene training data (blocks mirrored to the other side of the road) on the 270
# training tracks, for the readers trained with moved scenes (code/obst_moved.py).
# -> data/rollouts_obst_moved/, data/states_obst_moved.npz
#SBATCH --job-name=obst_moved_collect
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=30
#SBATCH --mem=480G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export CR_OBST=1 SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
[ -f data/states_obst_moved.npz ] || python "$SNAP/obst_moved.py" --tracks 0-269 --n_frames 24000 --workers 30 \
    --out data/rollouts_obst_moved --labels data/states_obst_moved.npz
echo "$(date) finished"
