#!/bin/bash
# Pilot step 1 (CPU): collect CarRacing rollouts (frames, 96x96 frames, true states, actions, rewards).
#SBATCH --job-name=cr_collect
#SBATCH --partition=compute
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/tabpfn-carracing
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname)"
python -W ignore "$SNAP/collect.py" --n_episodes ${N_EPS:-200} --T 250 --workers 22 | tail -3
ls data/rollouts/ep_*.npz | wc -l
echo "$(date) collected"
