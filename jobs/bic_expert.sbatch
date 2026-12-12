#!/bin/bash
# Ball-in-Cup (DMC) stage 1, CPU: simulator-CEM expert with AR(1) noise -> actions/states (no frames).
# 200 training episodes (seeds 4,000,000+) and 30 unseen-colour reader check episodes (4,100,000+).
#SBATCH --job-name=bic_expert
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 GAME=bic_common MUJOCO_GL=disable
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
echo "$(date) node $(hostname)"
T=$(mktemp)
for k in $(seq 0 199); do echo "--acts data/bic/acts_train --seed0 4000000 --seeds $k" >> $T; done
for k in $(seq 0 29); do echo "--acts data/bic/acts_valrc --seed0 4100000 --seeds $k" >> $T; done
cat $T | xargs -P 32 -L 1 sh -c 'python '"$SNAP"'/bic_data.py expert "$@" || echo "FAILED $*"' _
rm -f $T
echo "$(ls data/bic/acts_train | wc -l) train, $(ls data/bic/acts_valrc | wc -l) val episodes"
echo "$(date) finished"
