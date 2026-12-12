#!/bin/bash
# World-model "what if" test on CarRacing with obstacles (code/cf_wm_obst.py), MLP world models of seeds 0, 1, 2
# trained on episodes 0..269, tested on 270..299 -> results/counterfactual/obst_wm_seed<S>.json
#SBATCH --job-name=cf_wm_obst
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
export CR_OBST=1 CR_DEVICE=cpu SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
for S in 0 1 2; do
  OMP_NUM_THREADS=8 python $SNAP/cf_wm_obst.py --wm_seed $S --workers 30 --out results/counterfactual/obst_wm_seed$S.json
done
echo "$(date) finished"
