#!/bin/bash
# LunarLander offline data: 250 training episodes (seeds 4,000,000+) and 30 recoloured validation episodes
# (seeds 5,000,000+), then the MLP world model on the simulator states of the training episodes.
#SBATCH --job-name=ll_collect
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
seq 0 249 | xargs -P 30 -I{} python lunar/ll_collect.py --out data/lunar/train --seeds {} | grep -c "^ep " || true
seq 0 29 | xargs -P 30 -I{} python lunar/ll_collect.py --out data/lunar/val_rc --seed0 5000000 --recolour --seeds {} | grep -c "^ep " || true
ls data/lunar/train | wc -l; ls data/lunar/val_rc | wc -l
OMP_NUM_THREADS=16 python lunar/ll_plan.py train_wm --data data/lunar/train --out results/lunar/wm_mlp.pt --epochs 60
echo "$(date) finished"
