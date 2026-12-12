#!/bin/bash
# LunarLander reader training (GPU): ARCH=vlm|cnn, NAME, EPOCHS, LR, P_RC (default 0.5), SCOPE (all|text).
#SBATCH --job-name=ll_reader
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
python lunar/ll_reader.py --arch ${ARCH:-vlm} --data data/lunar/train --val_rc data/lunar/val_rc --epochs ${EPOCHS:-3} \
    --lr ${LR:-2e-4} --p_rc ${P_RC:-0.5} --lora_scope ${SCOPE:-all} --out results/lunar/readers/${NAME:-vlm}
echo "$(date) finished"
