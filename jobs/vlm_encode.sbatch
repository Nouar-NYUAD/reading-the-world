#!/bin/bash
# GPU: encode all v2 episodes with the fine-tuned VLM reader and the CNN baseline -> state pools for the planner.
#SBATCH --job-name=cr_vlmenc
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname)"; nvidia-smi -L
python -W ignore "$SNAP/encode_pool.py" --encoder vlmstate:results/vlmft/qwen2b --rollouts data/rollouts_v2 --n_eps 200 \
    --out data/states_vlm_v2.npz
python -W ignore "$SNAP/encode_pool.py" --encoder cnnstate:results/vlmft/cnn --rollouts data/rollouts_v2 --n_eps 200 \
    --out data/states_cnn_v2.npz
echo "$(date) finished"
