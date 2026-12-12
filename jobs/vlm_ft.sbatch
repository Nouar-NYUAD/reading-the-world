#!/bin/bash
# GPU (A100): smoke test (20 steps) then full fine-tuning of the VLM state reader, then the CNN baseline (same labels).
#SBATCH --job-name=cr_vlmft
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname)"; nvidia-smi -L
DR="--eval_dr data/rollouts_dr_eval data/states_truerich_dreval.npz"
python -W ignore "$SNAP/vlm_finetune.py" --arch vlm --max_steps 20 --n_train_eps 20 --out results/vlmft/smoke $DR
echo "$(date) smoke OK"
python -W ignore "$SNAP/vlm_finetune.py" --arch vlm --epochs ${EPOCHS:-3} --out results/vlmft/qwen2b $DR
echo "$(date) vlm done"
python -W ignore "$SNAP/vlm_finetune.py" --arch cnn --epochs 30 --batch 256 --out results/vlmft/cnn $DR
echo "$(date) finished"
