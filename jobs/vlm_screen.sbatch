#!/bin/bash
# VLM screening: frozen encoders as state extractors on 500 frames (250 consecutive pairs) of the pilot data.
# Needs data/rollouts (frames96 + states) and models/vae.pt from the pilot job.
#SBATCH --job-name=cr_vlmscreen
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname)"; nvidia-smi -L
python -W ignore "$SNAP/vlm_screen.py" --n_pairs ${N_PAIRS:-250} --out ${OUT:-results/vlm_screen} --rollouts ${ROLLOUTS:-data/rollouts} ${HIRES:+--hires} ${ENCODERS:+--encoders $ENCODERS}
echo "$(date) finished"
