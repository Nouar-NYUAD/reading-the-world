#!/bin/bash
# GPU: encode the v2 pool (200 episodes) with one encoder. ENC, OUT.
#SBATCH --job-name=cr_enc1
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname) ENC=$ENC OUT=$OUT"
python -W ignore "$SNAP/encode_pool.py" --encoder "$ENC" --rollouts data/rollouts_v2 --n_eps 200 --out "$OUT"
echo "$(date) finished"
