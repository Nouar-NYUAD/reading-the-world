#!/bin/bash
# GPU (A100): reader v2 (sin/cos angle targets, Huber loss). ARCH vlm|cnn, SIZE (vlm image side), EPOCHS, LR, NAME.
#SBATCH --job-name=cr_vlmft2
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname) ARCH=$ARCH SIZE=$SIZE EPOCHS=$EPOCHS LR=$LR NAME=$NAME"; nvidia-smi -L
DR="--eval_dr data/rollouts_dr_eval data/states_truerich_dreval.npz"
COMMON="--arch $ARCH --size ${SIZE:-224} --target sincos --loss huber --lr ${LR:-2e-4} --p_rc ${P_RC:-0} --lora_scope ${SCOPE:-all} --w_grass ${W_GRASS:-1} ${EXTRA_SETS} $DR"
[ "$ARCH" = cnn ] && COMMON="$COMMON --batch 256"
python -W ignore "$SNAP/vlm_finetune.py" $COMMON --max_steps 20 --n_train_eps 20 --out results/vlmft/smoke_$NAME
echo "$(date) smoke OK"
python -W ignore "$SNAP/vlm_finetune.py" $COMMON --epochs ${EPOCHS:-4} --out results/vlmft/$NAME
echo "$(date) finished"
