#!/bin/bash
# CarRacing with obstacles: state reader (11 outputs: rich state + obs_fwd, obs_lat) on data/rollouts_obst (episodes
# 0-269 train, 270-299 validation), unseen-colour check on rollouts_obst_dreval. ARCH vlm|cnn, EPOCHS, NAME.
# Same recipe as the v5 readers (sin/cos angles, Huber, region-wise recolouring p 0.5 incl. the blocks, grass weight 3).
# Optional (random-init DINOv2 sweep only; unset = the recipe above): LR, CLIP (gradient-norm clip), SCHED (onecycle).
#SBATCH --job-name=ob_reader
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
export PYTHONDONTWRITEBYTECODE=1 CR_OBST=1
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname) ARCH=$ARCH EPOCHS=$EPOCHS NAME=$NAME LR=${LR:-2e-4} CLIP=${CLIP:-0} SCHED=${SCHED:-const} random_init=${DINO_RANDOM_INIT:-0} full_ft=${DINO_FULL_FT:-0} frozen=${DINO_FROZEN:-0}"; nvidia-smi -L
COMMON="${REPO:+--repo $REPO} --seed ${SEED:-0} --p_noise ${P_NOISE:-0} --train_frac ${FRAC:-1} --arch $ARCH --size 224 --target sincos --loss huber --lr ${LR:-2e-4} ${CLIP:+--clip $CLIP} ${SCHED:+--sched $SCHED} --p_rc ${P_RC:-0.5} --w_grass 3 --n_train_eps 270
        --rollouts data/rollouts_obst --labels data/states_truerich_obst.npz
        --eval_dr data/rollouts_obst_dreval data/states_truerich_obst_dreval.npz ${EXTRA:+--extra $EXTRA}"
[ "$ARCH" = cnn ] && COMMON="$COMMON --batch 256"
python -W ignore "$SNAP/vlm_finetune.py" $COMMON --max_steps 20 --out results/vlmft/smoke_$NAME
echo "$(date) smoke OK"
python -W ignore "$SNAP/vlm_finetune.py" $COMMON --epochs $EPOCHS --out results/vlmft/$NAME
python - <<PY
import json; m = json.load(open("results/vlmft/$NAME/metrics.json"))
for k in ("val_r2", "dr_r2"): print(k, {n: round(v, 3) for n, v in m[k].items()})
PY
echo "$(date) finished"
