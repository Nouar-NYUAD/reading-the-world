#!/bin/bash
# Training-seed repeat for LunarLander (GAME=ll_common), Reacher (GAME=rc_common) or Ball-in-Cup (GAME=bic_common), seed SEED (1, 2, ...): the same recipe
# as the seed-0 runs with a different training seed for the world model, the VLM and CNN readers; then the planner on
# the simulator state and on both read states, 30 TEST seeds, standard + unseen colours -> results/seeds/<root>/.
# The DAgger students of this seed are separate jobs (lunar_dagger / rc_dagger with TSEED, MAIN_DIR, PL of this WM).
#SBATCH --job-name=seed_ll
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4 MUJOCO_GL=egl
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
S=${SEED:?seed}
if [ "$GAME" = bic_common ]; then
  R=bic; DWM=data/bic/train; WMA=""; DRD=data/bic/train; VAL=data/bic/val_rc; EV=2; EC=10; PLX="--P 15 --lam 3"
elif [ "$GAME" = rc_common ]; then
  R=reacher; DWM=data/reacher/train; WMA=""; DRD=data/reacher/train; VAL=data/reacher/val_rc; EV=4; EC=20; PLX="--P 15 --lam 3"
else
  export GAME=ll_common
  R=lunar; DWM=data/lunar/train,data/lunar/extra; WMA="--hidden 512 --epochs 100"; DRD=data/lunar/train,data/lunar/extra
  VAL=data/lunar/val_rc; EV=2; EC=8; PLX="--P 15 --lam 10"
fi
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; cp code/*.py "$SNAP"/
WM=results/$R/wm_seed$S.pt; RD=results/$R/readers; O=results/seeds/$R; mkdir -p $O
echo "$(date) node $(hostname) game $GAME seed $S"
[ -f $WM ] || OMP_NUM_THREADS=8 python "$SNAP/ll_plan.py" train_wm --data $DWM $WMA --seed $S --out $WM
COMMON="--data $DRD --val_rc $VAL --nf 3 --gap 2 --p_rc 0.5 --seed $S"
[ -f $RD/vlm_seed$S/metrics.json ] || python "$SNAP/ll_reader.py" --arch vlm $COMMON --epochs $EV --out $RD/vlm_seed$S
[ -f $RD/cnn_seed$S/metrics.json ] || python "$SNAP/ll_reader.py" --arch cnn $COMMON --epochs $EC --out $RD/cnn_seed$S
echo "$(date) world model and readers done"
PL="--wm $WM $PLX"
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller planner $PL --seeds $k --out $O/planner_true_seed${S}_s$k.json" >> $T
  for r in vlm cnn; do
    echo "--controller planner $PL --state reader:$RD/${r}_seed$S --seeds $k --out $O/planner_${r}_seed${S}_s$k.json" >> $T
    echo "--controller planner $PL --state reader:$RD/${r}_seed$S --recolour --seeds $k --out $O/planner_${r}_seed${S}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P ${PAR:-6} -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _
rm -f $T
echo "$(date) finished: $(ls $O/*seed${S}_*s*.json | wc -l) result files"
