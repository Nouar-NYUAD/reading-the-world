#!/bin/bash
# Gemma 4 E2B as the reader backbone on LunarLander / Reacher / Ball-in-Cup (GAME), training seed SEED: the same recipe
# as the Qwen3-VL reader of that seed (data, frames, epochs, recolour augmentation, world model, planner settings), then
# the planner on the Gemma-read state, 30 TEST seeds, standard + unseen colours -> results/seeds/<root>/planner_gemma_seed<S>[_rc].
# The DAgger student is a separate job (lunar_dagger / rc_dagger / bic_dagger with STATE=reader:<root>/readers/gemma_seed<S>).
#SBATCH --job-name=gm_game
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
S=${SEED:?seed}
case "$GAME" in
  ll_common)  R=lunar;   DRD=data/lunar/train,data/lunar/extra; VAL=data/lunar/val_rc; EV=2; PLX="--P 15 --lam 10"
              WM=$([ $S = 0 ] && echo results/lunar/wm_mlp_v2.pt || echo results/lunar/wm_seed$S.pt);;
  rc_common)  R=reacher; DRD=data/reacher/train; VAL=data/reacher/val_rc; EV=4; PLX="--P 15 --lam 3"
              WM=$([ $S = 0 ] && echo results/reacher/wm_mlp.pt || echo results/reacher/wm_seed$S.pt);;
  bic_common) R=bic;     DRD=data/bic/train; VAL=data/bic/val_rc; EV=2; PLX="--P 15 --lam 3"
              WM=$([ $S = 0 ] && echo results/bic/wm_mlp.pt || echo results/bic/wm_seed$S.pt);;
  *) echo "GAME?"; exit 1;;
esac
export GAME
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; cp code/*.py "$SNAP"/
RD=results/$R/readers/gemma_seed$S; O=results/seeds/$R; mkdir -p $O
echo "$(date) node $(hostname) game $GAME seed $S wm $WM"
# batch 8 (not 32): Gemma on 3-frame panels runs out of the A100's 80 GB at 32 (the first runs failed so)
COMMON="--repo google/gemma-4-E2B-it --arch vlm --data $DRD --val_rc $VAL --nf 3 --gap 2 --p_rc 0.5 --seed $S --batch ${BATCH:-8}"
if [ ! -f $RD/metrics.json ]; then
  python "$SNAP/ll_reader.py" $COMMON --max_steps 5 --out results/$R/readers/smoke_gemma_seed$S
  echo "$(date) smoke OK"
  python "$SNAP/ll_reader.py" $COMMON --epochs $EV --out $RD
fi
echo "$(date) reader done"
PL="--wm $WM $PLX"
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller planner $PL --state reader:$RD --seeds $k --out $O/planner_gemma_seed${S}_s$k.json" >> $T
  echo "--controller planner $PL --state reader:$RD --recolour --seeds $k --out $O/planner_gemma_seed${S}_rc_s$k.json" >> $T
done
cat $T | xargs -P ${PAR:-4} -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _
rm -f $T
echo "$(date) finished: $(ls $O/planner_gemma_seed${S}_*s*.json | wc -l) result files"
