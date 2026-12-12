#!/bin/bash
# Does the VLM prior itself give robustness to new colours? (GAME; settings in jobs/games_env.sh; SEED 0-2): VLM and
# CNN readers trained exactly as the main ones but WITHOUT the recolouring augmentation (--p_rc 0), then the main
# planner (world model of that seed) on the 30 TEST seeds, training and unseen colours. The readers' own R^2 on the
# recoloured held-out episodes is in their metrics.json (rc_r2). -> results/<R>/readers/{vlm,cnn}_norc[_seed<S>],
# results/<R>/norc/planner_{vlm,cnn}_norc[_seed<S>][_rc]_s<k>.json
#SBATCH --job-name=games_norc
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
S=${SEED:-0}; SX=$([ $S = 0 ] || echo _seed$S)
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
case $GAME in ll_common) EV=2; EC=8;; rc_common) EV=4; EC=20;; bic_common) EV=2; EC=10;; esac
WM=$([ $S = 0 ] && echo $WM0 || echo results/$R/wm_seed$S.pt)
COMMON="--data $RDATA --val_rc $VAL --nf 3 --gap 2 --p_rc 0 --seed $S"
RD=results/$R/readers; O=results/$R/norc; mkdir -p $O
[ -f $RD/vlm_norc$SX/metrics.json ] || python $SNAP/ll_reader.py --arch vlm $COMMON --epochs $EV --out $RD/vlm_norc$SX
[ -f $RD/cnn_norc$SX/metrics.json ] || python $SNAP/ll_reader.py --arch cnn $COMMON --epochs $EC --out $RD/cnn_norc$SX
T=$(mktemp)
add(){ o=${@: -1}; grep -q '"ret"' "$o" 2>/dev/null || echo "$*" >> $T; }
for k in $(seq 0 29); do for r in vlm_norc$SX cnn_norc$SX; do
  add --controller planner --wm $WM $PL0 --state reader:$RD/$r --seeds $k --out $O/planner_${r}_s$k.json
  add --controller planner --wm $WM $PL0 --state reader:$RD/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json
done; done
[ -s $T ] && cat $T | xargs -P 6 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
