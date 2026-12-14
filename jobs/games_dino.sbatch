#!/bin/bash
# DINOv2 reader (pretrained vision-only encoder, same recipe as the VLM readers) for one game (GAME; settings in
# jobs/games_env.sh) and training seed SEED: (1) the reader exactly as the main VLM reader (frames t-4, t-2, t side by
# side, recolouring p 0.5, same epochs / batch / lr / loss) with --arch dino; (2) the planner with the first settings
# and this seed's world model on the 30 TEST seeds, training and unseen colours (the backbone comparison's controller);
# (3) the reader what-if and the whole-method what-if (world model WM0, as cf_all_seeds) with this reader.
# -> results/<R>/readers/dino[_seed<S>], results/<R>/dino/planner_dino[_seed<S>][_rc]_s<k>.json,
#    results/counterfactual/{reader,pipe}_<R>_dino_seed<S>_scores.json
# Optional (random-init DINOv2 sweep only; unset = the recipe above): LR, CLIP (gradient-norm clip), EPOCHS (instead
# of the game's default), READER_ONLY=1 (train and score the reader only: no what-if, no planner).
#SBATCH --job-name=games_dino
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
S=${SEED:-0}; SX=$([ $S = 0 ] || echo _seed$S)
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
case $GAME in ll_common) EV=2;; rc_common) EV=4;; bic_common) EV=2;; esac
EV=${EPOCHS:-$EV}
WM=$([ $S = 0 ] && echo $WM0 || echo results/$R/wm_seed$S.pt)
DN=${DNAME:-dino}; export DINO_INIT_SEED=$S   # DNAME=dinorand with DINO_RANDOM_INIT=1: the random-init control
RD=results/$R/readers; N=$DN$SX; O=results/$R/$DN; mkdir -p $O
echo "$(date) node $(hostname) game $GAME seed $S name ${DNAME:-dino} random_init ${DINO_RANDOM_INIT:-0} full_ft ${DINO_FULL_FT:-0} frozen ${DINO_FROZEN:-0} epochs $EV lr ${LR:-2e-4} clip ${CLIP:-0}"
[ -f $RD/$N/metrics.json ] || python $SNAP/ll_reader.py --arch dino --data $RDATA --val_rc $VAL --nf 3 --gap 2 --p_rc 0.5 \
    --seed $S --epochs $EV ${LR:+--lr $LR} ${CLIP:+--clip $CLIP} --out $RD/$N
if [ "${READER_ONLY:-0}" = 1 ]; then cat $RD/$N/metrics.json; echo; echo "$(date) finished (reader only)"; exit 0; fi
C=results/counterfactual
python $SNAP/cf_reader.py score --pairs $C/reader_$R.npz --readers $N --out $C/reader_${R}_${DN}_seed${S}_scores.json | grep -v -i warn | tail -8
python $SNAP/cf_pipeline.py score --pairs $C/pipe_$R.npz --wm $WM0 --readers $N --out $C/pipe_${R}_${DN}_seed${S}_scores.json | grep -v -i warn | grep -E "all|faster"
T=$(mktemp)
add(){ o=${@: -1}; grep -q '"ret"' "$o" 2>/dev/null || echo "$*" >> $T; }
for k in $(seq 0 29); do
  add --controller planner --wm $WM $PL0 --state reader:$RD/$N --seeds $k --out $O/planner_${N}_s$k.json
  add --controller planner --wm $WM $PL0 --state reader:$RD/$N --recolour --seeds $k --out $O/planner_${N}_rc_s$k.json
done
[ -s $T ] && cat $T | xargs -P 6 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
