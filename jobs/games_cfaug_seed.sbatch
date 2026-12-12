#!/bin/bash
# Moved-scene readers for training seeds 1, 2 (GAME; settings in jobs/games_env.sh; SEED): exactly as games_cfaug.sbatch
# (seed 0) but with --seed SEED and the same moved-scene pairs (results/<R>/cfaug_pairs.npz, from training episodes).
# (1) VLM and CNN readers as that seed's main readers (+ 25% of every batch from the moved scenes); (2) the reader
# what-if and the whole-method what-if (world model WM0, as cf_all_seeds) on the held-out scenes, this seed's usual vs.
# moved-scene readers; (3) the planner with the first settings and this seed's world model on the new readers, 30 TEST
# seeds, training + unseen colours (the same controller as the planner0 rows of seed SEED).
# -> results/<R>/readers/{vlm,cnn}_cfaug_seed<S>, results/counterfactual/{reader,pipe}_<R>_cfaug_seed<S>_scores.json,
#    results/<R>/cfaug/planner_{vlm,cnn}_cfaug_seed<S>[_rc]_s<k>.json
#SBATCH --job-name=games_cfaug_seed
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
S=${SEED:?seed 1 or 2}
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
case $GAME in ll_common) EV=2; EC=8;; rc_common) EV=4; EC=20;; bic_common) EV=2; EC=10;; esac
A=results/$R/cfaug_pairs.npz; WM=results/$R/wm_seed$S.pt; RD=results/$R/readers
RV=${VLM%2}_seed$S; RC=${CNN%2}_seed$S                 # this seed's usual readers (lunar: vlm2 -> vlm_seed<S>)
NV=vlm_cfaug_seed$S; NC=cnn_cfaug_seed$S
for x in $A $WM $RD/$RV/metrics.json $RD/$RC/metrics.json; do [ -f $x ] || { echo "missing $x"; exit 1; }; done
echo "$(date) node $(hostname) game $GAME seed $S"
COMMON="--data $RDATA --val_rc $VAL --nf 3 --gap 2 --p_rc 0.5 --aug $A --aug_frac 0.25 --seed $S"
[ -f $RD/$NV/metrics.json ] || python $SNAP/ll_reader.py --arch vlm $COMMON --epochs $EV --out $RD/$NV
[ -f $RD/$NC/metrics.json ] || python $SNAP/ll_reader.py --arch cnn $COMMON --epochs $EC --out $RD/$NC
C=results/counterfactual
python $SNAP/cf_reader.py score --pairs $C/reader_$R.npz --readers $RV $NV $RC $NC --out $C/reader_${R}_cfaug_seed${S}_scores.json | grep -v -i warn | tail -20
python $SNAP/cf_pipeline.py score --pairs $C/pipe_$R.npz --wm $WM0 --readers $RV $NV $RC $NC --out $C/pipe_${R}_cfaug_seed${S}_scores.json | grep -v -i warn | grep -E "all|faster"
O=results/$R/cfaug; mkdir -p $O
T=$(mktemp)
add(){ o=${@: -1}; grep -q '"ret"' "$o" 2>/dev/null || echo "$*" >> $T; }
for k in $(seq 0 29); do for r in $NV $NC; do
  add --controller planner --wm $WM $PL0 --state reader:$RD/$r --seeds $k --out $O/planner_${r}_s$k.json
  add --controller planner --wm $WM $PL0 --state reader:$RD/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json
done; done
[ -s $T ] && cat $T | xargs -P 6 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
