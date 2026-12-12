#!/bin/bash
# Fix for what-if from pixels (GAME; settings in jobs/games_env.sh): readers trained with moved-scene augmentation.
# (1) moved scenes from TRAINING episodes (the first episodes of the reader's training directory, never the held-out
#     ones): cf_reader.py collect (an object moved in every frame of the stack, velocities unchanged; true state from
#     the simulator); (2) VLM and CNN readers as the main ones (same data, epochs, recolouring, seed 0) + 25% of every
#     batch from (1); (3) the reader what-if test and the whole-method what-if on the held-out scenes, old vs new
#     readers; (4) the main planner on the new readers, 30 TEST seeds, std + recoloured (no loss of driving skill?).
# -> results/<R>/readers/{VLM,CNN}_cfaug, results/counterfactual/{reader,pipe}_<R>_cfaug_scores.json, results/<R>/cfaug/
#SBATCH --job-name=games_cfaug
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
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
case $GAME in ll_common) EV=2; EC=8; NSRC=200;; rc_common) EV=4; EC=20; NSRC=200;; bic_common) EV=2; EC=10; NSRC=170;; esac
FIRST=${RDATA%%,*}; S=data/$R/cfaug_src; mkdir -p $S
i=0; for f in $(ls $FIRST/ep_[0-9][0-9][0-9][0-9].npz | head -$NSRC); do ln -sfn $(pwd)/$f $S/$(printf ep_%04d.npz $i); i=$((i+1)); done
A=results/$R/cfaug_pairs.npz
[ -f $A ] || python $SNAP/cf_reader.py collect --data $S --per_ep 10 --out $A
COMMON="--data $RDATA --val_rc $VAL --nf 3 --gap 2 --p_rc 0.5 --aug $A --aug_frac 0.25"
NV=${VLM}_cfaug; NC=${CNN}_cfaug
[ -f results/$R/readers/$NV/metrics.json ] || { python $SNAP/ll_reader.py --arch vlm $COMMON --max_steps 5 --out results/$R/readers/smoke_cfaug && echo smoke OK;
                                                 python $SNAP/ll_reader.py --arch vlm $COMMON --epochs $EV --out results/$R/readers/$NV; }
[ -f results/$R/readers/$NC/metrics.json ] || python $SNAP/ll_reader.py --arch cnn $COMMON --epochs $EC --out results/$R/readers/$NC
C=results/counterfactual
python $SNAP/cf_reader.py score --pairs $C/reader_$R.npz --readers $VLM $NV $CNN $NC --out $C/reader_${R}_cfaug_scores.json | grep -v -i warn | tail -20
python $SNAP/cf_pipeline.py score --pairs $C/pipe_$R.npz --wm $WM0 --readers $VLM $NV $CNN $NC --out $C/pipe_${R}_cfaug_scores.json | grep -v -i warn | grep -E "all|faster"
O=results/$R/cfaug; mkdir -p $O
T=$(mktemp)
for k in $(seq 0 29); do for r in $NV $NC; do
  echo "--controller planner --wm $WM0 $PL0 --state reader:results/$R/readers/$r --seeds $k --out $O/planner_${r}_s$k.json" >> $T
  echo "--controller planner --wm $WM0 $PL0 --state reader:results/$R/readers/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
done; done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
