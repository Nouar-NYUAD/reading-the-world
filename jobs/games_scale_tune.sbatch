#!/bin/bash
# Data-size runs, planner re-tuned per data size (GAME; settings in jobs/games_env.sh): the data-support penalty lam was
# tuned on the full data, and its scale (relative to the pool's nearest-neighbour distance) changes with the pool size,
# so each results/<R>/scale/n<N>[_seed<S>] run gets lam chosen from {0, 1, 3, 10, 30} on the 12 TUNING seeds with the
# simulator state (its own world model), then the 30 TEST seeds on the simulator state and both read states, std + rc.
# -> results/<R>/scale/<run>/tuned/{tune,main}, lam.txt
#SBATCH --job-name=games_scale_tune
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
P=$(echo $PL0 | grep -o -- "--P [0-9]*")
# the full-data point, re-tuned the same way (links to the main world model and readers)
F=results/$R/scale/nfull; mkdir -p $F
ln -sfn $(pwd)/$WM0 $F/wm_mlp.pt; ln -sfn $(pwd)/results/$R/readers/$VLM $F/vlm; ln -sfn $(pwd)/results/$R/readers/$CNN $F/cnn
for S in 1 2; do                                         # the full-data point of training seeds 1 and 2 (main seed models)
  F=results/$R/scale/nfull_seed$S; mkdir -p $F
  ln -sfn $(pwd)/results/$R/wm_seed$S.pt $F/wm_mlp.pt
  ln -sfn $(pwd)/results/$R/readers/${VLM%2}_seed$S $F/vlm; ln -sfn $(pwd)/results/$R/readers/${CNN%2}_seed$S $F/cnn
done
for D in results/$R/scale/n*; do
  [ -f $D/wm_mlp.pt ] && [ -f $D/vlm/head.pt ] && [ -f $D/cnn/cnn.pt ] || continue
  T=$D/tuned; mkdir -p $T/tune $T/main
  [ -f $T/main/done ] && continue
  echo "$(date) $D"
  L=$(mktemp)
  for lam in 0 1 3 10 30; do for k in $(seq 0 11); do
    [ -f $T/tune/true_lam${lam}_s$k.json ] || echo "--controller planner --wm $D/wm_mlp.pt $P --lam $lam --seed0 1000100 --seeds $k --out $T/tune/true_lam${lam}_s$k.json" >> $L
  done; done
  cat $L | xargs -P 30 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _
  rm -f $L
  LAM=$(python - "$T" <<'PY'
import glob, json, sys, numpy as np
T = sys.argv[1]
m = {lam: np.mean([e["ret"] for f in glob.glob(f"{T}/tune/true_lam{lam}_s*.json") for e in json.load(open(f))["episodes"]])
     for lam in (0, 1, 3, 10, 30)}
print(max(m, key=m.get)); print(m, file=sys.stderr)
PY
)
  echo $LAM > $T/lam.txt; echo "  chosen lam $LAM"
  L=$(mktemp)
  for k in $(seq 0 29); do
    echo "--controller planner --wm $D/wm_mlp.pt $P --lam $LAM --seeds $k --out $T/main/planner_true_s$k.json" >> $L
    for r in vlm cnn; do
      echo "--controller planner --wm $D/wm_mlp.pt $P --lam $LAM --state reader:$D/$r --seeds $k --out $T/main/planner_${r}_s$k.json" >> $L
      echo "--controller planner --wm $D/wm_mlp.pt $P --lam $LAM --state reader:$D/$r --recolour --seeds $k --out $T/main/planner_${r}_rc_s$k.json" >> $L
    done
  done
  cat $L | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
  rm -f $L; touch $T/main/done
  python lunar/summ.py $T/main
done
echo "$(date) finished"
