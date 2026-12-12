#!/bin/bash
# Reacher (GAME=rc_common): offline data (400 episodes, behaviour = Jacobian-transpose expert with random gains and
# AR(1) noise 0.1-1.0, seeds 4,000,000+), unseen-colour reader check set (30 episodes, recoloured scene, 4,100,000+),
# MLP world model on the simulator state, planner tuning on 12 TUNING seeds (P x lam).
#SBATCH --job-name=rc_data
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 GAME=rc_common MUJOCO_GL=egl
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
mkdir -p results/reacher/tune
for w in $(seq 0 9); do python "$SNAP/ll_collect.py" --out data/reacher/train --seed0 4000000 --seeds $(seq $((w * 40)) $((w * 40 + 39))) | tail -1 & done; wait
python "$SNAP/ll_collect.py" --out data/reacher/val_rc --seed0 4100000 --recolour --seeds $(seq 0 29) | tail -1
echo "$(ls data/reacher/train | wc -l) train episodes"
python "$SNAP/ll_plan.py" train_wm --data data/reacher/train --out results/reacher/wm_mlp.pt
T=$(mktemp)
for P in 5 10 15; do for lam in 3 10; do for k in $(seq 0 11); do
  echo "--controller planner --wm results/reacher/wm_mlp.pt --P $P --lam $lam --seed0 1000100 --seeds $k --out results/reacher/tune/true_P${P}_lam${lam}_s$k.json" >> $T
done; done; done
for k in $(seq 0 11); do echo "--controller expert --seed0 1000100 --seeds $k --out results/reacher/tune/expert_s$k.json" >> $T; done
cat $T | xargs -P 12 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py results/reacher/tune
echo "$(date) finished"
