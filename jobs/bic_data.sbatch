#!/bin/bash
# Ball-in-Cup (DMC) stage 2, GPU: render the expert episodes (EGL), train data + unseen-colour reader check set; MLP world
# model on the simulator state; planner tuning on 12 TUNING seeds (P x lam), simulator state.
#SBATCH --job-name=bic_data
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 GAME=bic_common MUJOCO_GL=egl
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
echo "$(date) node $(hostname)"; nvidia-smi -L
python "$SNAP/bic_data.py" render --acts data/bic/acts_train --out data/bic/train | tail -2
python "$SNAP/bic_data.py" render --acts data/bic/acts_valrc --out data/bic/val_rc --recolour | tail -2
echo "$(ls data/bic/train | wc -l) train episodes, $(ls data/bic/val_rc | wc -l) val_rc"
python "$SNAP/ll_plan.py" train_wm --data data/bic/train --out results/bic/wm_mlp.pt | tail -3
mkdir -p results/bic/tune
T=$(mktemp)
for P in 10 15; do for lam in 3 10; do for k in $(seq 0 11); do
  echo "--controller planner --wm results/bic/wm_mlp.pt --P $P --lam $lam --seed0 1000100 --seeds $k --out results/bic/tune/true_P${P}_lam${lam}_s$k.json" >> $T
done; done; done
cat $T | xargs -P 12 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py results/bic/tune
echo "$(date) finished"
