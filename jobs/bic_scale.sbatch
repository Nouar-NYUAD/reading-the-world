#!/bin/bash
# Ball-in-Cup: how much data does our method need? (vs DreamerV3's learning curve). N training episodes (the first N of
# data/bic/train) + the same 30 validation episodes (170..199; also in the world model's data, as in the full run):
# VLM and CNN readers with the same number of gradient steps as the full run (VLM 2 epochs, CNN 10 epochs on 170),
# world model on the N + 30 episodes, planner P15 lam3 (as the main table) on the 30 TEST seeds, std and recoloured.
# -> results/bic/scale/n$N/  (full data = results/bic/main, N = 170)
#SBATCH --job-name=bic_scale
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 GAME=bic_common MUJOCO_GL=egl
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
N=${N:?}; D=data/bic/train_n$N; O=results/bic/scale/n$N; mkdir -p $D $O
i=0
for k in $(seq 0 $((N - 1))) $(seq 170 199); do
  ln -sfn "$(pwd)/data/bic/train/$(printf ep_%04d.npz $k)" "$D/$(printf ep_%04d.npz $i)"; i=$((i + 1))
done
echo "$(date) node $(hostname) N=$N: $(ls $D | wc -l) episodes in $D"
EV=$(( (2 * 170 + N / 2) / N )); EC=$(( (10 * 170 + N / 2) / N ))
COMMON="--data $D --val_rc data/bic/val_rc --nf 3 --gap 2 --p_rc 0.5"
[ -f $O/vlm/head.pt ] || { python "$SNAP/ll_reader.py" --arch vlm $COMMON --max_steps 5 --out $O/smoke && echo smoke OK;
                           python "$SNAP/ll_reader.py" --arch vlm $COMMON --epochs $EV --out $O/vlm; }
[ -f $O/cnn/cnn.pt ] || python "$SNAP/ll_reader.py" --arch cnn $COMMON --epochs $EC --out $O/cnn
[ -f $O/wm_mlp.pt ] || python "$SNAP/ll_plan.py" train_wm --data $D --out $O/wm_mlp.pt | tail -1
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller planner --wm $O/wm_mlp.pt --P 15 --lam 3 --seeds $k --out $O/planner_true_s$k.json" >> $T
  for r in vlm cnn; do
    echo "--controller planner --wm $O/wm_mlp.pt --P 15 --lam 3 --state reader:$O/$r --seeds $k --out $O/planner_${r}_s$k.json" >> $T
    echo "--controller planner --wm $O/wm_mlp.pt --P 15 --lam 3 --state reader:$O/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
