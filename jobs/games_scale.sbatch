#!/bin/bash
# How much data does our method need? One game (GAME; settings in jobs/games_env.sh), N training episodes (the first N
# of the reader's training episodes) + the same 30 validation episodes; VLM and CNN readers with the SAME number of
# gradient steps as the main run (SV / SC), world model on the N + 30 episodes, the main planner (PL0) on the 30 TEST
# seeds, simulator state and both read states, standard and recoloured. -> results/<R>/scale/n<N>/
#SBATCH --job-name=games_scale
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 MUJOCO_GL=egl
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
N=${N:?}; S=${SEED:-0}; SX=$([ $S = 0 ] || echo _seed$S)        # SEED: training seed (0 = the first runs)
D=data/$R/train_n$N; O=results/$R/scale/n$N$SX; mkdir -p $D $O
python - "$RDATA" "$N" "$D" <<'PY'
import glob, os, sys
dirs, n, out = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3]
eps = [sorted(glob.glob(os.path.join(d, "ep_[0-9][0-9][0-9][0-9].npz"))) for d in dirs]
val = eps[0][-30:]                                       # the reader's validation episodes (last 30 of the first dir)
train = eps[0][:-30] + [e for x in eps[1:] for e in x]
assert n <= len(train), (n, len(train))
for i, src in enumerate(train[:n] + val):
    dst = os.path.join(out, "ep_%04d.npz" % i)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)
print(f"{out}: {n} training + {len(val)} validation episodes (of {len(train)} training episodes)")
PY
COMMON="--data $D --val_rc $VAL --nf 3 --gap 2 --p_rc 0.5 --epochs 100000 --seed $S"
[ -f $O/vlm/head.pt ] || { python "$SNAP/ll_reader.py" --arch vlm $COMMON --max_steps 5 --out $O/smoke && echo smoke OK;
                           python "$SNAP/ll_reader.py" --arch vlm $COMMON --max_steps $SV --out $O/vlm; }
[ -f $O/cnn/cnn.pt ] || python "$SNAP/ll_reader.py" --arch cnn $COMMON --max_steps $SC --out $O/cnn
[ -f $O/wm_mlp.pt ] || python "$SNAP/ll_plan.py" train_wm --data $D --seed $S --out $O/wm_mlp.pt | tail -1
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller planner --wm $O/wm_mlp.pt $PL0 --seeds $k --out $O/planner_true_s$k.json" >> $T
  for r in vlm cnn; do
    echo "--controller planner --wm $O/wm_mlp.pt $PL0 --state reader:$O/$r --seeds $k --out $O/planner_${r}_s$k.json" >> $T
    echo "--controller planner --wm $O/wm_mlp.pt $PL0 --state reader:$O/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
