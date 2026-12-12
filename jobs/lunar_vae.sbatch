#!/bin/bash
# LunarLander World-Models-style baseline (lunar/ll_vae.py): VAE (NAME=vae plain | vaedr recolour-trained) latent world
# model + learned reward + the same CEM planner. lam in {3, 10} chosen on 12 TUNING seeds, then 30 TEST seeds std + rc.
#SBATCH --job-name=ll_vae
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
M=results/lunar/$NAME${SEED:+_seed$SEED}; TN=$NAME${SEED:+_seed$SEED}; MO=${MAIN_DIR:-results/lunar/main}; mkdir -p $MO
python "$SNAP/ll_vae.py" train --data data/lunar/train,data/lunar/extra --out $M ${RC:+--recolour} ${SEED:+--seed $SEED}
T=$(mktemp)
for lam in 3 10; do for k in $(seq 0 11); do
  echo "--model $M --lam $lam --seed0 1000100 --seeds $k --out results/lunar/diag/${TN}_lam${lam}_s$k.json" >> $T; done; done
cat $T | xargs -P 12 -L 1 sh -c 'python '"$SNAP"'/ll_vae.py drive "$@" | grep -E "^seed|Error"' _ || true
LAM=$(python - <<PY
import json, glob, numpy as np
best = max((np.mean([e["ret"] for f in glob.glob(f"results/lunar/diag/${TN}_lam{l}_s*.json") for e in json.load(open(f))["episodes"]]), l) for l in (3, 10))
print(best[1])
PY
)
echo "chosen lam $LAM"
: > $T
for k in $(seq 0 29); do
  echo "--model $M --lam $LAM --seeds $k --out $MO/${TN}_wm_s$k.json" >> $T
  echo "--model $M --lam $LAM --recolour --seeds $k --out $MO/${TN}_wm_rc_s$k.json" >> $T
done
cat $T | xargs -P 12 -L 1 sh -c 'python '"$SNAP"'/ll_vae.py drive "$@" | grep -E "^seed|Error"' _ || true
rm -f $T
echo "$(date) finished"
