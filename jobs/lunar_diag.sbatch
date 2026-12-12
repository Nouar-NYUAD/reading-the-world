#!/bin/bash
# LunarLander diagnostic: which read variables break the planner? Planner (WM v2, P15, lam 10) on the VLM-read state,
# with the listed variables replaced by the simulator values, 12 TUNING seeds (1,000,100+) -> results/lunar/diag/.
#SBATCH --job-name=ll_diag
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
PL="--wm results/lunar/wm_mlp_v2.pt --P 15 --lam 10"; O=results/lunar/diag; mkdir -p $O
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
T=$(mktemp)
for k in $(seq 0 11); do
  for tv in none vx,vy angvel vx,vy,angvel leg_l,leg_r x,y,angle vx,vy,angvel,leg_l,leg_r; do
    arg=$([ "$tv" = none ] && true || echo "--true_vars $tv")
    echo "--controller planner $PL --state reader:results/lunar/readers/vlm $arg --seed0 1000100 --seeds $k --out $O/vlm_true-${tv}_s$k.json" >> $T
  done
done
cat $T | xargs -P ${PAR:-6} -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive "$@" | grep -E "^seed|Error"' _ || true
rm -f $T
python - <<'EOF'
import json, glob, re, collections, numpy as np
g = collections.defaultdict(list)
for f in glob.glob("results/lunar/diag/vlm_true-*_s*.json"):
    k = re.sub(r"_s\d+\.json$", "", f.split("/")[-1])
    g[k] += json.load(open(f))["episodes"]
for k in sorted(g):
    print(f"{k:45s} return {np.mean([e['ret'] for e in g[k]]):7.1f}  landed {np.mean([e['landed'] for e in g[k]]):.2f}  n={len(g[k])}")
EOF
echo "$(date) finished"
