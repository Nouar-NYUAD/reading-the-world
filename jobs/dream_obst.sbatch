#!/bin/bash
# CarRacing WITH OBSTACLES (CR_OBST=1): Dreamer-style baseline v2 (code/dream.py; clamped imagination, capped support penalty, scaled critic): smoke test,
# then 3 runs (data-support penalty lam 1 / 3 / 10); the actor snapshots (steps 5k/10k/15k/final) are evaluated on the
# 6 TUNING tracks (seeds 100-105) with the simulator state -> pick lam and snapshot there (never on test).
#SBATCH --job-name=ob_dream
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export CR_OBST=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
python "$SNAP/dream.py" --states data/states_truerich_obst.npz --n_pool_eps 300 --out results/dream_obst/smoke --steps 40 --save_every 20 --batch 256
python "$SNAP/mpc_drive.py" --controller policy --policy results/dream_obst/smoke/policy_final.pt --encoder truerich \
    --states data/states_truerich_obst.npz --seeds 100 --out results/dream_obst/smoke/eval_s100.json | grep "^seed"
for lam in 1 3; do
  python "$SNAP/dream.py" --out results/dream_obst/lam$lam --lam $lam --states data/states_truerich_obst.npz --n_pool_eps 300
  for ck in step5000 step10000 step15000 final; do
    seq 100 105 | xargs -P 6 -I{} python "$SNAP/mpc_drive.py" --controller policy --policy results/dream_obst/lam$lam/policy_$ck.pt \
        --encoder truerich --states data/states_truerich_obst.npz --seeds {} --out results/dream_obst/lam$lam/tune_${ck}_s{}.json | grep "^seed" || true
  done
done
python - <<'EOF'
import json, glob, numpy as np
for lam in (1, 3):
    tr = json.load(open(f"results/dream_obst/lam{lam}/train.json"))
    print(f"lam {lam}: reward R2 {tr['reward_r2']:.3f}; last log {tr['log'][-1]}")
    for ck in ("step5000", "step10000", "step15000", "final"):
        r = [e["ret"] for f in glob.glob(f"results/dream_obst/lam{lam}/tune_{ck}_s*.json") for e in json.load(open(f))["episodes"]]
        print(f"   {ck}: tuning tracks (true state) {np.mean(r):.1f} (n={len(r)}, min {min(r):.0f})")
EOF
echo "$(date) finished"
