#!/bin/bash
# Dreamer-style baseline (code/dream.py): smoke test, then 3 runs (data-support penalty lam 3 / 10 / 30), each final
# actor evaluated on the 6 TUNING tracks (seeds 100-105) with the simulator state -> pick lam there (never on test).
#SBATCH --job-name=cr_dream
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
python "$SNAP/dream.py" --out results/dream/smoke --steps 40 --save_every 20 --batch 256
python "$SNAP/mpc_drive.py" --controller policy --policy results/dream/smoke/policy_final.pt --encoder truerich \
    --states data/states_truerich_v2.npz --seeds 100 --out results/dream/smoke/eval_s100.json | grep "^seed"
for lam in 3 10 30; do
  python "$SNAP/dream.py" --out results/dream/lam$lam --lam $lam
  seq 100 105 | xargs -P 6 -I{} python "$SNAP/mpc_drive.py" --controller policy --policy results/dream/lam$lam/policy_final.pt \
      --encoder truerich --states data/states_truerich_v2.npz --seeds {} --out results/dream/lam$lam/tune_s{}.json | grep "^seed" || true
done
python - <<'EOF'
import json, glob, numpy as np
for lam in (3, 10, 30):
    r = [e["ret"] for f in glob.glob(f"results/dream/lam{lam}/tune_s*.json") for e in json.load(open(f))["episodes"]]
    tr = json.load(open(f"results/dream/lam{lam}/train.json"))
    print(f"lam {lam}: tuning tracks (true state) {np.mean(r):.1f} (n={len(r)}, min {min(r):.0f}); reward R2 {tr['reward_r2']:.3f}; "
          f"last imag return {tr['log'][-1]['imag_return']:.1f}")
EOF
echo "$(date) finished"
