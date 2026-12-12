#!/bin/bash
# Smoke test of the world-model teachers (distill.py --teacher planner_true / planner) with the VLM v5 reader:
# 1 training track, 30 control steps each, iteration 0 (teacher drives). Writes to results/distill/smoke_wm*.
#SBATCH --job-name=cr_smokewm
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
cd /scratch/$USER/carracing
rm -rf results/distill/smoke_wmpriv results/distill/smoke_wm
P="--pessimism 10 --n_pool_eps 200 --P 10"
E="--encoder vlmstate:results/vlmft/qwen2b_v5 --states data/states_truerich_v2.npz --dynamics mlp"
python -W ignore code/distill.py label --tag smoke_wmpriv --it 0 $E $P --teacher planner_true --seeds 0 --T 30
python -W ignore code/distill.py label --tag smoke_wm --it 0 $E $P --teacher planner --seeds 0 --T 30
python - <<'EOF'
import numpy as np
for t in ("smoke_wmpriv", "smoke_wm"):
    d = np.load(f"results/distill/{t}/labels_it0_seed0.npz")
    print(t, "s", d["s"].shape, "sp", d["sp"].shape, "a", d["a"].shape, "ret", float(d["ret"]), "secs", float(d["secs"]))
    print("  first s", np.round(d["s"][0], 2), "\n  last s", np.round(d["s"][-1], 2), "\n  a[:5]", np.round(d["a"][:5], 2))
EOF
echo done
