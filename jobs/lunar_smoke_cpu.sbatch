#!/bin/bash
# LunarLander smoke test (CPU): collect 4 + 2 recoloured episodes, world model, expert / planner / student episodes,
# DAgger labelling + student training, tiny CNN reader + one reader-driven episode. Everything under */lunar_smoke*.
#SBATCH --job-name=ll_smoke
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=16
#SBATCH --mem=480G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
rm -rf data/lunar_smoke results/lunar_smoke results/lunar/distill/smoke
D=data/lunar_smoke; R=results/lunar_smoke
python lunar/ll_collect.py --out $D/train --seeds 0 1 2 3
python lunar/ll_collect.py --out $D/val_rc --seeds 0 1 --seed0 5000000 --recolour
python lunar/ll_plan.py train_wm --data $D/train --wm $R/wm.pt --out $R/wm.pt --epochs 3
python lunar/ll_plan.py drive --controller expert --seeds 0 1 --out $R/expert.json
python lunar/ll_plan.py drive --controller planner --wm $R/wm.pt --seeds 0 --max_dec 40 --out $R/planner.json
python lunar/ll_plan.py label --tag smoke --it 0 --teacher planner_true --wm $R/wm.pt --seeds 0 --max_dec 30
python lunar/ll_plan.py train_st --tag smoke --it 0 --epochs 2
python lunar/ll_plan.py label --tag smoke --it 1 --teacher expert --policy results/lunar/distill/smoke/policy_it0.pt --seeds 0 --max_dec 30
python lunar/ll_plan.py train_st --tag smoke --it 1 --epochs 2
python lunar/ll_plan.py drive --controller policy --policy results/lunar/distill/smoke/policy_it1.pt --seeds 0 --max_dec 30 --out $R/policy.json
python lunar/ll_reader.py --arch cnn --data $D/train --val_rc $D/val_rc --n_val_eps 1 --max_steps 20 --batch 8 --out $R/cnn
python lunar/ll_plan.py drive --controller policy --policy results/lunar/distill/smoke/policy_it1.pt --state reader:$R/cnn --recolour --seeds 0 --max_dec 20 --out $R/policy_cnn_rc.json
python - <<'EOF'
import json, numpy as np
z = np.load("data/lunar_smoke/train/ep_0000.npz"); print("episode file", {k: z[k].shape for k in ("frames", "states", "actions", "rewards")})
v = np.load("data/lunar_smoke/val_rc/ep_0000.npz")["frames"][5]; print("recoloured frame mean colour", v.reshape(-1, 3).mean(0))
for f in ("expert", "planner", "policy", "policy_cnn_rc"):
    print(f, [(e["ret"], e["steps"], e["landed"]) for e in json.load(open(f"results/lunar_smoke/{f}.json"))["episodes"]])
print(open("results/lunar_smoke/cnn/metrics.json").read())
EOF
echo SMOKE OK
