#!/bin/bash
# LunarLander: 750 more offline episodes (data/lunar/extra, seeds 4,000,250+, same behaviour mixture) for the world
# model only (the readers keep data/lunar/train), world model v2 (hidden 512, 100 epochs) on train + extra, then
# planner tuning round 4 (lam x P) on the 10 tuning seeds.
#SBATCH --job-name=ll_more
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
seq 250 999 | xargs -P 30 -I{} python lunar/ll_collect.py --out data/lunar/extra --seeds {} | grep -c "^ep " || true
ls data/lunar/extra | wc -l
OMP_NUM_THREADS=16 python lunar/ll_plan.py train_wm --data data/lunar/train,data/lunar/extra --hidden 512 --epochs 100 \
    --out results/lunar/wm_mlp_v2.pt
O=results/lunar/tune4; mkdir -p $O
T=$(mktemp)
for k in $(seq 0 9); do
  for P in 10 15; do for lam in 10 30 100; do
    echo "--controller planner --wm results/lunar/wm_mlp_v2.pt --P $P --lam $lam --seeds $k --out $O/v2_P${P}_lam${lam}_s$k.json" >> $T
  done; done
done
cat $T | xargs -P 30 -L 1 sh -c 'python lunar/ll_plan.py drive --seed0 1000100 --threads 1 "$@" | tail -1' _
rm -f $T
python - <<'EOF'
import glob, json, re, numpy as np
from collections import defaultdict
d = defaultdict(list)
for f in glob.glob("results/lunar/tune4/*_s*.json"):
    n = re.sub(r"_s\d+\.json$", "", f.split("/")[-1])
    for e in json.load(open(f))["episodes"]:
        d[n].append((e["ret"], e["landed"], e["secs"] / max(e["steps"], 1)))
for n, v in sorted(d.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    v = np.array(v, float)
    print(f"{n:18s} n={len(v)} return {v[:, 0].mean():7.1f} (min {v[:, 0].min():7.1f}) landed {v[:, 1].mean():.2f} {v[:, 2].mean():.3f} s/step")
EOF
echo "$(date) finished"
