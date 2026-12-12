#!/bin/bash
# LunarLander planner tuning round 3 (10 TUNING seeds, true state, faster support check with a 5k subset):
# planning-only time penalty and landing bonus against hovering. results/lunar/tune3/<setting>_s<k>.json.
#SBATCH --job-name=ll_tune3
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
O=results/lunar/tune3; mkdir -p $O
T=$(mktemp)
for k in $(seq 0 9); do
  for tp in 0.5 1 2; do for lb in 0 5; do
    echo "--controller planner --P 10 --lam 100 --time_pen $tp --land_bonus $lb --seeds $k --out $O/tp${tp}_lb${lb}_s$k.json" >> $T
  done; done
  echo "--controller planner --P 15 --lam 100 --time_pen 1 --land_bonus 5 --seeds $k --out $O/P15_tp1_lb5_s$k.json" >> $T
done
cat $T | xargs -P 30 -L 1 sh -c 'python lunar/ll_plan.py drive --seed0 1000100 --threads 1 "$@" | tail -1' _
rm -f $T
python - <<'EOF'
import glob, json, re, numpy as np
from collections import defaultdict
d = defaultdict(list)
for f in glob.glob("results/lunar/tune3/*_s*.json"):
    n = re.sub(r"_s\d+\.json$", "", f.split("/")[-1])
    for e in json.load(open(f))["episodes"]:
        d[n].append((e["ret"], e["landed"], e["secs"] / max(e["steps"], 1)))
for n, v in sorted(d.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    v = np.array(v, float)
    print(f"{n:18s} n={len(v)} return {v[:, 0].mean():7.1f} (min {v[:, 0].min():7.1f}) landed {v[:, 1].mean():.2f} {v[:, 2].mean():.3f} s/step")
EOF
echo "$(date) finished"
