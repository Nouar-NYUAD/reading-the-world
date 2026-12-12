#!/bin/bash
# CarRacing with obstacles (CR_OBST=1): training data (300 episodes, mix obst, seeds 6,000,000+) and an unseen-colours
# evaluation set for the readers (30 episodes, domain_randomize, seeds 6,100,000+), then the rich-state label files.
#SBATCH --job-name=ob_collect
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 CR_DEVICE=cpu CR_OBST=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
python "$SNAP/collect.py" --mix obst --n_episodes 300 --T 250 --workers 30 --seed0 6000000 --out data/rollouts_obst | tail -3
python "$SNAP/collect.py" --mix obst --n_episodes 30 --T 250 --workers 30 --seed0 6100000 --domain_randomize --out data/rollouts_obst_dreval | tail -3
python "$SNAP/add_rich.py" --rollouts data/rollouts_obst --stored --tag obst
python "$SNAP/add_rich.py" --rollouts data/rollouts_obst_dreval --stored --tag obst_dreval
python - <<'EOF'
import glob, numpy as np, collections
k = collections.Counter(); ret = collections.defaultdict(list)
for p in glob.glob("data/rollouts_obst/ep_*.npz"):
    d = np.load(p); k[str(d["policy"])] += 1; ret[str(d["policy"])].append(float(d["rewards"].sum()))
for p in k: print(f"{p:16s} n={k[p]:3d} mean return {np.mean(ret[p]):.1f}")
z = np.load("data/states_truerich_obst.npz")["z"]
print("frames", len(z), "block visible share", float((z[:, 9] < 30).mean()))
EOF
echo "$(date) finished"
