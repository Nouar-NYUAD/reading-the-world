#!/bin/bash
# Counterfactual tests, CPU (no rendering): world-model "what if" queries checked against the simulator (LunarLander,
# Reacher; world models of training seeds 0, 1, 2) and student sensitivity (LunarLander, Reacher, obstacles; VLM and
# CNN students of seed 0) -> results/counterfactual/
#SBATCH --job-name=cf
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MUJOCO_GL=disable SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP/lunar" "$SNAP/code"; cp lunar/*.py "$SNAP/lunar/"; cp code/*.py "$SNAP/code/"
O=results/counterfactual; mkdir -p $O
echo "$(date) node $(hostname)"
T=$(mktemp)
for w in "wm_mlp_v2 0" "wm_seed1 1" "wm_seed2 2"; do set -- $w
  echo "GAME=ll_common python $SNAP/lunar/counterfactual.py wm --wm results/lunar/$1.pt --out $O/lunar_wm_seed$2.json" >> $T; done
for w in "wm_mlp 0" "wm_seed1 1" "wm_seed2 2"; do set -- $w
  echo "GAME=rc_common python $SNAP/lunar/counterfactual.py wm --wm results/reacher/$1.pt --out $O/reacher_wm_seed$2.json" >> $T; done
for r in vlm2 cnn2; do echo "GAME=ll_common python $SNAP/lunar/counterfactual.py policy --policy results/lunar/distill/${r}_wmpriv/policy_it2.pt --out $O/lunar_policy_${r%2}.json" >> $T; done
for r in vlm cnn; do echo "GAME=rc_common python $SNAP/lunar/counterfactual.py policy --policy results/reacher/distill/${r}_wmpriv/policy_it2.pt --out $O/reacher_policy_$r.json" >> $T; done
for r in vlm cnn; do echo "CR_OBST=1 python $SNAP/code/cf_obst.py policy --policy results/distill/ob_${r}nz_wmpriv/policy_it2.pt --out $O/obst_policy_$r.json" >> $T; done
cat $T | xargs -P 16 -I{} sh -c '{} > logs/cf_${SLURM_JOB_ID}_$(echo "{}" | md5sum | cut -c1-6).out 2>&1 || echo "FAILED {}"'
rm -f $T
ls $O
echo "$(date) finished"
