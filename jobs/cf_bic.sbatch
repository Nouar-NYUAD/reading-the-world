#!/bin/bash
# Counterfactual tests on Ball-in-Cup (CPU): world-model "what if" queries checked against the simulator, and
# student sensitivity (VLM and CNN students) -> results/counterfactual/
#SBATCH --job-name=cf_bic
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
export MUJOCO_GL=disable GAME=bic_common
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP/lunar"; cp lunar/*.py "$SNAP/lunar/"
O=results/counterfactual; mkdir -p $O
echo "$(date) node $(hostname)"
python $SNAP/lunar/counterfactual.py wm --wm results/bic/wm_mlp.pt --out $O/bic_wm_seed0.json > logs/cf_bic_${SLURM_JOB_ID}_wm.out 2>&1 &
for r in vlm cnn; do
  python $SNAP/lunar/counterfactual.py policy --policy results/bic/distill/${r}_wmpriv/policy_it2.pt --out $O/bic_policy_$r.json > logs/cf_bic_${SLURM_JOB_ID}_$r.out 2>&1 &
done
wait
tail -n 5 logs/cf_bic_${SLURM_JOB_ID}_*.out
echo "$(date) finished"
