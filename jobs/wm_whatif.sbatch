#!/bin/bash
# Fixes for the CarRacing (obstacles) world model's "what if" (code/wm_whatif.py): collect the test cases (held-out
# episodes 270..299) and pushed-driving data (training episodes 0..269) once, then 8 world-model setups x 3 seeds,
# all scored on the same cases -> results/counterfactual/whatif/<setup>_seed<S>.json
#SBATCH --job-name=wm_whatif
#SBATCH --partition=compute
#SBATCH --constraint=jubail
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
export CR_OBST=1 CR_DEVICE=cpu SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
R=results/counterfactual; O=$R/whatif; mkdir -p $O
[ -f $R/whatif_test.npz ] || python $SNAP/wm_whatif.py collect --split test --per_ep 10 --workers 30 --out $R/whatif_test.npz
[ -f $R/whatif_aug.npz ] || python $SNAP/wm_whatif.py collect --split train --per_ep 20 --workers 30 --out $R/whatif_aug.npz
declare -A CFG=(
  [base]="--K 2 --steps 1"
  [hist4]="--K 4 --steps 1"
  [ms]="--K 2 --steps 10"
  [hist4_ms]="--K 4 --steps 10"
  [aug]="--K 2 --steps 1 --aug $R/whatif_aug.npz"
  [aug_ms]="--K 2 --steps 10 --aug $R/whatif_aug.npz"
  [full]="--K 4 --steps 10 --aug $R/whatif_aug.npz"
  [full_noyaw]="--K 4 --steps 10 --aug $R/whatif_aug.npz --aug_kinds lat_shift fwd_push"
)
for S in 0 1 2; do
  for c in "${!CFG[@]}"; do
    [ -f $O/${c}_seed$S.json ] && continue
    python $SNAP/wm_whatif.py eval ${CFG[$c]} --seed $S --threads 4 --out $O/${c}_seed$S.json > logs/wm_whatif_${c}_seed$S.log 2>&1 &
  done
  wait
done
for f in $O/*.json; do echo "== $f"; done
echo "$(date) finished"
