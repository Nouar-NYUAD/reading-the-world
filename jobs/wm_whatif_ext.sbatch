#!/bin/bash
# What-if for the CarRacing (obstacles) world model WITH the car's hidden physics (sideways velocity, actual front-wheel
# angle, wheel slip, engine gas; code/wm_whatif.py --ext 1) against the rich state alone (--ext 0), on the same cases.
# -> data/states_ext_obst.npz, results/counterfactual/whatif_ext/<setup>_seed<S>.json
#SBATCH --job-name=wm_whatif_ext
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
X=data/states_ext_obst.npz; R=results/counterfactual; O=$R/whatif_ext; mkdir -p $O
[ -f $X ] || python $SNAP/wm_whatif.py log --workers 30 --out $X
[ -f $R/whatif_ext_test.npz ] || python $SNAP/wm_whatif.py collect --states $X --split test --per_ep 10 --workers 30 --out $R/whatif_ext_test.npz
[ -f $R/whatif_ext_aug.npz ] || python $SNAP/wm_whatif.py collect --states $X --split train --per_ep 20 --workers 30 --out $R/whatif_ext_aug.npz
A="--aug $R/whatif_ext_aug.npz"
declare -A CFG=(
  [base]="--ext 0 --K 2 --steps 1"
  [ms]="--ext 0 --K 2 --steps 10"
  [aug_ms]="--ext 0 --K 2 --steps 10 $A"
  [full]="--ext 0 --K 4 --steps 10 $A"
  [phys_base]="--ext 1 --K 2 --steps 1"
  [phys_ms]="--ext 1 --K 2 --steps 10"
  [phys_aug_ms]="--ext 1 --K 2 --steps 10 $A"
  [phys_full]="--ext 1 --K 4 --steps 10 $A"
  [phys_aug_ms_noyaw]="--ext 1 --K 2 --steps 10 $A --aug_kinds lat_shift fwd_push"
)
for S in 0 1 2; do
  for c in "${!CFG[@]}"; do
    [ -f $O/${c}_seed$S.json ] && continue
    python $SNAP/wm_whatif.py eval --states $X --test $R/whatif_ext_test.npz ${CFG[$c]} --seed $S --threads 3 \
      --out $O/${c}_seed$S.json > logs/wm_whatif_ext_${c}_seed$S.log 2>&1 &
  done
  wait
done
echo "$(date) finished"
