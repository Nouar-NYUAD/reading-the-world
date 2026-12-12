#!/bin/bash
# CarRacing with obstacles, 3 training seeds (0, 1, 2) for the rows that had seed 0 only, all with the main (noise-trained,
# "nz") readers of that seed: (1) the planner (world model seed S) on the simulator state and on the VLM / CNN read state;
# (2) the Dreamer-style imagination actor (code/dream.py, lam 3, snapshot 15k as chosen for seed 0 on the tuning tracks),
# trained with seed S, on the simulator state and both read states. Test tracks 10-29, training and unseen colours.
# -> results/seeds/obst/ob_{true,vlmnz,cnnnz}_{wm,dream}_seed<S>[_rc]_s<k>.json
set -e
cd /scratch/$USER/carracing
O=results/seeds/obst; mkdir -p $O
B="--states data/states_truerich_obst.npz"
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S)
  ENCS="truerich:true vlmstate:results/vlmft/qwen2b_obst_nz$SX:vlmnz cnnstate:results/vlmft/cnn_obst_nz$SX:cnnnz"
  T=jobs/tasks_obst_planner_seed$S.txt; : > $T
  for e in $ENCS; do enc=${e%:*}; nm=${e##*:}
    for s in $(seq 10 29); do
      echo "mpc_drive.py --encoder $enc $B --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --seeds $s --quiet --out $O/ob_${nm}_wm_seed${S}_s$s.json" >> $T
      [ $nm = true ] || echo "mpc_drive.py --encoder $enc $B --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --recolour --seeds $s --quiet --out $O/ob_${nm}_wm_seed${S}_rc_s$s.json" >> $T
    done
  done
  sbatch --constraint=80g --job-name=ob_planner_seed$S --export=ALL,TASKS=$T,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
  P=results/dream_obst/lam3$SX
  T=jobs/tasks_obst_dream_seed$S.txt; : > $T
  for e in $ENCS; do enc=${e%:*}; nm=${e##*:}
    for s in $(seq 10 29); do
      echo "mpc_drive.py --controller policy --policy $P/policy_step15000.pt --encoder $enc $B --seeds $s --quiet --out $O/ob_${nm}_dream_seed${S}_s$s.json" >> $T
      [ $nm = true ] || echo "mpc_drive.py --controller policy --policy $P/policy_step15000.pt --encoder $enc $B --recolour --seeds $s --quiet --out $O/ob_${nm}_dream_seed${S}_rc_s$s.json" >> $T
    done
  done
  if [ $S = 0 ]; then
    sbatch --constraint=80g --job-name=ob_dream_eval_seed0 --export=ALL,TASKS=$T,NPAR=6,CR_OBST=1 jobs/gpu_batch.sbatch
  else
    TR=jobs/tasks_obst_dream_train_seed$S.txt
    echo "dream.py --out $P --lam 3 --seed $S $B --n_pool_eps 300" > $TR
    J=$(sbatch --parsable --constraint=80g --job-name=ob_dream_train_seed$S --export=ALL,TASKS=$TR,NPAR=1,CR_OBST=1 jobs/gpu_batch.sbatch)
    sbatch --dependency=afterok:$J --constraint=80g --job-name=ob_dream_eval_seed$S --export=ALL,TASKS=$T,NPAR=6,CR_OBST=1 jobs/gpu_batch.sbatch
  fi
done
