#!/bin/bash
# CarRacing with obstacles: readers trained with moved scenes (blocks mirrored), seeds 0-2, as the main noise-trained
# readers (Qwen 4 epochs, CNN 10, pixel noise 0.3, recolouring 0.5) + data/rollouts_obst_moved as extra training
# episodes; then (a) the reader / whole-method what-if and (b) the planner (world model of that seed, main settings) on
# the test tracks 10-29, training and unseen colours. -> results/vlmft/{qwen2b,cnn}_obst_nz_cfaug[_seed<S>],
# results/cfaug/obst/ob_{vlm,cnn}_cfaug_wm_seed<S>[_rc]_s<k>.json, results/counterfactual/...
set -e
cd /scratch/$USER/carracing
O=results/cfaug/obst; mkdir -p $O
J0=$(sbatch --parsable jobs/obst_moved_collect.sbatch)
echo "collect $J0"
X="data/rollouts_obst_moved data/states_obst_moved.npz"
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); IDS=""
  T=jobs/tasks_obst_cfaug_seed$S.txt; : > $T
  for A in vlm cnn; do
    if [ $A = vlm ]; then N=qwen2b_obst_nz_cfaug$SX; EP=4; ENC=vlmstate; else N=cnn_obst_nz_cfaug$SX; EP=10; ENC=cnnstate; fi
    J=$(sbatch --parsable --dependency=afterok:$J0 --constraint=80g --job-name=cfaug_rd_${A}_seed$S \
        --export=ALL,ARCH=$A,EPOCHS=$EP,NAME=$N,P_NOISE=0.3,P_RC=0.5,SEED=$S,EXTRA="$X" jobs/obst_reader.sbatch)
    IDS="$IDS:$J"; echo "reader $N $J"
    for s in $(seq 10 29); do
      echo "mpc_drive.py --encoder $ENC:results/vlmft/$N --states data/states_truerich_obst.npz --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --seeds $s --quiet --out $O/ob_${A}_cfaug_wm_seed${S}_s$s.json" >> $T
      echo "mpc_drive.py --encoder $ENC:results/vlmft/$N --states data/states_truerich_obst.npz --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --recolour --seeds $s --quiet --out $O/ob_${A}_cfaug_wm_seed${S}_rc_s$s.json" >> $T
    done
  done
  sbatch --dependency=afterok$IDS --constraint=80g --job-name=cfaug_planner_obst_seed$S --export=ALL,TASKS=$T,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
  sbatch --dependency=afterok$IDS --constraint=80g --job-name=cfaug_score_obst_seed$S --export=ALL,SEED=$S jobs/obst_cfaug_score.sbatch
done
