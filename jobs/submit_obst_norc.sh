#!/bin/bash
# CarRacing with obstacles: VLM (Qwen) and CNN readers WITHOUT the recolouring augmentation (P_RC=0; otherwise as the
# main noise-trained readers), seeds 0-2, then the planner (world model of that seed) on the test tracks 10-29 with
# each reader, training and unseen colours. -> results/vlmft/{qwen2b,cnn}_obst_nz_norc[_seed<S>], results/norc/obst/
set -e
cd /scratch/$USER/carracing
O=results/norc/obst; mkdir -p $O
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); IDS=""
  T=jobs/tasks_obst_norc_seed$S.txt; : > $T
  for A in vlm cnn; do
    if [ $A = vlm ]; then N=qwen2b_obst_nz_norc$SX; EP=4; ENC=vlmstate; else N=cnn_obst_nz_norc$SX; EP=10; ENC=cnnstate; fi
    J=$(sbatch --parsable --constraint=80g --job-name=norc_rd_${A}_seed$S --export=ALL,ARCH=$A,EPOCHS=$EP,NAME=$N,P_NOISE=0.3,P_RC=0,SEED=$S jobs/obst_reader.sbatch)
    IDS="$IDS:$J"
    for s in $(seq 10 29); do
      echo "mpc_drive.py --encoder $ENC:results/vlmft/$N --states data/states_truerich_obst.npz --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --seeds $s --quiet --out $O/ob_${A}_norc_wm_seed${S}_s$s.json" >> $T
      echo "mpc_drive.py --encoder $ENC:results/vlmft/$N --states data/states_truerich_obst.npz --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --recolour --seeds $s --quiet --out $O/ob_${A}_norc_wm_seed${S}_rc_s$s.json" >> $T
    done
  done
  sbatch --dependency=afterok$IDS --constraint=80g --job-name=norc_planner_obst_seed$S --export=ALL,TASKS=$T,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
done
