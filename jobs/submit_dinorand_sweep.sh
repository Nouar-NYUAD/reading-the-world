#!/bin/bash
# Learning-rate sweep for the random-init DINOv2 control (review: "appropriately controlled training"). Under the
# pretrained recipe (lr 2e-4, no clipping) the random-init reader did not learn (flat loss, R^2 ~ 0). Here, training seed
# 0 only, reader only: lr in {1e-4, 3e-5, 1e-5}, three times the epochs, gradient-norm clipping 1.0; CarRacing also gets
# the games' warm-up + cosine schedule (SCHED=onecycle; its trainer otherwise uses a constant lr).
# The setting is chosen per task on the VALIDATION R^2 (training-colour held-out training episodes; CarRacing: on-road
# frames; mean over the state variables, as Table 4), never on test seeds; then that setting is run with seeds 0-2 and
# the controllers (jobs/submit_dinorand_tuned.sh). All jobs wait for the smoke test. Login node: only sbatch calls.
# -> results/<R>/readers/dinorand_lr<tag> (games), results/vlmft/dinorand_lr<tag>_obst_nz (CarRacing)
set -e
cd /scratch/$USER/carracing
SM=$(sbatch --parsable jobs/dinorand_sweep_smoke.sbatch); echo "smoke $SM"
for LR in 1e-4 3e-5 1e-5; do
  TAG=lr$(echo $LR | tr -d -); DN=dinorand_$TAG
  for g in ll:6 rc:12 bic:6; do G=${g%%:*}; EP=${g##*:}
    echo "${DN}_$G $(sbatch --parsable --dependency=afterok:$SM --job-name=sw_${DN}_$G \
      --export=ALL,GAME=${G}_common,SEED=0,DNAME=$DN,DINO_RANDOM_INIT=1,LR=$LR,CLIP=1.0,EPOCHS=$EP,READER_ONLY=1 jobs/games_dino.sbatch)"
  done
  echo "${DN}_obst $(sbatch --parsable --dependency=afterok:$SM --constraint=80g --job-name=sw_${DN}_obst \
    --export=ALL,ARCH=dino,EPOCHS=12,NAME=${DN}_obst_nz,P_NOISE=0.3,P_RC=0.5,SEED=0,DINO_RANDOM_INIT=1,DINO_INIT_SEED=0,LR=$LR,CLIP=1.0,SCHED=onecycle jobs/obst_reader.sbatch)"
done
