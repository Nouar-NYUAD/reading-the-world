#!/bin/bash
# Random-init DINOv2 control at the learning rate chosen by the sweep (jobs/submit_dinorand_sweep.sh), on the validation
# R^2 of training seed 0 (training-colour held-out episodes, mean over the state variables; CarRacing: on-road frames):
#   CarRacing 3e-5 (0.80; 1e-4 0.79, 1e-5 0.73), LunarLander 1e-4 (0.78; 0.74, 0.64),
#   Reacher 1e-4 (0.528; 3e-5 0.528, 1e-5 0.51), Ball-in-Cup 1e-5 (0.15; 1e-4 and 3e-5 0.00).
# The sweep's settings (gradient-norm clip 1.0, three times the epochs, CarRacing warm-up + cosine schedule), training
# seeds 0-2 and the controllers, otherwise exactly as jobs/submit_dinorand.sh. Seed 0's reader is the sweep's own
# (games_dino.sbatch skips a reader whose metrics.json exists; CarRacing: no reader job for seed 0). A game's seeds run
# one after another (GPU budget). Time limits about 3x the expected run time, so the jobs can backfill.
# Login node: only sbatch calls.
# (Run after a smoke test of the new options on Slurm; the smoke tests are not part of the release.)
# -> games: results/<R>/readers/dinorand_lr<tag>[_seed<S>], results/<R>/dinorand_lr<tag>/planner_...;
#    CarRacing: results/vlmft/dinorand_lr3e5_obst_nz[_seed<S>], students results/seeds/obst/ob_dinorand_lr3e5nz_wmpriv_...
set -e
cd /scratch/$USER/carracing
for g in ll:1e-4:6:8 rc:1e-4:12:3 bic:1e-5:6:3; do      # game : lr : epochs : time limit (hours)
  IFS=: read G LR EP H <<< "$g"; DN=dinorand_lr$(echo $LR | tr -d -); P=""
  for S in 0 1 2; do
    P=$(sbatch --parsable ${P:+--dependency=afterany:$P} --time=$H:00:00 --job-name=${DN}_${G}_s$S \
      --export=ALL,GAME=${G}_common,SEED=$S,DNAME=$DN,DINO_RANDOM_INIT=1,LR=$LR,CLIP=1.0,EPOCHS=$EP jobs/games_dino.sbatch)
    echo "${DN}_${G}_s$S $P"
  done
done
LR=3e-5; DN=dinorand_lr3e5
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); N=${DN}_obst_nz$SX; ENC=dinostate:results/vlmft/$N
  if [ $S = 0 ]; then
    D=""; echo "reader $N: the sweep's"
  else
    D=$(sbatch --parsable --constraint=80g --time=4:00:00 --job-name=${DN}_rd_obst_seed$S --export=ALL,ARCH=dino,EPOCHS=12,NAME=$N,P_NOISE=0.3,P_RC=0.5,SEED=$S,DINO_RANDOM_INIT=1,DINO_INIT_SEED=$S,LR=$LR,CLIP=1.0,SCHED=onecycle jobs/obst_reader.sbatch)
    echo "reader $N $D"
  fi
  G=$(sbatch --parsable ${D:+--dependency=afterok:$D} --constraint=80g --time=4:00:00 --job-name=ob_dag_${DN}_seed$S --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_${DN}nz_wmpriv_seed$S,N_TRACKS=20,PAR=4,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
  echo "dagger $G"
  echo "student tests $(sbatch --parsable --dependency=afterok:$G --constraint=80g --time=2:00:00 --job-name=st_${DN}_seed$S --export=ALL,TASKS=jobs/tasks_st_${DN}_seed$S.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch)"
done
