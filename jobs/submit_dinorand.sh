#!/bin/bash
# Random-init DINOv2 control (review: does pretraining matter?): the DINOv2-base architecture with random weights, all
# trained (DINO_RANDOM_INIT=1), otherwise exactly as the pretrained DINOv2 runs of jobs/submit_dino.sh, training seeds 0-2.
# Games: jobs/games_dino.sbatch with DNAME=dinorand (reader + planner with the first settings + what-if).
# CarRacing: reader (obst_reader.sbatch, ARCH=dino) then the DAgger student and its tests on test tracks 10-29
# (training and unseen colours; jobs/tasks_st_dinorand_seed<S>.txt). Login node: only sbatch calls.
set -e
cd /scratch/$USER/carracing
for g in ll rc bic; do for S in 0 1 2; do
  echo "dinorand_${g}_s$S $(sbatch --parsable --job-name=dinorand_${g}_s$S --export=ALL,GAME=${g}_common,SEED=$S,DNAME=dinorand,DINO_RANDOM_INIT=1 jobs/games_dino.sbatch)"
done; done
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); N=dinorand_obst_nz$SX; ENC=dinostate:results/vlmft/$N
  D=$(sbatch --parsable --constraint=80g --job-name=dinorand_rd_obst_seed$S --export=ALL,ARCH=dino,EPOCHS=4,NAME=$N,P_NOISE=0.3,P_RC=0.5,SEED=$S,DINO_RANDOM_INIT=1,DINO_INIT_SEED=$S jobs/obst_reader.sbatch)
  echo "reader $N $D"
  G=$(sbatch --parsable --dependency=afterok:$D --constraint=80g --job-name=ob_dag_dinorand_seed$S --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_dinorandnz_wmpriv_seed$S,N_TRACKS=20,PAR=4,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
  echo "dagger $G"
  echo "student tests $(sbatch --parsable --dependency=afterok:$G --constraint=80g --job-name=st_dinorand_seed$S --export=ALL,TASKS=jobs/tasks_st_dinorand_seed$S.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch)"
done
