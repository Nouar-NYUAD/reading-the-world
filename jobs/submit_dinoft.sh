#!/bin/bash
# Pretrained full fine-tuning arm (revision recheck): the pretrained DINOv2-base with all weights trained and no LoRA
# (DINO_FULL_FT=1), otherwise exactly as the random-init control of jobs/submit_dinorand.sh, so the two differ only in
# the initial weights. Training seeds 0-2, all four tasks, after the smoke test jobs/dinoft_smoke.sbatch passes.
# Games: jobs/games_dino.sbatch with DNAME=dinoft; the seeds of a task run one after another (GPU budget).
# CarRacing: reader -> DAgger student -> student tests (jobs/tasks_st_dinoft_seed<S>.txt). Login node: only sbatch calls.
set -e
cd /scratch/$USER/carracing
SM=$(sbatch --parsable jobs/dinoft_smoke.sbatch); echo "smoke $SM"
for g in ll rc bic; do
  P=""
  for S in 0 1 2; do
    P=$(sbatch --parsable --dependency=afterok:$SM${P:+,afterany:$P} --job-name=dinoft_${g}_s$S \
      --export=ALL,GAME=${g}_common,SEED=$S,DNAME=dinoft,DINO_FULL_FT=1 jobs/games_dino.sbatch)
    echo "dinoft_${g}_s$S $P"
  done
done
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); N=dinoft_obst_nz$SX; ENC=dinostate:results/vlmft/$N
  D=$(sbatch --parsable --dependency=afterok:$SM --constraint=80g --job-name=dinoft_rd_obst_seed$S --export=ALL,ARCH=dino,EPOCHS=4,NAME=$N,P_NOISE=0.3,P_RC=0.5,SEED=$S,DINO_FULL_FT=1 jobs/obst_reader.sbatch)
  echo "reader $N $D"
  G=$(sbatch --parsable --dependency=afterok:$D --constraint=80g --job-name=ob_dag_dinoft_seed$S --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_dinoftnz_wmpriv_seed$S,N_TRACKS=20,PAR=4,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
  echo "dagger $G"
  echo "student tests $(sbatch --parsable --dependency=afterok:$G --constraint=80g --job-name=st_dinoft_seed$S --export=ALL,TASKS=jobs/tasks_st_dinoft_seed$S.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch)"
done
