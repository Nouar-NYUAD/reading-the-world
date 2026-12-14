#!/bin/bash
# Frozen DINOv2 control (DINO_FROZEN=1, code/dino_reader.py): the pretrained DINOv2-base unchanged, only the regression head
# trained; otherwise exactly as the LoRA DINOv2 readers of jobs/submit_dino.sh (same lr, epochs, batch, data, augmentation)
# with the controllers of jobs/submit_dinoft.sh. Training seeds 0-2, all four tasks. Time limits about 3x the expected run
# time, so the jobs can backfill. SMOKE=<sbatch file>: every job waits for that smoke test (the smoke tests are not part of
# the release). Login node: only sbatch calls.
# Games: jobs/games_dino.sbatch with DNAME=dinofz. CarRacing: reader -> DAgger student -> student tests
# (jobs/tasks_st_dinofz_seed<S>.txt).
set -e
cd /scratch/$USER/carracing
SM=""; [ -n "${SMOKE:-}" ] && { SM=$(sbatch --parsable $SMOKE); echo "smoke $SM"; }
for g in ll:4 rc:2 bic:2; do      # game : time limit (hours)
  G=${g%%:*}; H=${g##*:}
  for S in 0 1 2; do
    echo "dinofz_${G}_s$S $(sbatch --parsable ${SM:+--dependency=afterok:$SM} --time=$H:00:00 --job-name=dinofz_${G}_s$S \
      --export=ALL,GAME=${G}_common,SEED=$S,DNAME=dinofz,DINO_FROZEN=1 jobs/games_dino.sbatch)"
  done
done
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); N=dinofz_obst_nz$SX; ENC=dinostate:results/vlmft/$N
  D=$(sbatch --parsable ${SM:+--dependency=afterok:$SM} --constraint=80g --time=3:00:00 --job-name=dinofz_rd_obst_seed$S --export=ALL,ARCH=dino,EPOCHS=4,NAME=$N,P_NOISE=0.3,P_RC=0.5,SEED=$S,DINO_FROZEN=1 jobs/obst_reader.sbatch)
  echo "reader $N $D"
  G=$(sbatch --parsable --dependency=afterok:$D --constraint=80g --time=4:00:00 --job-name=ob_dag_dinofz_seed$S --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_dinofznz_wmpriv_seed$S,N_TRACKS=20,PAR=4,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
  echo "dagger $G"
  echo "student tests $(sbatch --parsable --dependency=afterok:$G --constraint=80g --time=2:00:00 --job-name=st_dinofz_seed$S --export=ALL,TASKS=jobs/tasks_st_dinofz_seed$S.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch)"
done
