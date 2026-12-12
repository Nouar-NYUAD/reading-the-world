#!/bin/bash
# DINOv2 readers on all four tasks, training seeds 0-2 (run on the login node: only sbatch calls).
# Games: jobs/games_dino.sbatch (reader + planner with the first settings + what-if).
# CarRacing: reader (obst_reader.sbatch, ARCH=dino, as the main noise-trained readers), then (a) the planner (world model
# of that seed, main settings) on test tracks 10-29, (b) the DAgger student (as the Gemma / Qwen students) and its tests
# (task lists made by code/gen_student_tests.py beforehand: jobs/tasks_st_dino_seed<S>.txt), (c) the what-if scoring.
set -e
cd /scratch/$USER/carracing
for g in ll rc bic; do for S in 0 1 2; do
  echo "dino_${g}_s$S $(sbatch --parsable ${DEP:+--dependency=afterok:$DEP} --job-name=dino_${g}_s$S --export=ALL,GAME=${g}_common,SEED=$S jobs/games_dino.sbatch)"
done; done
O=results/dino/obst; mkdir -p $O
for S in 0 1 2; do
  SX=$([ $S = 0 ] || echo _seed$S); N=dino_obst_nz$SX; ENC=dinostate:results/vlmft/$N
  D=$(sbatch --parsable ${DEP:+--dependency=afterok:$DEP} --constraint=80g --job-name=dino_rd_obst_seed$S --export=ALL,ARCH=dino,EPOCHS=4,NAME=$N,P_NOISE=0.3,P_RC=0.5,SEED=$S jobs/obst_reader.sbatch)
  echo "reader $N $D"
  T=jobs/tasks_obst_dino_seed$S.txt; : > $T
  for s in $(seq 10 29); do
    echo "mpc_drive.py --encoder $ENC --states data/states_truerich_obst.npz --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --seeds $s --quiet --out $O/ob_dino_wm_seed${S}_s$s.json" >> $T
    echo "mpc_drive.py --encoder $ENC --states data/states_truerich_obst.npz --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --recolour --seeds $s --quiet --out $O/ob_dino_wm_seed${S}_rc_s$s.json" >> $T
  done
  sbatch --dependency=afterok:$D --constraint=80g --job-name=dino_planner_obst_seed$S --export=ALL,TASKS=$T,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
  sbatch --dependency=afterok:$D --constraint=80g --job-name=dino_score_obst_seed$S --export=ALL,SEED=$S jobs/obst_dino_score.sbatch
  G=$(sbatch --parsable --dependency=afterok:$D --constraint=80g --job-name=ob_dag_dino_seed$S --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_dinonz_wmpriv_seed$S,N_TRACKS=20,PAR=4,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
  sbatch --dependency=afterok:$G --constraint=80g --job-name=st_dino_seed$S --export=ALL,TASKS=jobs/tasks_st_dino_seed$S.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
done
