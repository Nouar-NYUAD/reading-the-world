#!/bin/bash
# Gemma 4 reader + DAgger student + tests, training seeds 1 and 2 (same settings as the Qwen seed repeats)
set -e
for S in 1 2; do
  N=gemma4_obst_nz_seed$S
  D=$(sbatch --parsable --constraint=80g --job-name=ob_rd_gemma_seed$S --export=ALL,ARCH=vlm,EPOCHS=4,NAME=$N,P_NOISE=0.3,SEED=$S,REPO=google/gemma-4-E2B-it jobs/obst_reader.sbatch)
  G=$(sbatch --parsable --dependency=afterok:$D --constraint=80g --job-name=ob_dag_gemma_seed$S --export=ALL,CR_OBST=1,ENC=vlmstate:results/vlmft/$N,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_gemmanz_wmpriv_seed$S,N_TRACKS=20,PAR=4,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
  /scratch/$USER/conda-envs/carracing-vlm/bin/python code/gen_student_tests.py ob_gemmanz_wmpriv_seed$S vlmstate:results/vlmft/$N results/seeds/obst > jobs/tasks_st_gemma_seed$S.txt
  sbatch --dependency=afterok:$G --constraint=80g --job-name=st_gemma_seed$S --export=ALL,TASKS=jobs/tasks_st_gemma_seed$S.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
done
squeue -u $USER -h -o "%i %j %T %E" | sort -k2
