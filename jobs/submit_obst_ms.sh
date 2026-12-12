#!/bin/bash
# CarRacing with obstacles: the multi-step trained world model (dynamics mlp_ms: GlobalMLP fine-tuned on its own
# 10-step rollouts) in the planner. (1) the planner on the simulator state, test tracks 10-29, one-step vs multi-step
# world model; (2) DAgger students (VLM / CNN reader, main seed-0 readers) taught by the planner with the multi-step
# world model (otherwise as the main students), test tracks 10-29 in training and unseen colours. -> results/fix/obst/
set -e
cd /scratch/$USER/carracing
O=results/fix/obst; mkdir -p $O
T=jobs/tasks_fix_obst_planner.txt; : > $T
for dyn in mlp mlp_ms; do for s in $(seq 10 29); do
  echo "mpc_drive.py --controller cem --dynamics $dyn --encoder truerich --states data/states_truerich_obst.npz --n_pool_eps 300 --P 15 --pessimism 3 --seeds $s --quiet --out $O/planner_true_${dyn}_s$s.json" >> $T
done; done
sbatch --constraint=80g --job-name=fix_obst_planner --export=ALL,TASKS=$T,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
for A in vlm cnn; do
  if [ $A = vlm ]; then ENC=vlmstate:results/vlmft/qwen2b_obst_nz; else ENC=cnnstate:results/vlmft/cnn_obst_nz; fi
  TAG=ob_${A}nz_wmms
  D=$(sbatch --parsable --constraint=80g --job-name=fix_dag_${A}_obst --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp_ms,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=$TAG,N_TRACKS=20,PAR=4,MAIN_DIR=$O,EVAL_RC=1,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15" jobs/dagger_gpu.sh)
  /scratch/$USER/conda-envs/carracing-vlm/bin/python code/gen_student_tests.py $TAG $ENC $O | grep -v -E "noise|blur|shape" > jobs/tasks_fix_$TAG.txt
  sbatch --dependency=afterok:$D --constraint=80g --job-name=fix_st_${A}_obst --export=ALL,TASKS=jobs/tasks_fix_$TAG.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
  echo "$A: dagger $D"
done
