#!/bin/bash
# CarRacing with obstacles, training seeds 1, 2 of the multi-step world-model method (as submit_obst_ms.sh for seed 0):
# the planner on the simulator state (world model seed S) and DAgger students with this seed's readers.
set -e
cd /scratch/$USER/carracing
O=results/fix/obst; mkdir -p $O
for S in 1 2; do
  T=jobs/tasks_fix_obst_planner_seed$S.txt; : > $T
  for s in $(seq 10 29); do
    echo "mpc_drive.py --controller cem --dynamics mlp_ms --wm_seed $S --encoder truerich --states data/states_truerich_obst.npz --n_pool_eps 300 --P 15 --pessimism 3 --seeds $s --quiet --out $O/planner_true_mlp_ms_seed${S}_s$s.json" >> $T
  done
  sbatch --constraint=80g --job-name=fix_obst_planner_seed$S --export=ALL,TASKS=$T,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
  for A in vlm cnn; do
    if [ $A = vlm ]; then ENC=vlmstate:results/vlmft/qwen2b_obst_nz_seed$S; else ENC=cnnstate:results/vlmft/cnn_obst_nz_seed$S; fi
    TAG=ob_${A}nz_wmms_seed$S
    D=$(sbatch --parsable --constraint=80g --job-name=fix_dag_${A}_obst_seed$S --export=ALL,CR_OBST=1,ENC=$ENC,DYN=mlp_ms,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=$TAG,N_TRACKS=20,PAR=4,MAIN_DIR=$O,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
    /scratch/$USER/conda-envs/carracing-vlm/bin/python code/gen_student_tests.py $TAG $ENC $O | grep -v -E "noise|blur|shape" > jobs/tasks_fix_$TAG.txt
    sbatch --dependency=afterok:$D --constraint=80g --job-name=fix_st_${A}_obst_seed$S --export=ALL,TASKS=jobs/tasks_fix_$TAG.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
  done
done
