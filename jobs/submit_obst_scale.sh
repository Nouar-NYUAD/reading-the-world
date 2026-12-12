#!/bin/bash
# CarRacing with obstacles, how much data does our method need? For a fraction F of the 270 training episodes
# (first N = F x 270): VLM (Qwen) and CNN readers on those episodes with the SAME number of gradient steps as the main
# readers (epochs / F), the DAgger student whose planner teacher uses a world model on the same N episodes
# (--n_pool_eps N), then the test tracks 10-29 in training and unseen colours. -> results/scale/obst/
set -e
S=${SEED:-0}; SX=$([ $S = 0 ] || echo _seed$S)          # SEED: training seed (0 = the first runs)
cd /scratch/$USER/carracing
mkdir -p results/scale/obst
for F in 0.1 0.25 0.5; do
  N=$(python3 -c "print(int(round($F * 270)))")
  EV=$(python3 -c "print(int(round(4 / $F)))"); EC=$(python3 -c "print(int(round(10 / $F)))")
  for A in vlm cnn; do
    if [ $A = vlm ]; then NAME=qwen2b_obst_nz_f$F$SX; EP=$EV; ENC=vlmstate:results/vlmft/$NAME; TAG=ob_vlmnz_f$F$SX
    else NAME=cnn_obst_nz_f$F$SX; EP=$EC; ENC=cnnstate:results/vlmft/$NAME; TAG=ob_cnnnz_f$F$SX; fi
    R=$(sbatch --parsable --constraint=80g --job-name=sc_rd_${A}_f$F$SX --export=ALL,ARCH=$A,EPOCHS=$EP,NAME=$NAME,P_NOISE=0.3,FRAC=$F,SEED=$S jobs/obst_reader.sbatch)
    D=$(sbatch --parsable --dependency=afterok:$R --constraint=80g --job-name=sc_dag_${A}_f$F$SX --export=ALL,TSEED=$S,CR_OBST=1,ENC=$ENC,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=$TAG,N_TRACKS=20,PAR=4,MAIN_DIR=results/scale/obst,EVAL_RC=1,EXTRA="--pessimism 3 --n_pool_eps $N --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh)
    /scratch/$USER/conda-envs/carracing-vlm/bin/python code/gen_student_tests.py $TAG $ENC results/scale/obst | grep -v -E "noise|blur|shape" > jobs/tasks_sc_$TAG.txt
    sbatch --dependency=afterok:$D --constraint=80g --job-name=sc_st_${A}_f$F$SX --export=ALL,TASKS=jobs/tasks_sc_$TAG.txt,NPAR=5,CR_OBST=1 jobs/gpu_batch.sbatch
    echo "F=$F N=$N $A epochs $EP: reader $R, dagger $D"
  done
done
