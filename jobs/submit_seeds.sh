#!/bin/bash
# Submit the training-seed repeats (seeds 1 and 2) of the main systems. Run from /scratch/$USER/carracing.
set -e
for S in 1 2; do
  # LunarLander / Reacher: world model + readers + planners, then DAgger students (after), VAE baselines
  L=$(sbatch --parsable --job-name=seed_ll_$S --export=ALL,GAME=ll_common,SEED=$S jobs/seed_ll.sbatch)
  R=$(sbatch --parsable --job-name=seed_rc_$S --export=ALL,GAME=rc_common,SEED=$S jobs/seed_ll.sbatch)
  for r in vlm cnn; do
    sbatch --dependency=afterok:$L --job-name=ll_dg_${r}_seed$S --export=ALL,TAG=${r}2_wmpriv_seed$S,TEACHER=planner_true,STATE=reader:results/lunar/readers/${r}_seed$S,TSEED=$S,MAIN_DIR=results/seeds/lunar,PL="--wm results/lunar/wm_seed$S.pt --P 15 --lam 10" jobs/lunar_dagger.sbatch
    sbatch --dependency=afterok:$R --job-name=rc_dg_${r}_seed$S --export=ALL,TAG=${r}_wmpriv_seed$S,TEACHER=planner_true,STATE=reader:results/reacher/readers/${r}_seed$S,TSEED=$S,MAIN_DIR=results/seeds/reacher,PL="--wm results/reacher/wm_seed$S.pt --P 15 --lam 3" jobs/rc_dagger.sbatch
  done
  sbatch --job-name=ll_vae_seed$S --export=ALL,NAME=vae,SEED=$S,MAIN_DIR=results/seeds/lunar jobs/lunar_vae.sbatch
  sbatch --job-name=ll_vaedr_seed$S --export=ALL,NAME=vaedr,RC=1,SEED=$S,MAIN_DIR=results/seeds/lunar jobs/lunar_vae.sbatch
  sbatch --job-name=rc_vae_seed$S --export=ALL,NAME=vae,SEED=$S,MAIN_DIR=results/seeds/reacher,VP="--P 15" jobs/rc_vae.sbatch
  sbatch --job-name=rc_vaedr_seed$S --export=ALL,NAME=vaedr,RC=1,SEED=$S,MAIN_DIR=results/seeds/reacher,VP="--P 15" jobs/rc_vae.sbatch
  # CarRacing with obstacles: noise-trained readers, then DAgger students; VAE baselines
  for a in vlm cnn; do
    if [ $a = vlm ]; then N=qwen2b_obst_nz_seed$S; EP=4; ENC=vlmstate; else N=cnn_obst_nz_seed$S; EP=10; ENC=cnnstate; fi
    D=$(sbatch --parsable --job-name=ob_rd_${a}_seed$S --export=ALL,ARCH=$a,EPOCHS=$EP,NAME=$N,P_NOISE=0.3,SEED=$S jobs/obst_reader.sbatch)
    sbatch --dependency=afterok:$D --job-name=ob_dag_${a}nz_seed$S --export=ALL,CR_OBST=1,ENC=$ENC:results/vlmft/$N,DYN=mlp,STATES=data/states_truerich_obst.npz,TEACHER=planner_true,TAG=ob_${a}nz_wmpriv_seed$S,N_TRACKS=20,PAR=5,MAIN_DIR=results/seeds/obst,EVAL_RC=1,TSEED=$S,EXTRA="--pessimism 3 --n_pool_eps 300 --P 15 --seed $S --wm_seed $S" jobs/dagger_gpu.sh
  done
  sbatch --job-name=ob_vae_seed$S --export=ALL,SEED=$S jobs/obst_vae_seed.sbatch
done
squeue -u $USER -h -o "%i %j %T %E" | sort -k2
