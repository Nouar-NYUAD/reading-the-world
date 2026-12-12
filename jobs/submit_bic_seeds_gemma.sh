#!/bin/bash
# (1) Ball-in-Cup training-seed repeats 1, 2 (world model, VLM and CNN readers, planners; DAgger students; VAE baselines),
#     as the LunarLander / Reacher repeats; (2) Gemma readers on LunarLander, Reacher, Ball-in-Cup, seeds 0-2, batch 8,
#     each followed by its DAgger student (Ball-in-Cup seeds 1, 2 wait for that seed's world model).
set -e
cd /scratch/$USER/carracing
declare -A BS
for S in 1 2; do
  B=$(sbatch --parsable --job-name=seed_bic_$S --export=ALL,GAME=bic_common,SEED=$S jobs/seed_ll.sbatch); BS[$S]=$B
  for r in vlm cnn; do
    sbatch --dependency=afterok:$B --job-name=bic_dg_${r}_seed$S --export=ALL,TAG=${r}_wmpriv_seed$S,TEACHER=planner_true,STATE=reader:results/bic/readers/${r}_seed$S,TSEED=$S,MAIN_DIR=results/seeds/bic,PL="--wm results/bic/wm_seed$S.pt --P 15 --lam 3" jobs/bic_dagger.sbatch
  done
  sbatch --job-name=bic_vae_seed$S --export=ALL,NAME=vae,SEED=$S,MAIN_DIR=results/seeds/bic,VP="--P 15" jobs/bic_vae.sbatch
  sbatch --job-name=bic_vaedr_seed$S --export=ALL,NAME=vaedr,RC=1,SEED=$S,MAIN_DIR=results/seeds/bic,VP="--P 15" jobs/bic_vae.sbatch
done
sub(){ G=$1; S=$2; R=$3; DG=$4; PL=$5; DEP=$6
  J=$(sbatch --parsable ${DEP:+--dependency=afterok:$DEP} --job-name=gm_${R}_seed$S --export=ALL,GAME=$G,SEED=$S jobs/gemma_game.sbatch)
  TS=$([ $S = 0 ] || echo ",TSEED=$S")
  sbatch --dependency=afterok:$J --constraint=80g --job-name=gm_dg_${R}_seed$S \
    --export=ALL,GAME=$G,TAG=gemma_wmpriv_seed$S,TEACHER=planner_true,STATE=reader:results/$R/readers/gemma_seed$S,MAIN_DIR=results/seeds/$R,PL="$PL"$TS $DG
}
for S in 0 1 2; do
  W=$([ $S = 0 ] && echo results/lunar/wm_mlp_v2.pt || echo results/lunar/wm_seed$S.pt)
  sub ll_common $S lunar jobs/lunar_dagger.sbatch "--wm $W --P 15 --lam 10"
  W=$([ $S = 0 ] && echo results/reacher/wm_mlp.pt || echo results/reacher/wm_seed$S.pt)
  sub rc_common $S reacher jobs/rc_dagger.sbatch "--wm $W --P 15 --lam 3"
  W=$([ $S = 0 ] && echo results/bic/wm_mlp.pt || echo results/bic/wm_seed$S.pt)
  sub bic_common $S bic jobs/bic_dagger.sbatch "--wm $W --P 15 --lam 3" ${BS[$S]:-}
done
