#!/bin/bash
# Gemma 4 reader on LunarLander, Reacher (training seeds 0, 1, 2) and Ball-in-Cup (seed 0), then the DAgger students.
set -e
sub(){ G=$1; S=$2; R=$3; DG=$4; PL=$5
  J=$(sbatch --parsable --job-name=gm_${R}_seed$S --export=ALL,GAME=$G,SEED=$S jobs/gemma_game.sbatch)
  TS=$([ $S = 0 ] || echo ",TSEED=$S")
  sbatch --dependency=afterok:$J --constraint=80g --job-name=gm_dg_${R}_seed$S \
    --export=ALL,GAME=$G,TAG=gemma_wmpriv_seed$S,TEACHER=planner_true,STATE=reader:results/$R/readers/gemma_seed$S,MAIN_DIR=results/seeds/$R,PL="$PL"$TS $DG
}
for S in 0 1 2; do
  W=$([ $S = 0 ] && echo results/lunar/wm_mlp_v2.pt || echo results/lunar/wm_seed$S.pt)
  sub ll_common $S lunar jobs/lunar_dagger.sbatch "--wm $W --P 15 --lam 10"
  W=$([ $S = 0 ] && echo results/reacher/wm_mlp.pt || echo results/reacher/wm_seed$S.pt)
  sub rc_common $S reacher jobs/rc_dagger.sbatch "--wm $W --P 15 --lam 3"
done
sub bic_common 0 bic jobs/bic_dagger.sbatch "--wm results/bic/wm_mlp.pt --P 15 --lam 3"
squeue -u $USER -h -o "%i %j %T %E" | sort -k2
