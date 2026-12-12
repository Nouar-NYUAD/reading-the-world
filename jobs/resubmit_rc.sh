#!/bin/bash
# Reacher seed repeats on 80 GB A100s (the 3-frame VLM reader ran out of memory on a 40 GB card), with their DAgger
# students; then the old jobs are cancelled (replacement first). Also resubmits the video job.
set -e
V=$(sbatch --parsable jobs/video.sbatch); echo "video $V"
for S in 1 2; do
  R=$(sbatch --parsable --constraint=80g --job-name=seed_rc_$S --export=ALL,GAME=rc_common,SEED=$S jobs/seed_ll.sbatch)
  echo "seed_rc_$S $R"
  for r in vlm cnn; do
    sbatch --dependency=afterok:$R --constraint=80g --job-name=rc_dg_${r}_seed$S --export=ALL,TAG=${r}_wmpriv_seed$S,TEACHER=planner_true,STATE=reader:results/reacher/readers/${r}_seed$S,TSEED=$S,MAIN_DIR=results/seeds/reacher,PL="--wm results/reacher/wm_seed$S.pt --P 15 --lam 3" jobs/rc_dagger.sbatch
  done
done
scancel 19740338 19740340 19740342 19740353 19740355 19740357
squeue -u $USER -h -o "%i %j %T %R" | grep -i "rc_\|video"
