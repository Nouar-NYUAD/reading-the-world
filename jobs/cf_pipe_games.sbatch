#!/bin/bash
# What-if with our whole method from pixels (lunar/cf_pipeline.py) on LunarLander, Reacher, Ball-in-Cup: collect the
# moved / faster scenes once per game (30 held-out episodes x 10 moments), then score the world model from the
# simulator state (oracle) and from every reader's read state (VLM / CNN, training seeds 0-2; Gemma if present).
# -> results/counterfactual/pipe_<root>.npz, pipe_<root>_scores.json
#SBATCH --job-name=cf_pipe_games
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
for GAME in ll_common rc_common bic_common; do
  source jobs/games_env.sh
  P=results/counterfactual/pipe_$R.npz
  [ -f $P ] || python $SNAP/cf_pipeline.py collect --out $P
  RS="$VLM $CNN"
  for x in vlm_seed1 cnn_seed1 vlm_seed2 cnn_seed2 gemma_seed0 gemma_seed1 gemma_seed2; do
    [ -f results/$R/readers/$x/reader.json ] && [ -f results/$R/readers/$x/metrics.json ] && RS="$RS $x"
  done
  echo "$(date) $GAME readers: $RS"
  python $SNAP/cf_pipeline.py score --pairs $P --wm $WM0 --readers $RS
done
echo "$(date) finished"
