#!/bin/bash
# Reader counterfactual on LunarLander, Reacher, Ball-in-Cup (lunar/cf_reader.py): render-only interventions on held-out
# episodes, then the VLM and CNN readers of training seeds 0, 1, 2 (Ball-in-Cup: seed 0) -> results/counterfactual/reader_<root>*.
#SBATCH --job-name=cf_rd_games
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 MUJOCO_GL=egl
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
O=results/counterfactual; mkdir -p $O
echo "$(date) node $(hostname)"
for g in "ll_common lunar vlm2 cnn2 vlm_seed1 cnn_seed1 vlm_seed2 cnn_seed2" \
         "rc_common reacher vlm cnn vlm_seed1 cnn_seed1 vlm_seed2 cnn_seed2" \
         "bic_common bic vlm cnn"; do
  set -- $g; G=$1; R=$2; shift 2
  [ -f $O/reader_$R.npz ] || GAME=$G python $SNAP/cf_reader.py collect --pairs $O/reader_$R.npz
  GAME=$G python $SNAP/cf_reader.py score --pairs $O/reader_$R.npz --readers "$@"
done
echo "$(date) finished"
