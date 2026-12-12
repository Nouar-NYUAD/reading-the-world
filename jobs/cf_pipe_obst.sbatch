#!/bin/bash
# What-if with our whole method from pixels on CarRacing with obstacles (code/cf_pipe_obst.py): collect the changed
# scenes (held-out episodes 270..299, 20 moments each), then score the planner's and the multi-step world model from
# the simulator state and from every reader (Qwen / CNN, seeds 0-2; Gemma if present).
# -> results/counterfactual/pipe_obst.npz, pipe_obst_scores.json
#SBATCH --job-name=cf_pipe_obst
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 CR_OBST=1 SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
P=results/counterfactual/pipe_obst.npz
[ -f $P ] || python $SNAP/cf_pipe_obst.py collect --per_ep 20 --workers 30 --out $P
RS=""
for r in qwen2b_obst_nz qwen2b_obst_nz_seed1 qwen2b_obst_nz_seed2 gemma4_obst_nz gemma4_obst_nz_seed1 gemma4_obst_nz_seed2; do
  [ -d results/vlmft/$r ] && RS="$RS vlmstate:results/vlmft/$r"
done
for r in cnn_obst_nz cnn_obst_nz_seed1 cnn_obst_nz_seed2; do [ -d results/vlmft/$r ] && RS="$RS cnnstate:results/vlmft/$r"; done
echo "$(date) readers: $RS"
OMP_NUM_THREADS=16 python $SNAP/cf_pipe_obst.py score --pairs $P --readers $RS --threads 16
echo "$(date) finished"
