#!/bin/bash
# LunarLander evaluation of the controllers themselves on the 30 TEST seeds (standard + recoloured):
# expert (simulator state), planner on the simulator state, planner on the VLM- and CNN-read state.
#SBATCH --job-name=ll_eval
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
PL="--wm results/lunar/wm_mlp_v2.pt --P 15 --lam 10"; O=results/lunar/main; mkdir -p $O
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller expert --seeds $k --out $O/expert_s$k.json" >> $T
  echo "--controller planner $PL --seeds $k --out $O/planner_true_s$k.json" >> $T
  for r in vlm cnn; do
    echo "--controller planner $PL --state reader:results/lunar/readers/$r --seeds $k --out $O/planner_${r}_s$k.json" >> $T
    echo "--controller planner $PL --state reader:results/lunar/readers/$r --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P ${PAR:-6} -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive "$@" | grep -E "^seed|Error"' _ || true
rm -f $T
echo "$(date) finished"
