#!/bin/bash
# CarRacing with obstacles, readers trained with moved scenes (SEED): the reader what-if (blocks mirrored on the test
# tracks, code/cf_reader_obst.py) and the whole-method what-if (code/cf_pipe_obst.py, same changed scenes as the main
# test) for this seed's moved-scene readers.
# -> results/counterfactual/obst_reader_<name>.json, results/counterfactual/pipe_obst_cfaug_seed<S>_scores.json
#SBATCH --job-name=obst_cfaug_score
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 CR_OBST=1 SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
S=${SEED:?seed}; SX=$([ $S = 0 ] || echo _seed$S)
C=results/counterfactual
EV=vlmstate:results/vlmft/qwen2b_obst_nz_cfaug$SX; EC=cnnstate:results/vlmft/cnn_obst_nz_cfaug$SX
for e in $EV $EC; do
  n=$(basename ${e#*:})
  [ -f $C/obst_reader_$n.json ] || python $SNAP/cf_reader_obst.py --encoder $e --out $C/obst_reader_$n.json | grep -E "corr|sign" | head -3
done
OMP_NUM_THREADS=16 python $SNAP/cf_pipe_obst.py score --pairs $C/pipe_obst.npz --readers $EV $EC --threads 16 \
    --out $C/pipe_obst_cfaug_seed${S}_scores.json | tail -12
echo "$(date) finished"
