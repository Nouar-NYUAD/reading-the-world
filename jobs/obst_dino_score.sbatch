#!/bin/bash
# CarRacing with obstacles, DINOv2 reader of training seed SEED: the reader what-if (blocks mirrored on the test tracks,
# code/cf_reader_obst.py) and the whole-method what-if (code/cf_pipe_obst.py, the same changed scenes as the main test).
# -> results/counterfactual/obst_reader_dino_obst_nz[_seed<S>].json, results/counterfactual/pipe_obst_dino_seed<S>_scores.json
#SBATCH --job-name=obst_dino_score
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
C=results/counterfactual; n=dino_obst_nz$SX; E=dinostate:results/vlmft/$n
[ -f $C/obst_reader_$n.json ] || python $SNAP/cf_reader_obst.py --encoder $E --out $C/obst_reader_$n.json | grep -E "corr|sign" | head -3
OMP_NUM_THREADS=16 python $SNAP/cf_pipe_obst.py score --pairs $C/pipe_obst.npz --readers $E --threads 16 \
    --out $C/pipe_obst_dino_seed${S}_scores.json | tail -12
echo "$(date) finished"
