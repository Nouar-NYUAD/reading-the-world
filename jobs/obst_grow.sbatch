#!/bin/bash
# CarRacing with obstacles: grow the world-model data with the planner's own experience (model-based RL iteration).
# The planner (simulator state, OBST_PLAN, pool $PREV) drives 40 TRAINING tracks (seeds 2,200,000 + 40*(IT-1) + k),
# its trajectories are appended to the pool -> data/states_truerich_obst_it$IT.npz, and the new planner is scored on
# the 12 TUNING tracks (results/tune_cost/ob_true_it$IT). PREV: previous pool file; NPREV: its number of episodes.
#SBATCH --job-name=ob_grow
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2 CR_OBST=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
D=results/grow_obst/it$IT; mkdir -p $D
OFF=$((2200000 + 40 * (IT - 1)))
seq 0 39 | xargs -P 12 -I{} sh -c "python $SNAP/mpc_drive.py --encoder truerich --states $PREV --dynamics mlp --pessimism 3 --n_pool_eps $NPREV --P 15 --seed_offset $OFF --seeds {} --save_traj $D/traj_{seed}.npz --quiet --out $D/drive_s{}.json | grep -E '^seed|Error'" || true
python "$SNAP/grow_pool.py" $PREV "$D/traj_*.npz" data/states_truerich_obst_it$IT.npz
N=$((NPREV + $(ls $D/traj_*.npz | wc -l)))
seq 100 111 | xargs -P 12 -I{} sh -c "python $SNAP/mpc_drive.py --encoder truerich --states data/states_truerich_obst_it$IT.npz --dynamics mlp --pessimism 3 --n_pool_eps $N --P 15 --seeds {} --quiet --out results/tune_cost/ob_true_it${IT}_s{}.json | grep -E '^seed|Error'" || true
python code/summ_dir.py results/tune_cost ob_true_
echo "pool episodes $N"; echo "$(date) finished"
