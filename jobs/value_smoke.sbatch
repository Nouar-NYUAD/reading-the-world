#!/bin/bash
# Smoke test of the planner's terminal value: a short critic training (imagine_ac.py / dream.py) and one short episode of
# each planner with --value (game planner on Ball-in-Cup and LunarLander, CarRacing planner).
#SBATCH --job-name=value_smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; mkdir -p $SNAP/c; cp code/*.py $SNAP/c/
T=results/smoke_value; rm -rf $T; mkdir -p $T
GAME=bic_common python $SNAP/imagine_ac.py --wm results/bic/fix/wm_ms10.pt --data data/bic/train --lam 1 --steps 200 --out $T/bic | tail -1
GAME=bic_common python $SNAP/ll_plan.py drive --controller planner --wm results/bic/fix/wm_ms10.pt --P 25 --n_cand 256 --lam 1 \
    --value $T/bic/critic.pt --value_w 1 --max_dec 40 --seeds 0 --out $T/bic_drive.json | tail -1
GAME=ll_common python $SNAP/imagine_ac.py --wm results/lunar/wm_mlp_v2.pt --data data/lunar/train,data/lunar/extra --lam 10 \
    --vscale 100 --steps 200 --out $T/lunar | tail -1
GAME=ll_common python $SNAP/ll_plan.py drive --controller planner --wm results/lunar/wm_mlp_v2.pt --P 15 --n_cand 128 --lam 10 \
    --value $T/lunar/critic.pt --value_w 1 --state reader:results/lunar/readers/vlm2 --max_dec 40 --seeds 0 --out $T/lunar_drive.json | tail -1
CR_OBST=1 python $SNAP/c/dream.py --out $T/obst --lam 3 --steps 200 --states data/states_truerich_obst.npz --n_pool_eps 300 | tail -1
CR_OBST=1 python -W ignore $SNAP/c/mpc_drive.py --encoder truerich --states data/states_truerich_obst.npz --dynamics mlp --pessimism 3 \
    --n_pool_eps 300 --P 15 --value $T/obst/critic.pt --value_w 1 --seeds 100 --out $T/obst_drive.json | tail -1
echo "$(date) smoke OK"
