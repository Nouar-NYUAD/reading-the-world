#!/bin/bash
#SBATCH --job-name=dreamer_smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/dreamerv3
D=/scratch/$USER/carracing/results/dreamerv3/smoke; mkdir -p $D; rm -f $D/test_rc.jsonl
cd /scratch/$USER/dreamerv3
[ -f $D/train/ckpt/latest ] || python dreamerv3/main.py --logdir $D/train --configs dmc_vision debug --task dmc_cup_catch --run.steps 3000 --run.save_every 10 2>&1 | tail -5
ls $D/train/ckpt
python dreamerv3/main.py --logdir $D/eval_rc --configs dmc_vision debug --task bic_rc --script eval_only --run.from_checkpoint $D/train/ckpt/$(cat $D/train/ckpt/latest) --run.envs 1 --run.steps 2100 --env.bic.out $D/test_rc.jsonl --env.bic.n 2 2>&1 | tail -3
cat $D/test_rc.jsonl
python - <<PY
import sys; sys.path.insert(0, "/scratch/$USER/carracing/lunar")
import os; os.environ["MUJOCO_GL"] = "egl"
import bic_common as L
env = L.make_env(); s, _ = env.reset(seed=1000000); print("our env seed 1000000 initial state", s[:4])
from dm_control import suite
import numpy as np
e = suite.load("ball_in_cup", "catch", task_kwargs={"random": 0}); e.task._random = np.random.RandomState(1000000); e.reset()
print("dreamer-side initial qpos", e.physics.data.qpos)
PY
echo smoke done
