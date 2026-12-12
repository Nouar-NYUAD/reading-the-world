#!/bin/bash
#SBATCH --job-name=mj_test
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
export PYTHONDONTWRITEBYTECODE=1
for gl in egl osmesa; do MUJOCO_GL=$gl python - <<PY 2>&1 | tail -2
import gymnasium as gym, numpy as np, time
env = gym.make("Reacher-v5", render_mode="rgb_array", width=128, height=128)
o, _ = env.reset(seed=0); t = time.time()
for _ in range(50): env.step(env.action_space.sample()); f = env.render()
print("$gl ok", f.shape, round(float(f.mean()), 1), "%.4f s/frame" % ((time.time() - t) / 50))
from PIL import Image; Image.fromarray(f).save("results/obst/reacher_$gl.png")
PY
done
