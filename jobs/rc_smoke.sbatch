#!/bin/bash
# Reacher smoke test (GPU node for EGL rendering): render + camera check, expert returns, short collect.
#SBATCH --job-name=rc_smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
export PYTHONDONTWRITEBYTECODE=1 GAME=rc_common MUJOCO_GL=egl
mkdir -p results/reacher
python - <<'PY'
import sys, numpy as np, time
sys.path.insert(0, "lunar")
import rc_common as R
from PIL import Image
env = R.make_env(); s, _ = env.reset(seed=1000000); s = R.state(s)
print("obs dim", len(s))
imgs = [R.frame(env), R.frame(env, R.recolour_colours(1000000))]
imgs.append(R.recolour(imgs[0], R.recolour_colours(5)))
R.frame(env)
Image.fromarray(np.concatenate(imgs, 1)).resize((3 * 256, 256), Image.NEAREST).save("results/reacher/frames.png")
for noise in (0.0, 0.1, 0.3, 1.0):
    rets, succ = [], []
    for k in range(10):
        env = R.make_env(); s, _ = env.reset(seed=1000100 + k); s = R.state(s)
        ex = R.Expert(env, np.random.default_rng(k), noise); ret, done = 0.0, False
        while not done:
            s, r, done = R.step(env, ex(s)); ret += r
        rets.append(ret); succ.append(R.success(env, done))
    print(f"expert noise {noise}: return {np.mean(rets):.2f} success {np.mean(succ):.2f}")
env = R.make_env(); s, _ = env.reset(seed=1); ret, done = 0.0, False
while not done:
    s, r, done = R.step(env, env.action_space.sample()); ret += r
print("random return", round(ret, 2))
t = time.time(); [R.frame(env) for _ in range(50)]; print("render s/frame", (time.time() - t) / 50)
PY
python lunar/ll_collect.py --out data/reacher/smoke --seeds 0 1 --seed0 4000000
