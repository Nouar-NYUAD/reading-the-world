#!/bin/bash
# Official DreamerV3 (commit e01491f) on LunarLander / Reacher / CarRacing-with-obstacles from pixels with OUR protocol
# (dreamer/games.py -> embodied/envs/games.py): configs dmc_vision + SIZE (size50m), task games_<G>_train, STEPS decisions
# (default 5e5), training seed SEED; then evaluation on our TEST seeds, training and unseen colours.
# G = lunar | reacher | carobst -> results/dreamerv3/<G>_<SIZE>_seed<S>/{train, test_std.jsonl, test_rc.jsonl}
#SBATCH --job-name=dreamer_games
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=96:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl SDL_VIDEODRIVER=dummy XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 PYTHONWARNINGS=ignore
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/dreamerv3
G=${G:?lunar|reacher|carobst}; S=${SEED:-0}; SIZE=${SIZE:-size50m}; STEPS=${STEPS:-5e5}
case $G in lunar) N=30; EV=16000;; reacher) N=30; EV=1700;; carobst) N=20; EV=5300;; *) exit 1;; esac
# AUG=1: trained with our colour augmentation (half of the training episodes in random scene colours)
TM=$([ "${AUG:-0}" = 1 ] && echo trainaug || echo train); AX=$([ "${AUG:-0}" = 1 ] && echo _aug || true)
D=/scratch/$USER/carracing/results/dreamerv3/${G}_${SIZE}${AX}_seed$S; mkdir -p $D
cd /scratch/$USER/dreamerv3
echo "$(date) node $(hostname) game $G seed $S size $SIZE steps $STEPS"; nvidia-smi -L
if [ ! -f $D/train_done ]; then
  python dreamerv3/main.py --logdir $D/train --configs dmc_vision $SIZE --task games_${G}_$TM --seed $S \
      --run.steps $STEPS ${EXTRA}
  touch $D/train_done
fi
for t in std rc; do
  rm -f $D/test_$t.jsonl
  python dreamerv3/main.py --logdir $D/eval_$t --configs dmc_vision $SIZE --task games_${G}_$t --script eval_only \
      --run.from_checkpoint $D/train/ckpt/$(cat $D/train/ckpt/latest) --run.envs 1 --run.steps $EV \
      --env.games.out $D/test_$t.jsonl --env.games.n $N --seed $S
  python - <<PY
import json, numpy as np
E = {}
for l in open("$D/test_$t.jsonl"): e = json.loads(l); E.setdefault(e["seed"], e)
E = [E[k] for k in sorted(E)][:$N]
ok = [e["landed"] for e in E if e["landed"] is not None]
print("$G $t", len(E), "episodes: return %.1f" % np.mean([e["ret"] for e in E]), "success %.2f" % np.mean(ok) if ok else "")
PY
done
echo "$(date) finished"
