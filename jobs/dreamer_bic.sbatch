#!/bin/bash
# Official DreamerV3 (github.com/danijar/dreamerv3, commit e01491f) on DMC Ball-in-Cup Catch from pixels:
# configs dmc_vision + SIZE (default size50m), task dmc_cup_catch, STEPS env steps (default 5e5), training seed SEED.
# Then evaluation on OUR 30 test seeds (1,000,000+), training colours and unseen colours (dreamer/bic.py), eval policy.
#SBATCH --job-name=dreamer_bic
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=96:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/dreamerv3
S=${SEED:-0}; SIZE=${SIZE:-size50m}; STEPS=${STEPS:-5e5}
# AUG=1: trained with our colour augmentation on our Ball-in-Cup env (task bic_trainaug: same suite task, random
# seeds, half of the episodes in random scene colours); otherwise DreamerV3's own dmc_cup_catch
TT=$([ "${AUG:-0}" = 1 ] && echo bic_trainaug || echo dmc_cup_catch); AX=$([ "${AUG:-0}" = 1 ] && echo _aug || true)
D=/scratch/$USER/carracing/results/dreamerv3/bic_${SIZE}${AX}_seed$S; mkdir -p $D
cd /scratch/$USER/dreamerv3
echo "$(date) node $(hostname) seed $S size $SIZE steps $STEPS"; nvidia-smi -L
if [ ! -f $D/train_done ]; then
  python dreamerv3/main.py --logdir $D/train --configs dmc_vision $SIZE --task $TT --seed $S \
      --run.steps $STEPS ${EXTRA}
  touch $D/train_done
fi
for t in std rc; do
  rm -f $D/test_$t.jsonl
  python dreamerv3/main.py --logdir $D/eval_$t --configs dmc_vision $SIZE --task bic_$t --script eval_only \
      --run.from_checkpoint $D/train/ckpt/$(cat $D/train/ckpt/latest) --run.envs 1 --run.steps 31000 --env.bic.out $D/test_$t.jsonl --seed $S
  python - <<PY
import json, numpy as np
E = {}
for l in open("$D/test_$t.jsonl"): e = json.loads(l); E.setdefault(e["seed"], e)
E = [E[k] for k in sorted(E)][:30]
print("$t", len(E), "episodes: return %.1f, ball in cup at the end %.2f" % (np.mean([e["ret"] for e in E]), np.mean([e["landed"] for e in E])))
PY
done
echo "$(date) finished"
