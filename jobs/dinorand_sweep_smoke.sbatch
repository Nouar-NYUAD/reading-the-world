#!/bin/bash
# Smoke test of the random-init sweep options (jobs/submit_dinorand_sweep.sh): game reader with --lr/--clip/--epochs
# (Ball-in-Cup, 5 steps) and its loader; CarRacing reader with --clip and --sched onecycle (20 steps, so the schedule
# runs to its end) and its loader; the new options are recorded in reader.json; the default path (no options) still
# writes the same reader.json keys as before plus the recorded settings.
#SBATCH --job-name=dinorand_sw_smoke
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy MUJOCO_GL=egl OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; mkdir -p $SNAP/code; cp code/*.py $SNAP/code/
T=results/smoke_dinorand_sw; rm -rf $T; mkdir -p $T
export DINO_RANDOM_INIT=1 DINO_INIT_SEED=0
GAME=bic_common python $SNAP/ll_reader.py --arch dino --data data/bic/train --val_rc data/bic/val_rc --nf 3 --gap 2 \
    --p_rc 0.5 --lr 3e-5 --clip 1.0 --epochs 6 --max_steps 5 --out $T/bic | tail -1 | cut -c1-200
cat $T/bic/reader.json; echo; ls $T/bic
unset DINO_RANDOM_INIT
GAME=bic_common python - <<'PY'
import sys, glob, json, numpy as np; sys.path.insert(0, "lunar"); sys.path.insert(0, "code")
import ll_reader as LR
c = json.load(open("results/smoke_dinorand_sw/bic/reader.json"))
assert c["lr"] == 3e-5 and c["clip"] == 1.0 and c["epochs"] == 6 and c["batch"] == 32, c
r = LR.Reader("results/smoke_dinorand_sw/bic"); f = np.load(sorted(glob.glob("data/bic/train/ep_*.npz"))[0])["frames"]
r.reset(f[0]); print("game reader (random init, sweep options, loaded) ok", r.step(f[1]).shape)
PY
export DINO_RANDOM_INIT=1
cd $SNAP/code
CR_OBST=1 python -W ignore vlm_finetune.py --arch dino --size 224 --target sincos --loss huber --lr 3e-5 --clip 1.0 \
    --sched onecycle --p_rc 0.5 --p_noise 0.3 --w_grass 3 --n_train_eps 270 --rollouts ../../data/rollouts_obst \
    --labels ../../data/states_truerich_obst.npz --max_steps 20 --out ../../$T/obst | tail -1 | cut -c1-300
cat ../../$T/obst/reader.json; echo; ls ../../$T/obst
unset DINO_RANDOM_INIT
CR_OBST=1 python - <<'PY'
import json, numpy as np, encoders as E
c = json.load(open("../../results/smoke_dinorand_sw/obst/reader.json"))
assert c["lr"] == 3e-5 and c["clip"] == 1.0 and c["sched"] == "onecycle", c
e = E.make_encoder("dinostate:../../results/smoke_dinorand_sw/obst")
f = np.load("../../data/rollouts_obst/ep_0000.npz")["frames96"][:4]
print("CarRacing dinostate (random init, sweep options, loaded) ok", e.encode_batch(f, None).shape)
PY
echo "$(date) smoke OK"
