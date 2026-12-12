#!/bin/bash
# CarRacing with obstacles: the planner + learned terminal value (TD-MPC style), training seed SEED. Planner as in the
# main runs (MLP world model of that seed, pessimism 3, P 15, pool of 300 episodes). (1) critic: dream.py with the
# planner's world model and pessimism (critic.pt); (2) SEED 0 only: the value weight w in {0, 0.3, 1, 3} chosen on the
# tuning tracks 100-105 with the simulator state -> results/value_obst/choice_w.txt (seeds 1-2 use it: submit after
# seed 0); (3) test tracks 10-29: simulator state and the Qwen / CNN readers of that seed, training + unseen colours.
# -> results/value_obst/{tune,main}/ob_{true,vlm,cnn}_value_wm_seed<S>[_rc]_s<k>.json
#SBATCH --job-name=obst_value
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 CR_OBST=1 SDL_VIDEODRIVER=dummy PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
S=${SEED:-0}; SX=$([ $S = 0 ] || echo _seed$S)
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
V=results/value_obst; mkdir -p $V/tune $V/main; AC=$V/ac_seed$S
ST="--states data/states_truerich_obst.npz"
BASE="$ST --dynamics mlp --wm_seed $S --pessimism 3 --n_pool_eps 300 --P 15 --quiet"
add(){ f=$1; shift; o=${@: -1}; grep -q '"ret"' "$o" 2>/dev/null || echo "$*" >> $f; }
run(){ [ -s $1 ] && cat $1 | xargs -P $2 -L 1 sh -c 'python -W ignore '"$SNAP"'/mpc_drive.py "$@" | grep -E "Error" || true' _; rm -f $1; }
echo "$(date) node $(hostname) seed $S"
[ -f $AC/critic.pt ] || OMP_NUM_THREADS=8 python $SNAP/dream.py --out $AC --lam 3 --seed $S $ST --n_pool_eps 300 | tail -2
if [ $S = 0 ]; then
  T=$(mktemp)
  for w in 0 0.3 1 3; do for k in $(seq 100 105); do
    VA=$([ $w = 0 ] || echo "--value $AC/critic.pt --value_w $w")
    add $T --encoder truerich $BASE $VA --seeds $k --out $V/tune/ob_true_w${w}_s$k.json
  done; done
  run $T 12
  python - <<'PY' > $V/choice_w.txt
import glob, json, numpy as np
res = {w: [e["ret"] for f in glob.glob(f"results/value_obst/tune/ob_true_w{w}_s*.json") for e in json.load(open(f))["episodes"]]
       for w in ("0", "0.3", "1", "3")}
ok = {w: np.mean(v) for w, v in res.items() if len(v) == 6}
print(max(ok, key=ok.get), json.dumps({w: [round(float(np.mean(v)), 1), len(v)] for w, v in res.items() if v}))
PY
fi
W=$(cut -d" " -f1 $V/choice_w.txt); echo "value weight (seed-0 tuning): $(cat $V/choice_w.txt)"
VA=$([ "$W" = 0 ] || echo "--value $AC/critic.pt --value_w $W")
T=$(mktemp); TR=$(mktemp)
for k in $(seq 10 29); do
  add $T --encoder truerich $BASE $VA --seeds $k --out $V/main/ob_true_value_wm_seed${S}_s$k.json
  for pair in "vlm:vlmstate:results/vlmft/qwen2b_obst_nz$SX" "cnn:cnnstate:results/vlmft/cnn_obst_nz$SX"; do
    t=${pair%%:*}; e=${pair#*:}
    add $TR --encoder $e $BASE $VA --seeds $k --out $V/main/ob_${t}_value_wm_seed${S}_s$k.json
    add $TR --encoder $e $BASE $VA --recolour --seeds $k --out $V/main/ob_${t}_value_wm_seed${S}_rc_s$k.json
  done
done
run $T 12; run $TR 6
echo "$(date) finished"
