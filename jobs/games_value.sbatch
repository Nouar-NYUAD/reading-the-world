#!/bin/bash
# Planner + learned terminal value (TD-MPC style) for one game (GAME; settings in jobs/games_env.sh) and training seed
# SEED. The planner is the main one (results/<R>/fix/choice_planner.txt: world model, P, candidates, lam; for seeds 1-2
# its world model retrained with that seed, as games_seedrep). (1) critic: imagine_ac.py on that world model with the
# planner's lam (critic.pt); (2) SEED 0 only: the value weight w in {0 (the planner as it is), 0.3, 1, 3} chosen on the
# 12 TUNING seeds with the simulator state -> results/<R>/value/choice_w.txt (seeds 1-2 use it: submit after seed 0);
# (3) 30 TEST seeds, simulator state and both readers (velocity fusion as in the main runs), training + unseen colours.
# -> results/<R>/value/{tune,main}/planner_{true,vlm,cnn}[_seed<S>][_rc]_s<k>.json
#SBATCH --job-name=games_value
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
S=${SEED:-0}; SX=$([ $S = 0 ] || echo _seed$S)
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
add(){ f=$1; shift; o=${@: -1}; grep -q '"ret"' "$o" 2>/dev/null || echo "$*" >> $f; }
run(){ [ -s $1 ] && cat $1 | xargs -P $2 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _; rm -f $1; }
F=results/$R/fix; V=results/$R/value; mkdir -p $V/tune $V/main
read -r _ WMC _ P _ NC _ LAM <<< "$(cat $F/choice_planner.txt)"
if [ $S = 0 ]; then WMS=$WMC
else case "$WMC" in
  *wm_ms10.pt) WMS=results/seeds/$R/models/wm_ms10_seed$S.pt;;
  *wm_ms25.pt) WMS=results/seeds/$R/models/wm_ms25_seed$S.pt;;
  *) WMS=results/$R/wm_seed$S.pt;; esac
fi
[ -f $WMS ] || { echo "missing $WMS"; exit 1; }
PB="--wm $WMS --P $P --n_cand $NC --lam $LAM"
echo "$(date) node $(hostname) game $GAME seed $S planner $PB"
AC=$V/ac$SX
[ -f $AC/critic.pt ] || OMP_NUM_THREADS=8 python $SNAP/imagine_ac.py --wm $WMS --data $DATA --lam $LAM --vscale $VS \
    --seed $S --out $AC | tail -2
if [ $S = 0 ]; then
  T=$(mktemp)
  for w in 0.3 1 3; do for k in $(seq 0 11); do
    add $T --controller planner $PB --value $AC/critic.pt --value_w $w --seed0 1000100 --seeds $k --out $V/tune/true_w${w}_s$k.json
  done; done
  run $T 16
  W0=$(basename $WMC .pt); W0=${W0#wm_}; case "$W0" in mlp*|mlp_v2) W0=ms1;; esac
  R=$R P=$P NC=$NC LAM=$LAM W0=$W0 python - <<'PY' > $V/choice_w.txt
import glob, json, os, numpy as np
R, P, NC, LAM, W0 = (os.environ[k] for k in ("R", "P", "NC", "LAM", "W0"))
m = lambda pat: [e["ret"] for f in glob.glob(pat) for e in json.load(open(f))["episodes"]]
res = {"0": m(f"results/{R}/fix/tune/true_{W0}_P{P}_N{NC}_lam{LAM}_s*.json")}
for w in ("0.3", "1", "3"):
    res[w] = m(f"results/{R}/value/tune/true_w{w}_s*.json")
ok = {w: np.mean(v) for w, v in res.items() if len(v) == 12}
print(max(ok, key=ok.get), json.dumps({w: [round(float(np.mean(v)), 2), len(v)] for w, v in res.items()}))
PY
fi
W=$(cut -d" " -f1 $V/choice_w.txt); echo "value weight (seed-0 tuning): $(cat $V/choice_w.txt)"
VA="--value $AC/critic.pt --value_w $W"
T=$(mktemp); TR=$(mktemp)
for k in $(seq 0 29); do add $T --controller planner $PB $VA --seeds $k --out $V/main/planner_true${SX}_s$k.json; done
for pair in "$VLM:${VLM%2}" "$CNN:${CNN%2}"; do
  r0=${pair%%:*}; t=${pair##*:}; r=$([ $S = 0 ] && echo $r0 || echo ${t}_seed$S)
  FU=$(python - "$r0" "$R" <<'PY'
import glob, json, sys, numpy as np
r, R = sys.argv[1], sys.argv[2]
m = lambda t: np.mean([e["ret"] for f in glob.glob(f"results/{R}/fix/tune/{r}_{t}_s*.json") for e in json.load(open(f))["episodes"]])
print("yes" if m("newfuse") > m("new") else "")
PY
)
  FA=""
  if [ -n "$FU" ]; then
    FZ=$([ $S = 0 ] && echo $F/fuse_$r.npz || echo results/seeds/$R/models/fuse_$r.npz)
    [ -f $FZ ] || python $SNAP/vel_fuse.py --reader results/$R/readers/$r --out $FZ
    FA="--fuse $FZ"
  fi
  for k in $(seq 0 29); do
    add $TR --controller planner $PB $VA --state reader:results/$R/readers/$r $FA --seeds $k --out $V/main/planner_${t}${SX}_s$k.json
    add $TR --controller planner $PB $VA --state reader:results/$R/readers/$r $FA --recolour --seeds $k --out $V/main/planner_${t}${SX}_rc_s$k.json
  done
done
run $T 16; run $TR 6
python lunar/summ.py $V/main
echo "$(date) finished"
