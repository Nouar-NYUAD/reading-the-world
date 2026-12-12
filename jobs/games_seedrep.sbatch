#!/bin/bash
# Training-seed repeats (SEED = 1, 2) of the improved methods for one game (GAME; settings in jobs/games_env.sh), with
# the settings chosen for seed 0 on the tuning seeds (no new tuning):
#  planner: results/<R>/fix/choice_planner.txt (world model kind, P, candidates, lam); its world model retrained with
#           this seed (one-step: results/<R>/wm_seed<S>.pt; multi-step: train_wm --ms 10 --seed S), velocity fusion
#           fitted for this seed's readers and used if seed 0's tuning chose it;
#  imagination actor: results/<R>/imag/choice.txt (world model, lam, H, snapshot), retrained with this seed.
# Readers: results/<R>/readers/{VLM,CNN}_seed<S>. 30 TEST seeds, simulator state + both readers, std + recoloured.
# -> results/seeds/<R>/fix/, results/seeds/<R>/imag/
#SBATCH --job-name=games_seedrep
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
S=${SEED:?seed}
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
# add a drive task to file $1 unless its output (last argument) already holds an episode (re-runs fill only the gaps)
add(){ f=$1; shift; o=${@: -1}; grep -q '"ret"' "$o" 2>/dev/null || echo "$*" >> $f; }
# simulator-state runs: many in parallel; read-state runs load a VLM each: at most 6 at once (16 ran out of GPU memory)
run(){ [ -s $1 ] && cat $1 | xargs -P $2 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _; rm -f $1; }
F=results/$R/fix; I=results/$R/imag; O=results/seeds/$R; mkdir -p $O/fix $O/imag $O/models
W1=results/$R/wm_seed$S.pt
RV=${VLM%2}_seed$S; RC=${CNN%2}_seed$S                 # lunar: vlm2 -> vlm_seed<S>
echo "$(date) node $(hostname) game $GAME seed $S readers $RV $RC"
for x in $W1 results/$R/readers/$RV/metrics.json results/$R/readers/$RC/metrics.json $F/choice_planner.txt $I/choice.txt; do
  [ -f $x ] || { echo "missing $x"; exit 1; }
done
# ---------------- planner
read -r _ WMC _ P _ NC _ LAM <<< "$(cat $F/choice_planner.txt)"
case "$WMC" in
  *wm_ms10.pt) WMS=$O/models/wm_ms10_seed$S.pt; [ -f $WMS ] || python $SNAP/ll_plan.py train_wm --data $DATA --ms 10 --seed $S --ms_val $VAL --out $WMS | grep -E "open-loop|saved";;
  *wm_ms25.pt) WMS=$O/models/wm_ms25_seed$S.pt; [ -f $WMS ] || python $SNAP/ll_plan.py train_wm --data $DATA --ms 25 --seed $S --ms_val $VAL --out $WMS | grep -E "open-loop|saved";;
  *) WMS=$W1;;
esac
PB="--wm $WMS --P $P --n_cand $NC --lam $LAM"; echo "planner (seed-0 choice $(cat $F/choice_planner.txt)): $PB"
T=$(mktemp); TR=$(mktemp)
for k in $(seq 0 29); do add $T --controller planner $PB --seeds $k --out $O/fix/planner_true_seed${S}_s$k.json; done
for pair in "$VLM:$RV" "$CNN:$RC"; do
  r0=${pair%%:*}; r=${pair##*:}
  FU=$(python - "$r0" "$R" <<'PY'
import glob, json, sys, numpy as np
r, R = sys.argv[1], sys.argv[2]
m = lambda t: np.mean([e["ret"] for f in glob.glob(f"results/{R}/fix/tune/{r}_{t}_s*.json") for e in json.load(open(f))["episodes"]])
print("yes" if m("newfuse") > m("new") else "")
PY
)
  FA=""
  if [ -n "$FU" ]; then
    [ -f $O/models/fuse_$r.npz ] || python $SNAP/vel_fuse.py --reader results/$R/readers/$r --out $O/models/fuse_$r.npz
    FA="--fuse $O/models/fuse_$r.npz"
  fi
  t=${r%_seed*}
  for k in $(seq 0 29); do
    add $TR --controller planner $PB --state reader:results/$R/readers/$r $FA --seeds $k --out $O/fix/planner_${t}_seed${S}_s$k.json
    add $TR --controller planner $PB --state reader:results/$R/readers/$r $FA --recolour --seeds $k --out $O/fix/planner_${t}_seed${S}_rc_s$k.json
  done
done
run $T 16; run $TR 6
# ---------------- imagination actor
C=$(cat $I/choice.txt); CF=$(basename $(dirname $C)); SNAPF=$(basename $C)           # e.g. ms1_lam1_H15, policy_step15000.pt
read -r WK LAMI HI <<< "$(echo $CF | sed -E 's/^(ms[0-9]+)_lam([0-9.]+)_H([0-9]+)$/\1 \2 \3/')"
if [ $WK = ms10 ]; then
  WI=$O/models/wm_ms10_seed$S.pt; [ -f $WI ] || python $SNAP/ll_plan.py train_wm --data $DATA --ms 10 --seed $S --ms_val $VAL --out $WI | grep -E "open-loop|saved"
else WI=$W1; fi
AD=$O/models/imag_${CF}_seed$S
[ -f $AD/policy_final.pt ] || OMP_NUM_THREADS=8 python $SNAP/imagine_ac.py --wm $WI --data $DATA --lam $LAMI --H $HI --vscale $VS \
    --seed $S --out $AD | tail -2
PO=$AD/$SNAPF; echo "actor (seed-0 choice $C): $PO"
T=$(mktemp); TR=$(mktemp)
for k in $(seq 0 29); do
  add $T --controller policy --policy $PO --seeds $k --out $O/imag/actor_true_seed${S}_s$k.json
  for r in $RV $RC; do t=${r%_seed*}
    add $TR --controller policy --policy $PO --state reader:results/$R/readers/$r --seeds $k --out $O/imag/actor_${t}_seed${S}_s$k.json
    add $TR --controller policy --policy $PO --state reader:results/$R/readers/$r --recolour --seeds $k --out $O/imag/actor_${t}_seed${S}_rc_s$k.json
  done
done
run $T 16; run $TR 6
python lunar/summ.py $O/fix; python lunar/summ.py $O/imag
echo "$(date) finished"
