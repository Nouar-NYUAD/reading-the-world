#!/bin/bash
# Planner-side improvements for one game (GAME; settings in jobs/games_env.sh), as bic_fix2 for Ball-in-Cup, all chosen
# on the 12 TUNING seeds, then scored on the 30 TEST seeds:
#  reader velocity fusion (vel_fuse.py) for the VLM and the CNN reader;
#  multi-step world models (train_wm --ms 10 | 25) x planner grid (horizon P x candidates x lam) on the simulator state.
# -> results/<R>/fix/{tune,main}, choice_planner.txt
#SBATCH --job-name=games_fix
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
F=results/$R/fix; TU=$F/tune; O=$F/main; mkdir -p $TU $O
echo "$(date) node $(hostname) game $GAME"
for r in $VLM $CNN; do [ -f $F/fuse_$r.npz ] || python $SNAP/vel_fuse.py --reader results/$R/readers/$r --out $F/fuse_$r.npz; done
for m in 10 25; do
  [ -f $F/wm_ms$m.pt ] || python $SNAP/ll_plan.py train_wm --data $DATA --ms $m --ms_val $VAL --out $F/wm_ms$m.pt | grep -E "open-loop|saved"
done
declare -A WMS=([ms1]=$WM0 [ms10]=$F/wm_ms10.pt [ms25]=$F/wm_ms25.pt)
T=$(mktemp)
for w in ms1 ms10 ms25; do for P in 15 25 35; do for N in 128 256; do for lam in $LAMS; do for k in $(seq 0 11); do
  echo "--controller planner --wm ${WMS[$w]} --P $P --n_cand $N --lam $lam --seed0 1000100 --seeds $k --out $TU/true_${w}_P${P}_N${N}_lam${lam}_s$k.json" >> $T
done; done; done; done; done
cat $T | xargs -P 30 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _
rm -f $T
WM0=$WM0 R=$R python - <<'PY' > $F/choice_planner.txt
import glob, json, os, re, collections, sys, numpy as np
R = os.environ["R"]; F = f"results/{R}/fix"
g = collections.defaultdict(list)
for f in glob.glob(f"{F}/tune/true_*_s*.json"):
    g[re.sub(r"_s\d+\.json$", "", f.split("/")[-1])] += json.load(open(f))["episodes"]
rows = sorted(((np.mean([e["ret"] for e in v]), k, np.mean([e["landed"] for e in v]), len(v)) for k, v in g.items()), reverse=True)
for r, k, l, n in rows:
    print(f"{k:32s} n={n} ret={r:.1f} success={l:.2f}", file=sys.stderr)
m = re.match(r"true_(ms\d+)_P(\d+)_N(\d+)_lam(\d+)", rows[0][1])
wm = {"ms1": os.environ.get("WM0")}.get(m[1]) or f"{F}/wm_{m[1]}.pt"
print(f"--wm {wm} --P {m[2]} --n_cand {m[3]} --lam {m[4]}")
PY
PB=$(cat $F/choice_planner.txt); echo "chosen world model + planner (simulator state, tuning seeds): $PB"
T=$(mktemp)
for r in $VLM $CNN; do for k in $(seq 0 11); do
  echo "--controller planner $PB --state reader:results/$R/readers/$r --seed0 1000100 --seeds $k --out $TU/${r}_new_s$k.json" >> $T
  echo "--controller planner $PB --state reader:results/$R/readers/$r --fuse $F/fuse_$r.npz --seed0 1000100 --seeds $k --out $TU/${r}_newfuse_s$k.json" >> $T
done; done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller planner $PB --seeds $k --out $O/planner_true_s$k.json" >> $T
  for r in $VLM $CNN; do
    FU=$(python - "$r" "$R" <<'PY'
import glob, json, sys, numpy as np
r, R = sys.argv[1], sys.argv[2]
m = lambda t: np.mean([e["ret"] for f in glob.glob(f"results/{R}/fix/tune/{r}_{t}_s*.json") for e in json.load(open(f))["episodes"]])
print(f"--fuse results/{R}/fix/fuse_{r}.npz" if m("newfuse") > m("new") else "")
PY
)
    echo "--controller planner $PB --state reader:results/$R/readers/$r $FU --seeds $k --out $O/planner_${r}_s$k.json" >> $T
    echo "--controller planner $PB --state reader:results/$R/readers/$r $FU --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
