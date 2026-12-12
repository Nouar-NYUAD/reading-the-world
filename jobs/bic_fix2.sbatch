#!/bin/bash
# Ball-in-Cup improvements (GAME=bic_common), selected on the 12 TUNING seeds only, then scored on the 30 TEST seeds:
#  fix 1: reader velocity fusion (vel_fuse.py), fitted for the VLM and the CNN reader on episodes they did not train on;
#  fix 3: wider planner search on the simulator state: horizon P x candidates x data-support lam;
#  fix 4: world model fine-tuned on its own chained predictions (ll_plan.py train_wm --ms 10 | 25), chosen with fix 3.
# -> results/bic/fix/{tune,main}; the chosen settings in results/bic/fix/choice.json.
#SBATCH --job-name=bic_fix2
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 GAME=bic_common OMP_NUM_THREADS=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
F=results/bic/fix; TU=$F/tune; O=$F/main; mkdir -p $TU $O
echo "$(date) node $(hostname)"
# fix 1: fusion weights for both readers
for r in vlm cnn; do python $SNAP/vel_fuse.py --reader results/bic/readers/$r --out $F/fuse_$r.npz; done
# fix 4: multi-step world models (seed 0, as results/bic/wm_mlp.pt), open-loop error on the held-out episodes
for m in 10 25; do
  [ -f $F/wm_ms$m.pt ] || python $SNAP/ll_plan.py train_wm --data data/bic/train --ms $m --ms_val data/bic/val_rc --out $F/wm_ms$m.pt | grep -E "open-loop|saved"
done
declare -A WMS=([ms1]=results/bic/wm_mlp.pt [ms10]=$F/wm_ms10.pt [ms25]=$F/wm_ms25.pt)
# fix 3 x fix 4: planner grid on the simulator state, tuning seeds
T=$(mktemp)
for w in ms1 ms10 ms25; do for P in 15 25 35; do for N in 128 256; do for lam in 1 3; do for k in $(seq 0 11); do
  echo "--controller planner --wm ${WMS[$w]} --P $P --n_cand $N --lam $lam --seed0 1000100 --seeds $k --out $TU/true_${w}_P${P}_N${N}_lam${lam}_s$k.json" >> $T
done; done; done; done; done
cat $T | xargs -P 30 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _
rm -f $T
python - <<'PY' > $F/choice_planner.txt
import glob, json, re, collections, numpy as np
g = collections.defaultdict(list)
for f in glob.glob("results/bic/fix/tune/true_*_s*.json"):
    g[re.sub(r"_s\d+\.json$", "", f.split("/")[-1])] += json.load(open(f))["episodes"]
rows = sorted(((np.mean([e["ret"] for e in v]), k, np.mean([e["landed"] for e in v]), len(v)) for k, v in g.items()), reverse=True)
for r, k, l, n in rows:
    import sys; print(f"{k:28s} n={n} ret={r:.1f} caught={l:.2f}", file=sys.stderr)
m = re.match(r"true_(ms\d+)_P(\d+)_N(\d+)_lam(\d+)", rows[0][1])
wm = {"ms1": "results/bic/wm_mlp.pt"}.get(m[1], f"results/bic/fix/wm_{m[1]}.pt")
print(f"--wm {wm} --P {m[2]} --n_cand {m[3]} --lam {m[4]}")
PY
PB=$(cat $F/choice_planner.txt); echo "chosen world model + planner (simulator state, tuning seeds): $PB"
# readers on the tuning seeds: old vs chosen planner settings, with / without fusion
T=$(mktemp)
for r in vlm cnn; do for k in $(seq 0 11); do
  echo "--controller planner $PB --state reader:results/bic/readers/$r --seed0 1000100 --seeds $k --out $TU/${r}_new_s$k.json" >> $T
  echo "--controller planner $PB --state reader:results/bic/readers/$r --fuse $F/fuse_$r.npz --seed0 1000100 --seeds $k --out $TU/${r}_newfuse_s$k.json" >> $T
  echo "--controller planner --wm results/bic/wm_mlp.pt --P 15 --lam 3 --state reader:results/bic/readers/$r --fuse $F/fuse_$r.npz --seed0 1000100 --seeds $k --out $TU/${r}_oldfuse_s$k.json" >> $T
done; done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $TU
# test seeds: the chosen planner on the simulator state and on both readers (fusion if it helped on the tuning seeds)
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller planner $PB --seeds $k --out $O/planner_true_s$k.json" >> $T
  for r in vlm cnn; do
    FU=$(python - "$r" <<'PY'
import glob, json, sys, numpy as np
r = sys.argv[1]
m = lambda t: np.mean([e["ret"] for f in glob.glob(f"results/bic/fix/tune/{r}_{t}_s*.json") for e in json.load(open(f))["episodes"]])
print("--fuse results/bic/fix/fuse_%s.npz" % r if m("newfuse") > m("new") else "")
PY
)
    echo "--controller planner $PB --state reader:results/bic/readers/$r $FU --seeds $k --out $O/planner_${r}_s$k.json" >> $T
    echo "--controller planner $PB --state reader:results/bic/readers/$r $FU --recolour --seeds $k --out $O/planner_${r}_rc_s$k.json" >> $T
  done
done
grep -m 3 "reader" $T
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
