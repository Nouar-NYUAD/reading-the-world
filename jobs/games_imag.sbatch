#!/bin/bash
# DreamerV3-style actor-critic in imagination on our readable state (lunar/imagine_ac.py) for one game (GAME; settings
# in jobs/games_env.sh), as bic_imag: world model (main | multi-step ms10) x lam (LAMS) x horizon (15, 30), seed 0,
# snapshots 5k/10k/15k/20k; chosen on the 12 TUNING seeds (simulator state), then the 30 TEST seeds on the simulator
# state and the VLM / CNN read state, standard and recoloured. -> results/<R>/imag/{<config>/, tune/, main/, choice.txt}
#SBATCH --job-name=games_imag
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
source jobs/games_env.sh
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
I=results/$R/imag; TU=$I/tune; O=$I/main; mkdir -p $TU $O
echo "$(date) node $(hostname) game $GAME"
[ -f $I/wm_ms10.pt ] || python $SNAP/ll_plan.py train_wm --data $DATA --ms 10 --ms_val $VAL --out $I/wm_ms10.pt | grep -E "open-loop|saved"
declare -A WMS=([ms1]=$WM0 [ms10]=$I/wm_ms10.pt)
for w in ms1 ms10; do
  for lam in $LAMS; do for H in 15 30; do
    c=${w}_lam${lam}_H$H
    [ -f $I/$c/policy_final.pt ] || OMP_NUM_THREADS=4 python $SNAP/imagine_ac.py --wm ${WMS[$w]} --data $DATA --lam $lam --H $H \
        --vscale $VS --out $I/$c > logs/imag_${R}_$c.log 2>&1 &
  done; done
  wait
done
for f in $I/*/train.json; do python -c "import json; d=json.load(open('$f')); print('$f', d['log'][-1])"; done
T=$(mktemp)
for d in $I/ms*_lam*_H*; do c=$(basename $d); for p in step5000 step10000 step15000 final; do for k in $(seq 0 11); do
  echo "--controller policy --policy $d/policy_$p.pt --seed0 1000100 --seeds $k --out $TU/${c}_${p}_s$k.json" >> $T
done; done; done
cat $T | xargs -P 30 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 1 "$@" | grep -E "Error" || true' _
rm -f $T
R=$R python - <<'PY' > $I/choice.txt
import glob, json, os, re, collections, sys, numpy as np
I = f"results/{os.environ['R']}/imag"
g = collections.defaultdict(list)
for f in glob.glob(f"{I}/tune/*_s*.json"):
    g[re.sub(r"_s\d+\.json$", "", f.split("/")[-1])] += json.load(open(f))["episodes"]
rows = sorted(((np.mean([e["ret"] for e in v]), k, np.mean([e["landed"] for e in v]), len(v)) for k, v in g.items()), reverse=True)
for r, k, l, n in rows:
    print(f"{k:32s} n={n} ret={r:.1f} success={l:.2f}", file=sys.stderr)
m = re.match(r"(ms\d+_lam\d+_H\d+)_(step\d+|final)", rows[0][1]); print(f"{I}/{m[1]}/policy_{m[2]}.pt")
PY
PO=$(cat $I/choice.txt); echo "chosen actor (simulator state, tuning seeds): $PO"
T=$(mktemp)
for k in $(seq 0 29); do
  echo "--controller policy --policy $PO --seeds $k --out $O/actor_true_s$k.json" >> $T
  for r in $VLM $CNN; do
    echo "--controller policy --policy $PO --state reader:results/$R/readers/$r --seeds $k --out $O/actor_${r}_s$k.json" >> $T
    echo "--controller policy --policy $PO --state reader:results/$R/readers/$r --recolour --seeds $k --out $O/actor_${r}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P 8 -L 1 sh -c 'python '"$SNAP"'/ll_plan.py drive --threads 2 "$@" | grep -E "Error" || true' _
rm -f $T
python lunar/summ.py $O
echo "$(date) finished"
