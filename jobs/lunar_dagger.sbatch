#!/bin/bash
# LunarLander DAgger (GPU, readers): TEACHER (planner_true | planner | expert), STATE (reader:<dir> | true), TAG.
# Iteration 0: the teacher flies N_TRACKS training seeds (2,000,000+); iterations 1..2: the student flies (teacher's
# action with prob. 0.3), the teacher labels every step. The final student flies the 30 TEST seeds, standard and
# recoloured -> results/lunar/main/<TAG>_student[_rc].json. Planner = world model v2, P 15, lam 10 (tune4).
#SBATCH --job-name=ll_dagger
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
N=${N_TRACKS:-20}; PAR=${PAR:-6}; ITERS=${ITERS:-2}
PL=${PL:-"--wm results/lunar/wm_mlp_v2.pt --P 15 --lam 10"}
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/
echo "$(date) node $(hostname) tag $TAG teacher $TEACHER state $STATE"
label(){ it=$1; pol=$2
  seq 0 $((N - 1)) | xargs -P $PAR -I{} python "$SNAP/ll_plan.py" label --tag $TAG --it $it --teacher $TEACHER \
      --state $STATE $PL ${TSEED:+--seed $TSEED} --seeds {} ${pol:+--policy $pol} | grep -E "labels|Error" || true; }
label 0 ""
python "$SNAP/ll_plan.py" train_st --tag $TAG --it 0 ${TSEED:+--seed $TSEED}
for it in $(seq 1 $ITERS); do
  label $it results/lunar/distill/$TAG/policy_it$((it - 1)).pt
  python "$SNAP/ll_plan.py" train_st --tag $TAG --it $it ${TSEED:+--seed $TSEED}
done
P=results/lunar/distill/$TAG/policy_it$ITERS.pt; O=${MAIN_DIR:-results/lunar/main}; mkdir -p $O
for rc in "" "--recolour"; do
  s=$([ -n "$rc" ] && echo _rc || true)
  seq 0 29 | xargs -P $PAR -I{} python "$SNAP/ll_plan.py" drive --controller policy --policy $P --state $STATE $rc \
      --seeds {} --out $O/${TAG}_student${s}_s{}.json | grep -E "^seed|Error" || true
done
echo "$(date) finished"
