#!/bin/bash
# GPU (A100) version of dagger_cpu.sh for GPU encoders (fine-tuned VLM reader); PAR processes share the GPU.
# Teacher: ENC (default vae) + DYN (default mlp) with the tuned planner defaults.
# Iteration 0: teacher drives N_TRACKS training tracks; iterations 1..ITERS: the student drives, the teacher
# labels. After each iteration the student is retrained on all labels so far. Finally the last student
# drives the 10 test tracks (results/main/<ENC>_<DYN>_student_s<k>.json) and every iteration's student is
# also evaluated (results/dagger/<tag>/eval_it<i>_s<k>.json) to show the effect of DAgger iterations.
#SBATCH --job-name=cr_daggergpu
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1   # scratch file-count quota: no .pyc caches
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/${CENV:-carracing-vlm}
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
cd /scratch/$USER/carracing
ENC=${ENC:-vae}; DYN=${DYN:-mlp}; ITERS=${ITERS:-2}; N_TRACKS=${N_TRACKS:-10}; TAG=${TAG:-${ENC}_${DYN}}
ST=${STATES:+--states $STATES}          # explicit pool file (needed for vae:<path> encoders)
MD=${MAIN_DIR:-results/main}
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
D=results/distill/$TAG; mkdir -p $D $MD
echo "$(date) node $(hostname) teacher $ENC + $DYN, $N_TRACKS training tracks, $ITERS DAgger iterations"
label(){ it=$1; pol=$2
  seq ${TRACK0:-0} $((${TRACK0:-0} + N_TRACKS - 1)) | xargs -P ${PAR:-16} -I{} python -W ignore "$SNAP/distill.py" label --tag $TAG --it $it \
      --encoder $ENC --dynamics $DYN $ST ${TEACHER:+--teacher $TEACHER} ${EXTRA} --seeds {} ${pol:+--policy $pol} | grep -E "labels|Error" || true; }
evaluate(){ it=$1; pol=$D/policy_it$it.pt
  seq 0 9 | xargs -P ${PAR:-10} -I{} python -W ignore "$SNAP/mpc_drive.py" --controller policy --policy $pol \
      --encoder $ENC $ST --seeds {} --out $D/eval_it${it}_s{}.json | grep -E "^seed|Error" || true; }
label 0 ""
python -W ignore "$SNAP/distill.py" train --tag $TAG --it 0 ${TSEED:+--seed $TSEED}
evaluate 0
for it in $(seq 1 $ITERS); do
  label $it $D/policy_it$((it - 1)).pt
  python -W ignore "$SNAP/distill.py" train --tag $TAG --it $it ${TSEED:+--seed $TSEED}
  evaluate $it
done
for k in $(seq 0 9); do cp $D/eval_it${ITERS}_s$k.json $MD/${TAG}_student_s$k.json; done
if [ -n "$EVAL_RC" ]; then                # final student on the SAME test tracks with new colours (paired recolouring)
  seq 0 9 | xargs -P ${PAR:-10} -I{} python -W ignore "$SNAP/mpc_drive.py" --controller policy --policy $D/policy_it${ITERS}.pt       --encoder $ENC $ST --recolour --seeds {} --out $MD/${TAG}_student_rc_s{}.json | grep -E "^seed|Error" || true
fi
n=$(ls $D/labels_it*_seed*.npz | wc -l); echo "$n label files"
echo "$(date) finished"
