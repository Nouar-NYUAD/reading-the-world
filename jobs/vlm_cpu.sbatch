#!/bin/bash
# VLM screening on CPU (bigmem; GPU queues stuck): smoke test (3 pairs) per model first, then 250 pairs.
#SBATCH --job-name=cr_vlmcpu
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy CR_DEVICE=cpu
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
echo "$(date) node $(hostname)"
ENCS=${ENCODERS:-florence2-base qwen3vl-2b florence2-large}
python -W ignore "$SNAP/vlm_screen.py" --n_pairs 3 --batch 2 --out results/vlm_smoke_cpu --encoders $ENCS 2>&1 | tee /tmp/vlmsmoke_$SLURM_JOB_ID.log | grep -E "^\{|frames"
if grep -q '"error"' /tmp/vlmsmoke_$SLURM_JOB_ID.log; then echo "SMOKE FAILED"; grep -B5 '"error"' /tmp/vlmsmoke_$SLURM_JOB_ID.log | tail -20; exit 1; fi
echo "$(date) smoke OK"
for e in $ENCS; do
  python -W ignore "$SNAP/vlm_screen.py" --n_pairs ${N_PAIRS:-250} --batch 4 --out results/vlm_screen --encoders $e 2>&1 | grep -E "^\{|frames|Traceback|Error"
  echo "$(date) $e done"
done
echo "$(date) finished"
