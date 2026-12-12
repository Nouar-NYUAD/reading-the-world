#!/bin/bash
# What-if tests for every training seed and reader (for the 3-seed tables): (1) world-model what-if with the world
# models of seeds 1, 2 where missing (Ball-in-Cup); (2) policy sensitivity of every seed's students; (3) the reader
# what-if and the whole-method what-if scored with all readers (Qwen / CNN seeds 0-2, Gemma seeds 0-2); (4) the
# CarRacing reader test (mirrored blocks) for every seed's readers and Gemma.
# -> results/counterfactual/{bic_wm_seed<S>, <root>_policy_<tag>, reader_<root>_all_scores, pipe_<root>_all_scores,
#    obst_reader_<name>}.json
#SBATCH --job-name=cf_all_seeds
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=80g
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp lunar/*.py "$SNAP"/; mkdir -p "$SNAP/code"; cp code/*.py "$SNAP/code/"
C=results/counterfactual
for S in 1 2; do
  [ -f $C/bic_wm_seed$S.json ] || GAME=bic_common python $SNAP/counterfactual.py wm --wm results/bic/wm_seed$S.pt --out $C/bic_wm_seed$S.json | tail -4
done
for GAME in ll_common rc_common bic_common; do
  source jobs/games_env.sh
  for d in results/$R/distill/*_wmpriv*; do
    t=$(basename $d); [ -f $d/policy_it2.pt ] || continue
    [ -f $C/${R}_policy_$t.json ] || python $SNAP/counterfactual.py policy --policy $d/policy_it2.pt --out $C/${R}_policy_$t.json > /dev/null
  done
  RS="$VLM $CNN"
  for x in vlm_seed1 cnn_seed1 vlm_seed2 cnn_seed2 gemma_seed0 gemma_seed1 gemma_seed2; do
    [ -f results/$R/readers/$x/metrics.json ] && RS="$RS $x"
  done
  echo "$(date) $GAME readers: $RS"
  python $SNAP/cf_reader.py score --pairs $C/reader_$R.npz --readers $RS --out $C/reader_${R}_all_scores.json > /dev/null
  python $SNAP/cf_pipeline.py score --pairs $C/pipe_$R.npz --wm $WM0 --readers $RS --out $C/pipe_${R}_all_scores.json > /dev/null
done
export CR_OBST=1
for e in vlmstate:results/vlmft/qwen2b_obst_nz_seed1 vlmstate:results/vlmft/qwen2b_obst_nz_seed2 \
         vlmstate:results/vlmft/gemma4_obst_nz vlmstate:results/vlmft/gemma4_obst_nz_seed1 vlmstate:results/vlmft/gemma4_obst_nz_seed2 \
         cnnstate:results/vlmft/cnn_obst_nz_seed1 cnnstate:results/vlmft/cnn_obst_nz_seed2 \
         vlmstate:results/vlmft/qwen2b_obst_nz cnnstate:results/vlmft/cnn_obst_nz; do
  n=$(basename ${e#*:})
  [ -f $C/obst_reader_$n.json ] || python $SNAP/code/cf_reader_obst.py --encoder $e --out $C/obst_reader_$n.json | grep -E "corr|sign" | head -3
done
echo "$(date) finished"
