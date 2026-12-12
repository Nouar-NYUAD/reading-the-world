#!/bin/bash
# CarRacing with obstacles, training-seed repeat SEED of the World-Models baselines: plain VAE and recolour-trained VAE
# (same recipe as obst_vae.sbatch, same recoloured frames), then the same planner (OBST_PLAN, world model seed SEED) on
# 30 test tracks, standard + unseen colours -> results/seeds/obst/ob_vae[dr]_wm_seed<S>[_rc]_s<k>.json
#SBATCH --job-name=ob_vae_seed
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy CR_OBST=1 OMP_NUM_THREADS=2
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
S=${SEED:?seed}
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
[ -f models/vae_obst_seed$S.pt ] || python -W ignore "$SNAP/train_vae.py" --data data/rollouts_obst --epochs 10 --seed $S \
    --out_model models/vae_obst_seed$S.pt --out_latents data/latents_obst_seed$S.npz
[ -f models/vae_obst_dr_seed$S.pt ] || python -W ignore "$SNAP/train_vae.py" --data data/rollouts_obst --epochs 15 --seed $S \
    --recoloured data/recoloured_obst.npz --p_rc 0.8 --out_model models/vae_obst_dr_seed$S.pt --out_latents data/latents_obst_dr_seed$S.npz
echo "$(date) VAEs done"
O=results/seeds/obst; mkdir -p $O
PLAN="--dynamics mlp --pessimism 3 --n_pool_eps 300 --P 15 --wm_seed $S --quiet"
T=$(mktemp)
for k in $(seq 0 29); do
  for v in vae vaedr; do
    m=$([ $v = vae ] && echo obst || echo obst_dr)
    E="--encoder vae:models/vae_${m}_seed$S.pt --states data/latents_${m}_seed$S.npz $PLAN"
    echo "$E --seeds $k --out $O/ob_${v}_wm_seed${S}_s$k.json" >> $T
    echo "$E --recolour --seeds $k --out $O/ob_${v}_wm_seed${S}_rc_s$k.json" >> $T
  done
done
cat $T | xargs -P ${PAR:-10} -L 1 sh -c 'python -W ignore '"$SNAP"'/mpc_drive.py "$@" | grep -E "^seed|Error" || true' _
rm -f $T
echo "$(date) finished"
