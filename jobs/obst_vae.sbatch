#!/bin/bash
# CarRacing with obstacles: World-Models-style baseline encoders. Plain VAE and recolour-trained VAE (region-wise
# recolouring incl. the blocks, as for the readers) on data/rollouts_obst -> models/vae_obst*.pt, data/latents_obst*.npz
#SBATCH --job-name=ob_vae
#SBATCH --partition=bigmem
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy CR_DEVICE=cpu CR_OBST=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/${CENV:-tabpfn-carracing}
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
python -W ignore "$SNAP/train_vae.py" --data data/rollouts_obst --epochs 10 --out_model models/vae_obst.pt --out_latents data/latents_obst.npz
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -W ignore "$SNAP/make_recoloured.py" --data data/rollouts_obst --K 2 --out data/recoloured_obst.npz
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32
python -W ignore "$SNAP/train_vae.py" --data data/rollouts_obst --epochs 15 --recoloured data/recoloured_obst.npz --p_rc 0.8 \
    --out_model models/vae_obst_dr.pt --out_latents data/latents_obst_dr.npz
echo "$(date) finished"
