#!/bin/bash
# Rebuild the canonical paper and README previews on a compute node.
#SBATCH --job-name=paper_gen
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
python code/build_paper.py --archive reading-the-world-results.tar.gz --compile --tectonic "${TECTONIC:-/scratch/$USER/conda-envs/tex/bin/tectonic}"
