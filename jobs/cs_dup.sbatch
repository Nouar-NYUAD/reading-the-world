#!/bin/bash
# The nvidia <-> cs race manager (jobs/cs_dup.py) as a small Slurm job on a compute node: HPC policy forbids running
# tasks on the login nodes. It only calls squeue / sbatch / scancel / scontrol every 2 minutes.
#SBATCH --job-name=cs_dup
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /scratch/$USER/carracing
exec /scratch/$USER/conda-envs/carracing-vlm/bin/python -u jobs/cs_dup.py >> logs/cs_dup.log 2>&1 < /dev/null
