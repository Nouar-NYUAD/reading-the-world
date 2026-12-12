#!/bin/bash
# Paper outputs as a Slurm job (HPC policy: nothing runs on the login nodes): (1) unless COMPILE_ONLY=1, regenerate every
# table / figure / number from the results (code/paper_v4.py -> paper_v4/); (2) if /scratch/$USER/paper_build holds the
# paper sources (main.tex, references.bib, tables/screening.tex, figures/pipeline.pdf, uploaded with tar), copy the
# generated files in and compile with tectonic -> paper_build/main.pdf, main.log.
#SBATCH --job-name=paper_gen
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /scratch/$USER/carracing
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg
if [ "${COMPILE_ONLY:-0}" != 1 ]; then
  /scratch/$USER/conda-envs/carracing-vlm/bin/python code/paper_v4.py 2>&1 | tail -4
fi
B=/scratch/$USER/paper_build
if [ -f $B/main.tex ]; then
  mkdir -p $B/tables $B/figures
  cp paper_v4/tables/*.tex $B/tables/; cp paper_v4/figures/*.pdf $B/figures/; cp paper_v4/numbers.tex $B/
  cd $B && /scratch/$USER/conda-envs/tex/bin/tectonic --keep-logs main.tex > tectonic.out 2>&1 || true
  ls -la main.pdf; grep -cE "undefined|Error" main.log || true
fi
echo "$(date) finished"
