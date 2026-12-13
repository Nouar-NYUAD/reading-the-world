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
PY=/scratch/$USER/conda-envs/carracing-vlm/bin/python
if [ "${COMPILE_ONLY:-0}" != 1 ]; then
  $PY code/paper_v4.py 2>&1 | tail -4
  $PY code/paper_figs.py pipeline 2>&1 | tail -1          # Figure 1's diagram -> paper/figures/pipeline.pdf
fi
B=/scratch/$USER/paper_build
if [ -f $B/main.tex ]; then
  mkdir -p $B/tables $B/figures
  cp paper_v4/tables/*.tex $B/tables/; cp paper_v4/figures/*.pdf $B/figures/; cp paper_v4/numbers.tex $B/
  [ -f paper/figures/pipeline.pdf ] && cp paper/figures/pipeline.pdf $B/figures/
  cd $B && /scratch/$USER/conda-envs/tex/bin/tectonic --keep-logs main.tex > tectonic.out 2>&1 || true
  ls -la main.pdf; grep -cE "undefined|Error" main.log || true
  if [ "${RENDER:-0}" = 1 ]; then          # page images (for checking the layout off the cluster) + where sections start
    rm -rf pages; mkdir -p pages
    $PY - <<'PYR'
import fitz, os
d = fitz.open("main.pdf")
for i, pg in enumerate(d):
    if i < int(os.environ.get("RENDER_MAX", 12)):
        pg.get_pixmap(dpi=110).save(f"pages/p{i + 1:02d}.png")
    t = pg.get_text()
    for key in ("Limitations", "Conclusion", "Code and data availability", "References", "Full results", "Resources per run", "ICWM Paper Checklist"):
        if key in t:
            print(f"page {i + 1}: {key}")
print("pages", len(d))
PYR
  fi
fi
echo "$(date) finished"
