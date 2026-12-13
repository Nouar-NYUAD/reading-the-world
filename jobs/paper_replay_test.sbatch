#!/bin/bash
# (1) regenerate the paper outputs from the full results (traced: paper_v4/inputs.txt; writes results/data_summary.json),
# (2) rebuild the release archive of the result files read (+ results/data_summary.json),
# (3) replay: unpack the archive with the code into an empty directory WITHOUT data/, run code/paper_v4.py there and
#     compare every table and numbers.tex with (1). -> release/reading-the-world-results.tar.gz, logs/<job>.out
#SBATCH --job-name=paper_replay
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /scratch/$USER/carracing
export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore MPLBACKEND=Agg
PY=/scratch/$USER/conda-envs/carracing-vlm/bin/python
PAPER_TRACE=1 $PY code/paper_v4.py 2>&1 | tail -2
mkdir -p release
{ grep -E '^results/' paper_v4/inputs.txt; echo results/data_summary.json; } | sort -u > release/inputs_results.txt
tar czf release/reading-the-world-results.tar.gz -T release/inputs_results.txt
ls -la release/reading-the-world-results.tar.gz; echo "files: $(wc -l < release/inputs_results.txt)"
R=$(mktemp -d ${TMPDIR:-/tmp}/replay_XXXX)   # node-local disk: the replay copy does not count against the scratch file quota
trap 'rm -rf $R' EXIT
cp -r code $R/; tar xzf release/reading-the-world-results.tar.gz -C $R
mkdir -p $R/paper_v4/figures; cp paper_v4/figures/envs.pdf $R/paper_v4/figures/     # as in the repository
cd $R; [ ! -e data ] && echo "replay dir has no data/"
$PY code/paper_v4.py 2>&1 | tail -3
cd /scratch/$USER/carracing
for f in paper_v4/tables/*.tex paper_v4/numbers.tex; do cmp -s $f $R/$f && echo "same  $f" || echo "DIFF  $f"; done
rm -rf $R
echo "$(date) finished"
