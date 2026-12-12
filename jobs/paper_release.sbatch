#!/bin/bash
# Release archive of the result files the paper generator reads (paper_v4/inputs.txt, written by
# PAPER_TRACE=1 python code/paper_v4.py), without the offline frame data (data/) and library files.
# -> release/reading-the-world-results.tar.gz (unpack in the repository root, then: python code/paper_v4.py)
#SBATCH --job-name=paper_release
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /scratch/$USER/carracing
mkdir -p release
grep -E '^results/' paper_v4/inputs.txt > release/inputs_results.txt
tar czf release/reading-the-world-results.tar.gz -T release/inputs_results.txt
ls -la release/reading-the-world-results.tar.gz; wc -l < release/inputs_results.txt
echo "$(date) finished"
