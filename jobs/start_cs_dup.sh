#!/bin/bash -l
cd /scratch/$USER/carracing
exec /scratch/$USER/conda-envs/carracing-vlm/bin/python -u jobs/cs_dup.py >> logs/cs_dup.log 2>&1 < /dev/null
