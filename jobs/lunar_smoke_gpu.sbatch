#!/bin/bash
# LunarLander smoke test (GPU): tiny VLM and CNN reader training on the smoke data, then reader-driven episodes
# (standard and recoloured) with the smoke student. Needs data/lunar_smoke and results/lunar/distill/smoke (CPU smoke).
#SBATCH --job-name=ll_smokegpu
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
D=data/lunar_smoke; R=results/lunar_smoke
rm -rf $R/vlm $R/cnn
python lunar/ll_reader.py --arch cnn --data $D/train --val_rc $D/val_rc --n_val_eps 1 --max_steps 20 --batch 8 --out $R/cnn
python lunar/ll_reader.py --arch vlm --data $D/train --val_rc $D/val_rc --n_val_eps 1 --max_steps 10 --batch 4 --out $R/vlm
P=results/lunar/distill/smoke/policy_it1.pt
python lunar/ll_plan.py drive --controller policy --policy $P --state reader:$R/vlm --seeds 0 --max_dec 15 --out $R/policy_vlm.json
python lunar/ll_plan.py drive --controller policy --policy $P --state reader:$R/vlm --recolour --seeds 0 --max_dec 15 --out $R/policy_vlm_rc.json
python lunar/ll_plan.py drive --controller policy --policy $P --state reader:$R/cnn --recolour --seeds 0 --max_dec 15 --out $R/policy_cnn_rc.json
python - <<'EOF'
import json
for f in ("policy_vlm", "policy_vlm_rc", "policy_cnn_rc"):
    print(f, [(round(e["ret"], 1), e["steps"], round(e["secs"] / max(e["steps"], 1), 3)) for e in json.load(open(f"results/lunar_smoke/{f}.json"))["episodes"]])
for r in ("cnn", "vlm"):
    print(r, open(f"results/lunar_smoke/{r}/metrics.json").read().replace("\n", " "))
EOF
echo SMOKE GPU OK
