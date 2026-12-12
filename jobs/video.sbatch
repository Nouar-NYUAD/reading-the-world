#!/bin/bash
# Videos for the README, all of OUR agent (frames the agent sees), training colours and unseen colours, one test episode
# per task where it succeeds in both colourings (chosen from the 30-episode results; the README states the means):
#   CarRacing          track 23: VLM student (vlm5_wmpriv)                 892 / 892
#   CarRacing+obstacles track 29: VLM student, noise-trained reader       817 / 833 (2-3 blocks touched)
#   LunarLander        seed 3:   VLM student (vlm2_wmpriv), lands in both
#   Reacher            seed 0:   planner on the VLM-read state, on target in both
#SBATCH --job-name=video
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cn263,cn016
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2 MUJOCO_GL=egl
export HF_HOME=/scratch/$USER/.cache/huggingface HF_HUB_OFFLINE=1
module load miniconda/3-4.11.0
source activate /scratch/$USER/conda-envs/carracing-vlm
cd /scratch/$USER/carracing
SNAP=".code_${SLURM_JOB_ID}"; mkdir -p "$SNAP"; cp code/*.py "$SNAP"/; mkdir -p "$SNAP/lunar" "$SNAP/code"; cp lunar/*.py "$SNAP/lunar"/; cp code/*.py "$SNAP/code"/   # ll_reader imports ../code
O=results/video; mkdir -p $O
CR="--controller policy --policy results/distill/vlm5_wmpriv/policy_it2.pt --encoder vlmstate:results/vlmft/qwen2b_v5 --states data/states_truerich_v2.npz"
OB="--controller policy --policy results/distill/ob_vlmnz_wmpriv/policy_it2.pt --encoder vlmstate:results/vlmft/qwen2b_obst_nz --states data/states_truerich_obst.npz"
LL="--controller policy --policy results/lunar/distill/vlm2_wmpriv/policy_it2.pt --state reader:results/lunar/readers/vlm2"
RC="--controller planner --wm results/reacher/wm_mlp.pt --P 15 --lam 3 --state reader:results/reacher/readers/vlm"
for rc in "" "--recolour"; do
  t=$([ -n "$rc" ] && echo rc || echo std)
  [ -f $O/cr_${t}.npz ] || CR_OBST=0 python -W ignore "$SNAP/mpc_drive.py" $CR $rc --seeds 23 --quiet --save_frames $O/cr_${t}.npz --out $O/cr_${t}.json &
  [ -f $O/ob_${t}.npz ] || CR_OBST=1 python -W ignore "$SNAP/mpc_drive.py" $OB $rc --seeds 29 --quiet --save_frames $O/ob_${t}.npz --out $O/ob_${t}.json &
  [ -f $O/ll_${t}.npz ] || GAME=ll_common python -W ignore "$SNAP/lunar/ll_plan.py" drive $LL $rc --seeds 3 --save_frames $O/ll_${t}.npz --out $O/ll_${t}.json &
  [ -f $O/rc_${t}.npz ] || GAME=rc_common python -W ignore "$SNAP/lunar/ll_plan.py" drive $RC $rc --seeds 0 --save_frames $O/rc_${t}.npz --out $O/rc_${t}.json &
done
wait
for f in $O/*.json; do python -c "import json; e=json.load(open('$f'))['episodes'][0]; print('$f', round(e['ret'], 1), e.get('hits'), e.get('landed'), e.get('progress'))"; done
echo "$(date) finished"
