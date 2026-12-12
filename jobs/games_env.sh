# Per-game settings shared by games_fix / games_imag / games_scale (sourced; GAME = ll_common | rc_common | bic_common):
# R results root, DATA world-model data, RDATA reader data (first dir: last 30 episodes = reader validation), VAL
# held-out recoloured episodes, WM0 the main world model, VLM/CNN the main readers, PL0 the main planner settings,
# LAMS the data-support penalties searched, SV/SC the reader's gradient steps in the main run (VLM / CNN),
# VS the imagination critic's value scale (LunarLander's returns are about 10x larger).
case "$GAME" in
  ll_common)  R=lunar;   DATA=data/lunar/train,data/lunar/extra; RDATA=$DATA; VAL=data/lunar/val_rc
              WM0=results/lunar/wm_mlp_v2.pt; VLM=vlm2; CNN=cnn2; PL0="--P 15 --lam 10"; LAMS="3 10"; SV=7062; SC=28248; VS=100;;
  rc_common)  R=reacher; DATA=data/reacher/train; RDATA=$DATA; VAL=data/reacher/val_rc
              WM0=results/reacher/wm_mlp.pt; VLM=vlm; CNN=cnn; PL0="--P 15 --lam 3"; LAMS="1 3"; SV=2356; SC=11780; VS=10;;
  bic_common) R=bic;     DATA=data/bic/train; RDATA=$DATA; VAL=data/bic/val_rc
              WM0=results/bic/wm_mlp.pt; VLM=vlm; CNN=cnn; PL0="--P 15 --lam 3"; LAMS="1 3"; SV=2666; SC=13330; VS=10;;
  *) echo "GAME?"; exit 1;;
esac
export GAME
