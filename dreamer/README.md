# Official DreamerV3 baseline (DMC Ball-in-Cup Catch)

- Code: github.com/danijar/dreamerv3 at commit e01491f, own conda env (jax 0.4.33 cuda12; dm_control 1.0.52 and
  mujoco 4.0.1 pinned to the versions of our main env, so the physics is identical).
- Two lines added to the clone: `'bic': 'embodied.envs.bic:BIC'` in `make_env` (dreamerv3/main.py) and
  `bic: {out: '', seed0: 1000000, n: 30}` under `env:` (dreamerv3/configs.yaml); `bic.py` here is copied to
  `embodied/envs/bic.py`.
- Training: `--configs dmc_vision size50m --task dmc_cup_catch --run.steps 5e5` (DreamerV3's own environment and settings).
- Evaluation: `--script eval_only --task bic_std | bic_rc`: our 30 test seeds, training colours / unseen colours.
- Job: `jobs/dreamer_bic.sbatch` (SEED, SIZE, STEPS).

# Other games (LunarLander, Reacher, CarRacing with obstacles)

- `games.py` here is copied to `embodied/envs/games.py`; `'games': 'embodied.envs.games:Games'` added to `make_env`
  and `games: {out: '', n: 30, use_seed: True}` under `env:`. gymnasium 1.4.0, Box2D 2.3.10, pygame-ce 2.5.8, imageio 2.38.1 (Reacher rendering) installed
  into the dreamerv3 env with `pip install --no-deps` (the versions of our main env).
- Task `games_<lunar|reacher|carobst>_<train|std|rc>`: one DreamerV3 step = one of our decisions; our test seeds and
  recolouring; training on fresh random seeds (3,000,000..3,999,999).
- Job: `jobs/dreamer_games.sbatch` (G, SEED, SIZE, STEPS), 3 seeds per game.
