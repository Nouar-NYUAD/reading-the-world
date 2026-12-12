"""DreamerV3 (official repo, embodied API) environment for evaluation on OUR Ball-in-Cup test protocol.

Installed as dreamerv3/embodied/envs/bic.py with 'bic': 'embodied.envs.bic:BIC' added to make_env in dreamerv3/main.py.
task 'std' (training colours) or 'rc' (unseen colours, the same random scene colours as lunar/bic_common.py);
'trainaug': for TRAINING with colour augmentation (random episode seeds 3,000,000..3,999,999, half of the episodes in
random scene colours, as our readers' recolouring augmentation; never a test seed's colours).
Episode k (k = 0, 1, ...) starts from test seed seed0 + k, exactly as our planners and students (bic_common.BICEnv.reset:
task._random = RandomState(seed)). DreamerV3's own setting is kept otherwise: suite ball_in_cup/catch, action repeat 1,
64 x 64 images from camera 0, no proprioception. Every finished episode is appended to <out> (JSON lines: seed, return
= suite reward summed over the 1000 control steps, ball in the cup at the end)."""
import json
import os
import sys

import numpy as np

from . import dmc

sys.path.insert(0, os.environ.get("BIC_LUNAR", os.path.expandvars("/scratch/$USER/carracing/lunar")))
import bic_common as B  # noqa: E402


class _Seeded:
    def __init__(self, env, seed0, n, recolour, out, aug=False, seed=None):
        self._env, self._seed0, self._n, self._rc, self._out = env, seed0, n, recolour, out
        self._aug, self._rng = aug, np.random.default_rng(seed)        # aug: training with colour augmentation
        self.model = env.physics.model
        self._k, self._ret, self._seed = -1, 0.0, None

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self):
        self._k += 1
        self._seed = int(self._rng.integers(3_000_000, 4_000_000)) if self._aug else self._seed0 + self._k
        self._env.task._random = np.random.RandomState(self._seed)
        ts = self._env.reset()
        rc = (self._rng.random() < 0.5) if self._aug else self._rc
        B._scene_colours(self, B.recolour_colours(self._seed) if rc else None)
        self._ret = 0.0
        return ts

    def step(self, action):
        ts = self._env.step(action)
        self._ret += float(ts.reward or 0.0)
        if ts.last() and self._k < self._n and self._out and not self._aug:
            with open(self._out, "a") as f:
                f.write(json.dumps({"seed": self._seed, "k": self._k, "ret": self._ret,
                                    "landed": bool(self._env.physics.in_target() > 0)}) + "\n")
        return ts


class BIC(dmc.DMC):
    def __init__(self, task, seed0=1_000_000, n=30, out="", repeat=1, size=(64, 64), camera=0, seed=None):
        from dm_control import suite
        env = suite.load("ball_in_cup", "catch", task_kwargs={"random": 0})
        aug = task == "trainaug"                 # training with colour augmentation: random seeds, half recoloured
        super().__init__(_Seeded(env, seed0, n, task == "rc", out, aug, seed), repeat=repeat, size=tuple(size),
                         proprio=False, image=True, camera=camera)
