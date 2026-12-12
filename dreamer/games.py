"""DreamerV3 (official repo, embodied API) environment for our other games, with OUR protocol.

Installed as dreamerv3/embodied/envs/games.py, with 'games': 'embodied.envs.games:Games' in make_env (dreamerv3/main.py)
and `games: {out: '', n: 30, use_seed: True}` under `env:` (dreamerv3/configs.yaml). Task '<game>_<mode>':
  game: lunar (LunarLander continuous, lunar/ll_common.py), reacher (Reacher-v5, lunar/rc_common.py),
        carobst (CarRacing with obstacles, code/common.py with CR_OBST=1)
  mode: train (a new random episode seed every episode, 3,000,000..3,999,999; more varied than our fixed offline
        data), trainaug (as train, and half of the episodes in random scene colours: the colour augmentation our
        readers get, drawn as the test recolouring but never with a test seed's colours), std / rc (our TEST seeds, training / unseen colours, exactly as our planners and students: LunarLander
        and Reacher seeds 1,000,000 + k, k < 30; CarRacing tracks 1,000,000 + 10 + k, k < 20).
One DreamerV3 step = one of our decisions (our action repeat inside: LunarLander 2, Reacher 1 (the env's frame skip 2),
CarRacing 4 after the 50 zero-action start frames). Action: 2-d in [-1, 1] (LunarLander main / side engine; Reacher
joint torques; CarRacing steer, throttle -> gas / brake as our planners). Reward: the env reward of the decision (CarRacing
+ the obstacle hit penalty). Image: the frame our readers see (LunarLander / Reacher L.frame; CarRacing the 96 x 96
observation), resized to 64 x 64. Episodes end as ours (LunarLander and Reacher at done / 500 decisions, CarRacing at
237 decisions or termination). Every finished test episode is appended to <out> (JSON lines: seed, return, success).
"""
import importlib
import json
import os
import sys

import elements
import embodied
import numpy as np
from PIL import Image

ROOT = os.environ.get("GAMES_ROOT", os.path.expandvars("/scratch/$USER/carracing"))


class Games(embodied.Env):

    def __init__(self, task, out="", n=30, size=(64, 64), seed=None):
        self._game, self._mode = task.rsplit("_", 1)
        assert self._game in ("lunar", "reacher", "carobst") and self._mode in ("train", "trainaug", "std", "rc"), task
        self._out, self._n, self._size = out, n, tuple(size)
        self._rng = np.random.default_rng(seed)
        if self._game == "carobst":
            os.environ["CR_OBST"] = "1"
            sys.path.insert(0, os.path.join(ROOT, "code"))
            import common as C
            self._C = C
            self._env = C.make_env()
            self._max = 237
        else:
            sys.path.insert(0, os.path.join(ROOT, "lunar"))
            self._L = importlib.import_module({"lunar": "ll_common", "reacher": "rc_common"}[self._game])
            self._env = self._L.make_env()
            self._max = 500
        self._k, self._done, self._cols = -1, True, None

    @property
    def obs_space(self):
        return {"image": elements.Space(np.uint8, self._size + (3,)), "reward": elements.Space(np.float32),
                "is_first": elements.Space(bool), "is_last": elements.Space(bool), "is_terminal": elements.Space(bool)}

    @property
    def act_space(self):
        return {"action": elements.Space(np.float32, (2,), -1.0, 1.0), "reset": elements.Space(bool)}

    def _img(self, f):
        return np.asarray(Image.fromarray(np.asarray(f, np.uint8)).resize(self._size[::-1], Image.BILINEAR))

    def _obs(self, f, r, first=False, last=False, term=False):
        return {"image": self._img(f), "reward": np.float32(r), "is_first": first, "is_last": last, "is_terminal": term}

    def _reset(self):
        self._k += 1
        if self._mode in ("train", "trainaug"):
            self._seed = int(self._rng.integers(3_000_000, 4_000_000))
        elif self._game == "carobst":
            self._seed = 1_000_000 + 10 + self._k
        else:
            self._seed = self._L.TEST_SEED0 + self._k
        rc = self._mode == "rc" or (self._mode == "trainaug" and self._rng.random() < 0.5)
        if self._game == "carobst":
            f = self._C.reset_track(self._env, self._seed, rc)
            for _ in range(self._C.SKIP_START):
                f, *_ = self._env.step(np.zeros(3, np.float32))
        else:
            self._env.reset(seed=self._seed)
            self._cols = self._L.recolour_colours(self._seed) if rc else None
            f = self._L.frame(self._env, self._cols)
        self._ret, self._t, self._done = 0.0, 0, False
        return self._obs(f, 0.0, first=True)

    def step(self, action):
        if action["reset"] or self._done:
            return self._reset()
        a = np.clip(np.asarray(action["action"], np.float32), -1.0, 1.0)
        term = False
        if self._game == "carobst":
            C, r, done = self._C, 0.0, False
            for _ in range(C.REPEAT):
                f, ri, te, tr, _ = self._env.step(C.to_env_action(a))
                r += ri + C.step_extra(self._env)
                if te or tr:
                    done, term = True, bool(te)
                    break
        else:
            _, r, done = self._L.step(self._env, a)
            f = self._L.frame(self._env, self._cols)
            term = bool(done) and self._game == "lunar"           # Reacher only ends by its time limit
        self._ret += float(r); self._t += 1
        last = bool(done) or self._t >= self._max
        if last:
            self._done = True
            if self._mode in ("std", "rc") and self._k < self._n and self._out:
                ok = (self._L.success(self._env, done) if self._game != "carobst" else None)
                with open(self._out, "a") as fh:
                    fh.write(json.dumps({"seed": self._seed, "k": self._k, "ret": self._ret, "steps": self._t,
                                         "landed": ok}) + "\n")
        return self._obs(f, r, last=last, term=term)
