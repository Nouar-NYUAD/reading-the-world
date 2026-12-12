"""DeepMind Control Suite Ball-in-Cup Catch (dm_control) for the state-reader experiments (GAME=bic_common with the
lunar/ll_*.py code).

Task: a cup moved in the x-z plane swings a ball on a string; the ball must end up in the cup. One decision = 4 control
steps (action repeat 4, as PlaNet / Dreamer use for this task), 250 decisions per episode. Return = the suite's own
reward summed over the 1000 control steps (1 per control step with the ball in the cup; maximum 1000).
Camera: the suite's fixed camera 0, 128 x 128.
State (8, simulator labels, training only): cup x, z; ball position relative to the cup (dx, dz); cup velocity vx, vz;
ball velocity relative to the cup (dvx, dvz).
Readers see the frames of decisions t-4, t-2, t (lunar/ll_reader.py --nf 3 --gap 2), as for LunarLander and Reacher.
Unseen colours (test): every geom and material of the scene gets a random colour (frame(env, cols)).
Training augmentation (readers, colour-robust VAE): pixel-level colour jitter (recolour()), never a recoloured scene.
Rendering needs MUJOCO_GL=egl (GPU nodes).
"""
import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

STATE_NAMES = ["cup_x", "cup_z", "dx", "dz", "cup_vx", "cup_vz", "dvx", "dvz"]
REPEAT = 4
H, W = 128, 128
VLM_PANEL = (224, 224)
TEST_SEED0, TUNE_SEED0, TRAIN_SEED0 = 1_000_000, 1_000_100, 2_000_000
RESULTS = "results/bic"
PROMPT_K = ("A cup on a string with a ball, seen from the side. {k} frames from left (oldest) to right (current), "
            "equally spaced in time. Where are the cup and the ball, and how fast are they moving?")


class BICEnv:
    """gymnasium-like wrapper: reset(seed) -> (state, {}), step(a) -> (state, reward, terminated, truncated, {}),
    render() -> uint8 (H, W, 3). .unwrapped is the wrapper itself; .model is the MuJoCo model (for scene colours)."""
    def __init__(self):
        from dm_control import suite
        self.env = suite.load("ball_in_cup", "catch", task_kwargs={"random": 0})
        self.physics = self.env.physics
        self.model = self.physics.model
        self.unwrapped = self
        p = self.physics.named
        # target site relative to the cup body (the cup only translates), and the in-target half-width of the suite
        self.target_off = (p.data.site_xpos["target", [0, 2]] - p.data.xpos["cup", [0, 2]]).copy()
        self.tol = float(p.model.site_size["target", 0] - p.model.geom_size["ball", 0])

    def state(self):
        p = self.physics.named.data
        cup, ball = p.xpos["cup", [0, 2]], p.xpos["ball", [0, 2]]
        v = self.physics.data.qvel
        return np.array([cup[0], cup[1], ball[0] - cup[0], ball[1] - cup[1], v[0], v[1], v[2] - v[0], v[3] - v[1]],
                        np.float32)

    def reset(self, seed=None):
        if seed is not None:
            self.env.task._random = np.random.RandomState(int(seed))
        self.env.reset()
        return self.state(), {}

    def step(self, a):
        a = np.clip(np.asarray(a, np.float64), -1, 1)
        r, last = 0.0, False
        for _ in range(REPEAT):
            ts = self.env.step(a)
            r += float(ts.reward or 0.0)
            if ts.last():
                last = True
                break
        return self.state(), r, False, last, {}

    def in_target(self):
        return bool(self.physics.in_target() > 0)

    def render(self):
        return self.physics.render(height=H, width=W, camera_id=0)

    def close(self):
        pass


def make_env():
    return BICEnv()


def recolour_colours(seed):
    """scene: random RGB per geom / material (test: unseen colours); jitter: pixel colour-jitter parameters (training)."""
    rng = np.random.default_rng(int(seed) + 7_777_777)
    return {"scene": rng.uniform(0.05, 0.95, (64, 3)), "perm": rng.permutation(3),
            "gain": rng.uniform(0.5, 1.5, 3), "off": rng.uniform(-60, 60, 3)}


def recolour(img, cols):
    """pixel-level colour jitter of an image or a stack of side-by-side frames (uint8)."""
    x = img[..., cols["perm"]].astype(np.float32) * cols["gain"] + cols["off"]
    return np.clip(x, 0, 255).astype(np.uint8)


def _scene_colours(env, cols):
    m = env.model
    if not hasattr(env, "_orig_rgba"):
        env._orig_rgba = (np.array(m.geom_rgba).copy(), np.array(m.mat_rgba).copy())
    g, mt = env._orig_rgba
    if cols is None:
        m.geom_rgba[:] = g; m.mat_rgba[:] = mt
        return
    sc = cols["scene"]
    m.geom_rgba[:, :3] = sc[np.arange(len(g)) % len(sc)]
    m.mat_rgba[:, :3] = sc[(np.arange(len(mt)) + 32) % len(sc)]


def frame(env, cols=None):
    _scene_colours(env, cols)
    return np.ascontiguousarray(env.render())


def pair(prev, cur):
    return np.concatenate([prev, cur], 1)


def _target_dist(S2, off):
    """distance between the ball and the target site (from the state: ball relative to the cup minus the site offset)"""
    return np.hypot(S2[:, 2] - off[0], S2[:, 3] - off[1])


_OFF = np.array([0.0, -0.05])     # target site relative to the cup body (checked against the model in BICEnv)
_TOL = 0.025                      # target half-size 0.05 minus ball radius 0.025


def plan_reward(S, S2, A):
    """planning reward from the state: 1 with the ball in the target box (the suite's reward), minus a shaping term
    0.5 x distance(ball, target) that guides the swing-up (disclosed in the paper; the env return is the suite's)."""
    d = np.abs(np.stack([S2[:, 2] - _OFF[0], S2[:, 3] - _OFF[1]], 1))
    inside = (d < _TOL).all(1).astype(np.float32)
    r = inside - 0.5 * _target_dist(S2, _OFF)
    return r, np.zeros(len(S2), bool)


class Expert:
    """Privileged behaviour policy: CEM on the true simulator (copies of the physics state), planning reward as above,
    horizon 15 decisions; optional AR(1) action noise for behaviour data."""
    def __init__(self, env, rng, noise=0.0, rho=0.8, P=15, n_cand=48, n_iter=3, n_elite=6):
        import mujoco
        self.mj = mujoco
        self.env, self.rng, self.noise, self.rho = env, rng, noise, rho
        self.P, self.n_cand, self.n_iter, self.n_elite = P, n_cand, n_iter, n_elite
        self.m = env.physics.model.ptr
        self.d = mujoco.MjData(self.m)
        self.nsub = int(round(env.env.control_timestep() / self.m.opt.timestep))
        self.mu = np.zeros((P, 2))
        self.n = np.zeros(2)
        assert np.allclose(env.target_off, _OFF, atol=1e-6) and abs(env.tol - _TOL) < 1e-6, (env.target_off, env.tol)

    def _rollout(self, seq):
        src = self.env.physics.data.ptr
        self.d.qpos[:] = src.qpos; self.d.qvel[:] = src.qvel; self.d.act[:] = src.act; self.d.time = src.time
        ret = 0.0
        for a in seq:
            self.d.ctrl[:] = a
            for _ in range(REPEAT * self.nsub):
                self.mj.mj_step(self.m, self.d)
            cup = self.d.xpos[self.m.body("cup").id][[0, 2]]; ball = self.d.xpos[self.m.body("ball").id][[0, 2]]
            s2 = np.array([[0, 0, ball[0] - cup[0], ball[1] - cup[1]]])
            ret += plan_reward(None, s2, None)[0][0]
        return ret

    def __call__(self, s):
        mu = np.concatenate([self.mu[1:], self.mu[-1:]])
        sd = np.full_like(mu, 0.6)
        for _ in range(self.n_iter):
            X = np.clip(mu + sd * self.rng.standard_normal((self.n_cand,) + mu.shape), -1, 1)
            R = np.array([self._rollout(x) for x in X])
            E = X[np.argsort(-R)[:self.n_elite]]
            mu, sd = E.mean(0), E.std(0) + 0.05
        self.mu = mu
        a = mu[0]
        if self.noise > 0:
            self.n = self.rho * self.n + self.noise * self.rng.standard_normal(2)
            a = a + self.n
        return np.clip(a, -1, 1).astype(np.float32)


def state(obs):
    return np.asarray(obs, np.float32)


def step(env, a):
    s, r, term, trunc, _ = env.step(a)
    return state(s), float(r), bool(term or trunc)


def success(env, done):
    """ball in the cup at the end of the episode."""
    return env.in_target()
