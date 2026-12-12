"""MuJoCo Reacher (gymnasium Reacher-v5) for the state-reader experiments (GAME=rc_common with the lunar/ll_*.py code).

Task: move the fingertip of a 2-link arm to a small target; 50 decisions per episode. Camera: fixed, top-down.
State (10, simulator labels, training only) = gymnasium's observation without the constant z offset:
  cos q1, cos q2, sin q1, sin q2, target x, target y, joint velocity 1, 2, fingertip - target (x, y).
Readers see the frames of decisions t-4, t-2, t (lunar/ll_reader.py --nf 3 --gap 2), as for LunarLander.
Unseen colours (test): every geom and material of the scene gets a random colour (frame(env, cols)).
Training augmentation (readers, colour-robust VAE): pixel-level colour jitter (random channel permutation, gains and
offsets; recolour()), never a recoloured scene.
Rendering needs MUJOCO_GL=egl (GPU nodes).
"""
import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

STATE_NAMES = ["cos1", "cos2", "sin1", "sin2", "tx", "ty", "dq1", "dq2", "dx", "dy"]
REPEAT = 1                         # Reacher-v5 already applies frame_skip 2
H, W = 128, 128
VLM_PANEL = (224, 224)             # VLM pixels per frame panel
TEST_SEED0, TUNE_SEED0, TRAIN_SEED0 = 1_000_000, 1_000_100, 2_000_000
RESULTS = "results/reacher"
PROMPT_K = ("A robot arm reaching for a small target, seen from above. {k} frames from left (oldest) to right "
            "(current), equally spaced in time. What are the joint angles and velocities, where is the target and how "
            "far is the fingertip from it?")
CAMERA = {"distance": 0.62, "elevation": -90.0, "azimuth": 90.0, "lookat": np.array([0.0, 0.0, 0.0])}


def make_env():
    import gymnasium as gym
    return gym.make("Reacher-v5", render_mode="rgb_array", width=W, height=H, default_camera_config=CAMERA)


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
    m = env.unwrapped.model
    if not hasattr(env.unwrapped, "_orig_rgba"):
        env.unwrapped._orig_rgba = (m.geom_rgba.copy(), m.mat_rgba.copy())
    g, mt = env.unwrapped._orig_rgba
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


class Expert:
    """Privileged behaviour policy: Jacobian-transpose control of the fingertip towards the target (simulator state)
    with velocity damping, optional AR(1) action noise."""
    def __init__(self, env, rng, noise=0.0, rho=0.8, k=None, d=None):
        # gains tuned on 12 tuning seeds (k 32-64, d 0.05-0.1: return -6 to -8, fingertip within 2 cm in up to 83%);
        # behaviour data (noise > 0): gains drawn per episode for diverse motion
        if k is None:
            k = float(rng.uniform(24, 64)) if noise > 0 else 48.0
        if d is None:
            d = float(rng.uniform(0.05, 0.2)) if noise > 0 else 0.1
        self.env, self.rng, self.noise, self.rho, self.k, self.d = env, rng, noise, rho, k, d
        self.n = np.zeros(2)

    def __call__(self, s):
        import mujoco
        u = self.env.unwrapped
        m, dat = u.model, u.data
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fingertip")
        jp = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, dat, jp, None, bid)
        err = -np.asarray(s[8:10], np.float64)                       # target - fingertip (x, y)
        a = self.k * jp[:2, :2].T @ err - self.d * np.asarray(s[6:8])
        if self.noise > 0:
            self.n = self.rho * self.n + self.noise * self.rng.standard_normal(2)
            a = a + self.n
        return np.clip(a, -1, 1).astype(np.float32)


def state(obs):
    return np.asarray(obs[:10], np.float32)


def step(env, a):
    s, r, term, trunc, _ = env.step(a)
    return state(s), float(r), bool(term or trunc)


def plan_reward(S, S2, A):
    """env reward from the state: - distance(fingertip, target) - |a|^2 (no terminal states)."""
    r = -np.hypot(S2[:, 8], S2[:, 9]) - (np.asarray(A) ** 2).sum(1)
    return r, np.zeros(len(S2), bool)


def success(env, done):
    """fingertip within 2 cm of the target at the end of the episode."""
    u = env.unwrapped
    return bool(np.linalg.norm((u.get_body_com("fingertip") - u.get_body_com("target"))[:2]) < 0.02)
