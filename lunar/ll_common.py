"""LunarLander (continuous) for the state-reader experiments: environment, frames, recolouring, expert, reward.

State (8, simulator labels, training only): x, y, vx, vy, angle, angular velocity, left / right leg contact.
Observation for readers: the previous and the current frame side by side (velocity is not visible in one frame).
One decision = REPEAT simulator frames.
"""
import numpy as np

STATE_NAMES = ["x", "y", "vx", "vy", "angle", "angvel", "leg_l", "leg_r"]
REPEAT = 2
H, W = 128, 192                  # stored frame size (rendered 400 x 600)
TEST_SEED0, TUNE_SEED0, TRAIN_SEED0 = 1_000_000, 1_000_100, 2_000_000

SKY, GROUND, BODY = (0, 0, 0), (255, 255, 255), (128, 102, 230)


def make_env():
    import gymnasium as gym
    return gym.make("LunarLander-v3", continuous=True, render_mode="rgb_array")


def recolour_colours(seed):
    """Random sky / ground / lander-body colours for the paired recoloured version of a track (seed)."""
    rng = np.random.default_rng(seed + 7_777_777)
    while True:
        sky, ground, body = rng.uniform(0, 255, (3, 3))
        if (np.abs(sky - ground).mean() > 60 and np.abs(body - sky).mean() > 50
                and np.abs(body - ground).mean() > 50):
            return sky, ground, body


def recolour(full, cols):
    """Region-wise recolouring of a full-size render: sky, ground and the lander body get new colours."""
    sky, ground, body = cols
    f = full.astype(np.int16)
    out = full.copy()
    out[(f <= 8).all(-1)] = sky.astype(np.uint8)
    out[(f >= 247).all(-1)] = ground.astype(np.uint8)
    out[(np.abs(f - np.array(BODY)) <= 40).all(-1)] = body.astype(np.uint8)
    return out


def small(full):
    from PIL import Image
    return np.asarray(Image.fromarray(full).resize((W, H), Image.BILINEAR))


def frame(env, cols=None):
    f = env.render()
    return small(recolour(f, cols) if cols is not None else f)


def pair(prev, cur):
    """reader input: previous | current frame side by side, (H, 2W, 3)."""
    return np.concatenate([prev, cur], 1)


class Expert:
    """Privileged teacher / behaviour policy: gymnasium's heuristic lander on the simulator state, with optional
    AR(1) action noise."""
    def __init__(self, env, rng, noise=0.0, rho=0.8):
        from gymnasium.envs.box2d.lunar_lander import heuristic
        self.h, self.env, self.rng, self.noise, self.rho = heuristic, env, rng, noise, rho
        self.n = np.zeros(2)

    def __call__(self, s):
        a = np.asarray(self.h(self.env.unwrapped, s), dtype=np.float64)
        if self.noise > 0:
            self.n = self.rho * self.n + np.sqrt(1 - self.rho ** 2) * self.rng.normal(0, self.noise, 2)
            a = a + self.n
        return np.clip(a, -1, 1).astype(np.float32)


def shaping(S):
    """potential of gymnasium's LunarLander reward for states S (..., 8)."""
    S = np.asarray(S)
    return (-100 * np.hypot(S[..., 0], S[..., 1]) - 100 * np.hypot(S[..., 2], S[..., 3])
            - 100 * np.abs(S[..., 4]) + 10 * np.clip(S[..., 6], 0, 1) + 10 * np.clip(S[..., 7], 0, 1))


def fuel(A):
    """fuel cost per simulator frame for actions A (..., 2), as in gymnasium's reward."""
    A = np.asarray(A)
    m = np.where(A[..., 0] > 0, (np.clip(A[..., 0], 0, 1) + 1) / 2, 0.0)
    s = np.where(np.abs(A[..., 1]) > 0.5, np.clip(np.abs(A[..., 1]), 0.5, 1), 0.0)
    return 0.30 * m + 0.03 * s


def step(env, a):
    """one decision: REPEAT simulator frames with action a. Returns state, summed reward, done."""
    R = 0.0
    for _ in range(REPEAT):
        s, r, term, trunc, _ = env.step(a)
        R += r
        if term or trunc:
            return s, R, True
    return s, R, False


RESULTS = "results/lunar"


def plan_reward(S, S2, A):
    """reward of one predicted decision (planner): shaping difference minus fuel; leaving the screen ends the episode
    with -100. Returns (reward (n,), terminal mask (n,))."""
    r = shaping(S2) - shaping(S) - REPEAT * fuel(A)
    out = np.abs(S2[:, 0]) >= 1.0
    return np.where(out, r - 100.0, r), out


def success(env, done):
    """landed: the episode ended with the lander at rest."""
    return bool(done and not env.unwrapped.lander.awake)

