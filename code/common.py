"""Shared pieces of the VAE + TabPFN CarRacing pilot.

Pipeline (as in Ha & Schmidhuber 2018, with M and C replaced):
  V : convolutional VAE, 64x64 RGB frame -> z (32-d)       [trained, same as World Models]
  M : TabPFN in context, (z_t, z_{t-1}, a_t) -> (z_{t+1} - z_t, r_t)   [no training]
  C : CEM model-predictive control in latent space (later distilled into a fast policy)
"""
import os
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

Z_DIM = 32
ACT_DIM = 3
IMG = 64
ACT_LOW = np.array([-1.0, 0.0, 0.0])
ACT_HIGH = np.array([1.0, 1.0, 1.0])
SKIP_START = 50          # CarRacing zooms in during the first ~50 frames; frames are not representative
REPEAT = 4               # action repeat (frames per control step); the env truncates at 1000 frames, so an
                         # episode has (1000 - SKIP_START) / REPEAT = 237 control steps at most
DEVICE = os.environ.get("CR_DEVICE", "cuda")     # "cpu" for smoke tests on the login node


# ----------------------------------------------------------------------------- environment
RECOLOUR_SEED_OFFSET = 7_777_777


def recolour_env(env, seed):
    """Paired recolouring: after a STANDARD reset (so the track is the one of this seed), draw road / background / grass
    colours exactly as CarRacing's domain_randomize does (road, bg ~ U(0, 210)^3, grass = bg + 20 on one channel) from a
    separate generator seeded by the episode seed, and apply them. Same tracks as the standard test set, only the colours
    change (with domain_randomize=True the track generator's random stream changes too, so the tracks differ)."""
    u = env.unwrapped
    rng = np.random.default_rng(int(seed) + RECOLOUR_SEED_OFFSET)
    u.road_color = rng.uniform(0, 210, size=3)
    u.bg_color = rng.uniform(0, 210, size=3)
    u.grass_color = np.copy(u.bg_color); u.grass_color[rng.integers(3)] += 20
    for i, t in enumerate(u.road):                 # t.color is the same array object as the tile's road_poly colour
        t.color[:] = u.road_color + 0.01 * (i % 3) * 255
    u.state = u._render("state_pixels")
    return u.state


def make_env(render_mode=None, domain_randomize=False):
    """domain_randomize=True: CarRacing re-draws road / grass / background colours at every reset (and, through the
    random stream, a different track). For the same tracks with new colours use recolour_env after reset."""
    import gymnasium as gym
    return gym.make("CarRacing-v3", continuous=True, render_mode=render_mode, domain_randomize=domain_randomize)


def to_env_action(u):
    """Planner action space -> env action. 2-d u = (steer, throttle), throttle in [-1, 1]:
    gas = max(t, 0), brake = max(-t, 0), so the planner never presses gas and brake together (the data
    almost never do; with free 3-d actions CEM drifted to brake ~0.5 + gas, far outside the data).
    3-d u is returned unchanged (ablation --action3)."""
    u = np.asarray(u, dtype=np.float64)
    if u.shape[-1] == 3:
        return u
    return np.stack([u[..., 0], np.maximum(u[..., 1], 0.0), np.maximum(-u[..., 1], 0.0)], -1)


STATE_NAMES = ["offset", "heading", "curv_ahead", "speed", "fwd_speed", "yaw_rate", "steer", "on_grass",
               "x", "y", "angle", "vx", "vy", "progress"]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def true_state(env, look_ahead=10):
    """Ground-truth car state from the Box2D simulator (never given to the world models; used to
    evaluate encoders and as the 'true state' upper bound).
    offset     : signed lateral distance to the nearest track centre point, in half-widths (|1| = edge)
    heading    : car angle minus track direction at that point (rad)
    curv_ahead : change of track direction over the next `look_ahead` track points (rad)
    progress   : fraction of track tiles visited"""
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
    u = env.unwrapped
    car, track = u.car, u.track
    px, py = car.hull.position
    pts = np.array([[t[2], t[3]] for t in track])
    i = int(np.argmin(((pts - [px, py]) ** 2).sum(1)))
    beta = track[i][1]
    offset = ((px - pts[i, 0]) * np.cos(beta) + (py - pts[i, 1]) * np.sin(beta)) / TRACK_WIDTH
    heading = wrap(car.hull.angle - beta)
    curv = wrap(track[(i + look_ahead) % len(track)][1] - beta)
    vx, vy = car.hull.linearVelocity
    ang = car.hull.angle
    fwd = -vx * np.sin(ang) + vy * np.cos(ang)               # car's forward axis is (-sin, cos)
    on_grass = float(all(len(w.tiles) == 0 for w in car.wheels))
    steer = float(car.wheels[0].joint.angle)
    prog = u.tile_visited_count / max(1, len(track))
    return np.array([offset, heading, curv, np.hypot(vx, vy), fwd, car.hull.angularVelocity, steer, on_grass,
                     px, py, ang, vx, vy, prog], dtype=np.float32)


OBST = os.environ.get("CR_OBST", "0") == "1"   # CarRacing with obstacles (obstacles.py): every reset adds the blocks of
                                                # the seed, rewards include the hit penalty, the rich state 2 block fields
RICH_NAMES = ["offset", "heading", "ang3", "ang6", "ang12", "ang20", "fwd_speed", "yaw_rate", "on_grass"]
if OBST:
    RICH_NAMES = RICH_NAMES + ["obs_fwd", "obs_lat"]
RICH_AHEAD = (3, 6, 12, 20)


def rich_from_pose(pts, x, y, angle, vx, vy, yaw_rate, on_grass, betas):
    """Rich driving state from the car pose and the track geometry (all visible in the frame):
    offset / heading at the nearest track point, and the angle (car frame, + = left) to the track points
    3, 6, 12, 20 ahead (= where the road goes), forward speed, yaw rate, on grass. pts (N, 2), betas (N,)."""
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
    i = int(np.argmin(((pts - [x, y]) ** 2).sum(1)))
    b = betas[i]
    offset = ((x - pts[i, 0]) * np.cos(b) + (y - pts[i, 1]) * np.sin(b)) / TRACK_WIDTH
    heading = wrap(angle - b)
    fx, fy = -np.sin(angle), np.cos(angle)
    angs = []
    for k in RICH_AHEAD:
        tx, ty = pts[(i + k) % len(pts)]
        dx, dy = tx - x, ty - y
        angs.append(np.arctan2(fx * dy - fy * dx, fx * dx + fy * dy))
    fwd = fx * vx + fy * vy
    return np.array([offset, heading, *angs, fwd, yaw_rate, on_grass], dtype=np.float32)


def rich_state(env):
    u = env.unwrapped
    pts = np.array([[t[2], t[3]] for t in u.track]); betas = np.array([t[1] for t in u.track])
    car = u.car
    x, y = car.hull.position; vx, vy = car.hull.linearVelocity
    on_grass = float(all(len(w.tiles) == 0 for w in car.wheels))
    s = rich_from_pose(pts, x, y, car.hull.angle, vx, vy, car.hull.angularVelocity, on_grass, betas)
    if OBST:
        import obstacles
        s = np.concatenate([s, obstacles.obstacle_feats(env)]).astype(np.float32)
    return s


def reset_track(env, seed, recolour=False):
    """reset to the track of `seed`; obstacle mode: + the blocks of the seed; recolour: paired new colours (blocks too)."""
    obs, _ = env.reset(seed=int(seed))
    if OBST:
        import obstacles
        obs = obstacles.add(env, seed)
    if recolour:
        obs = recolour_env(env, seed)
        if OBST:
            obs = obstacles.recolour(env, seed)
    return obs


def step_extra(env):
    """extra reward of this env step (obstacle mode: hit penalty, which also slows the car); call after every env.step."""
    if not OBST:
        return 0.0
    import obstacles
    return obstacles.step_penalty(env)


def to_frame(obs):
    """96x96x3 uint8 observation -> 64x64x3 uint8 (bilinear). Unlike World Models we keep the bottom
    status bar (speed, ABS, steering, gyro indicators): it carries velocity information."""
    from PIL import Image
    return np.asarray(Image.fromarray(obs).resize((IMG, IMG), Image.BILINEAR), dtype=np.uint8)


class RandomDriver:
    """Exploratory policy for data collection: smooth random steering (AR(1)), mostly gas,
    occasional brake. Pure uniform noise (World Models' random agent) barely moves the car."""
    def __init__(self, rng):
        self.rng, self.steer, self.gas = rng, 0.0, 0.5
    def __call__(self):
        r = self.rng
        self.steer = float(np.clip(0.8 * self.steer + 0.45 * r.normal(), -1, 1))
        self.gas = float(np.clip(0.9 * self.gas + 0.1 * r.uniform(0.0, 1.0), 0, 1))
        brake = float(r.uniform(0.2, 0.8)) if r.random() < 0.05 else 0.0
        return np.array([self.steer, self.gas, brake], dtype=np.float32)


class NoisyKeeper:
    """Behaviour policy for data collection only (like D4RL's 'medium' policies): lane keeping from
    the TRUE simulator state plus AR(1) action noise of scale `noise`. The world models never see the
    state; they see frames. Sign conventions: steer +1 = right; heading > 0 = car points left of the
    track; offset > 0 = car right of the centre line; curv > 0 = track turns left."""
    def __init__(self, rng, env, noise=0.3, target_speed=None):
        self.rng, self.env, self.noise = rng, env, noise
        self.v = target_speed if target_speed is not None else rng.uniform(25, 45)
        self.n = np.zeros(3)
    def __call__(self):
        s = true_state(self.env)
        off, hd, cv, fwd = s[0], s[1], s[2], s[4]
        steer = 1.5 * hd - 0.6 * off - 1.0 * cv
        gas = 0.05 * (self.v - fwd)
        a = np.array([steer, max(gas, 0.0), max(-gas, 0.0) * 0.5])
        self.n = 0.7 * self.n + self.noise * self.rng.normal(size=3) * np.array([1.0, 0.5, 0.2])
        return np.clip(a + self.n, ACT_LOW, ACT_HIGH).astype(np.float32)


class PursuitDriver:
    """Faster behaviour policy for data collection only (true simulator state + track geometry; the world models
    never see them): pure-pursuit steering towards the track point `look` points ahead, target speed lowered
    before sharp bends (max heading change over the next `horizon` track points), optional AR(1) action noise."""
    def __init__(self, rng, env, vmax=80.0, vmin=25.0, look=6, horizon=20, k_steer=2.0, c_curv=0.6, noise=0.0):
        self.rng, self.env, self.noise = rng, env, noise
        self.vmax, self.vmin, self.look, self.horizon, self.k, self.c = vmax, vmin, look, horizon, k_steer, c_curv
        self.n = np.zeros(3)

    def __call__(self):
        u = self.env.unwrapped
        car, track = u.car, u.track
        px, py = car.hull.position
        pts = np.array([[t[2], t[3]] for t in track])
        i = int(np.argmin(((pts - [px, py]) ** 2).sum(1)))
        tx, ty = pts[(i + self.look) % len(pts)]
        ang = car.hull.angle
        fx, fy = -np.sin(ang), np.cos(ang)                      # forward axis
        dx, dy = tx - px, ty - py
        err = np.arctan2(fx * dy - fy * dx, fx * dx + fy * dy)  # > 0: target to the left
        steer = -self.k * err                                   # steer +1 = right
        b0 = track[i][1]
        bend = max(abs(wrap(track[(i + j) % len(track)][1] - b0)) for j in range(1, self.horizon + 1))
        v_t = self.vmin + (self.vmax - self.vmin) * np.exp(-bend / self.c)
        vx, vy = car.hull.linearVelocity
        fwd = fx * vx + fy * vy
        gas = 0.1 * (v_t - fwd)
        a = np.array([steer, max(gas, 0.0), min(max(-gas, 0.0), 0.8)])
        if self.noise > 0:
            self.n = 0.7 * self.n + self.noise * self.rng.normal(size=3) * np.array([1.0, 0.5, 0.2])
            a = a + self.n
        return np.clip(a, ACT_LOW, ACT_HIGH).astype(np.float32)


# ----------------------------------------------------------------------------- VAE (World Models' ConvVAE)
def build_vae():
    import torch
    import torch.nn as nn

    class ConvVAE(nn.Module):
        def __init__(self, z=Z_DIM):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(3, 32, 4, 2), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                nn.Conv2d(64, 128, 4, 2), nn.ReLU(), nn.Conv2d(128, 256, 4, 2), nn.ReLU(), nn.Flatten())
            self.mu, self.logvar = nn.Linear(1024, z), nn.Linear(1024, z)
            self.fc = nn.Linear(z, 1024)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(), nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
                nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(), nn.ConvTranspose2d(32, 3, 6, 2), nn.Sigmoid())

        def encode(self, x):                      # x: (B,3,64,64) in [0,1]
            h = self.enc(x)
            return self.mu(h), self.logvar(h)

        def decode(self, z):
            return self.dec(self.fc(z).view(-1, 1024, 1, 1))

        def forward(self, x):
            mu, lv = self.encode(x)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            return self.decode(z), mu, lv

    return ConvVAE()


def frames_to_tensor(frames, device):
    import torch
    return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float() / 255.0


# ----------------------------------------------------------------------------- transitions
def load_latents(path):
    """data/latents.npz -> per-episode lists Z (T+1, z), A (T, 3), R (T,)."""
    d = np.load(path)
    n = d["n_act"]
    za = np.split(d["z"], np.cumsum(n + 1)[:-1])
    aa = np.split(d["actions"], np.cumsum(n)[:-1])
    ra = np.split(d["rewards"], np.cumsum(n)[:-1])
    return za, aa, ra


USE_PREV = True     # False (mpc_drive --no_prev): the previous state is replaced by zeros in every model input, for the
                    # pool, the dynamics model and the planner alike (zero columns drop out of the standardised
                    # distances). Meant for states that already contain velocities (the rich state: speed, yaw rate).


def make_input(z, z_prev, a):
    if not USE_PREV:
        z_prev = np.zeros_like(z_prev)
    return np.concatenate([z, z_prev, a], axis=-1).astype(np.float32)


def build_transitions(Zs, As, Rs, episodes):
    """Per episode: Z (T+1, z), A (T, 3), R (T,). Inputs x_t = (z_t, z_{t-1}, a_t);
    targets (z_{t+1} - z_t, r_t), t = 1..T-1. Rows never cross episodes."""
    X, Y, E = [], [], []
    for e in episodes:
        z, a, r = Zs[e], As[e], Rs[e]
        for t in range(1, len(a)):
            X.append(make_input(z[t], z[t - 1], a[t]))
            Y.append(np.concatenate([z[t + 1] - z[t], [r[t]]]))
            E.append(e)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(E)


class Pool:
    """Retrieval pool: nearest transitions to a query in standardised input space (GPU kNN)."""
    def __init__(self, X, Y, device=None, E=None):
        import torch
        self.X, self.Y = X, Y
        self.E = E                                       # episode id per row (rows of an episode are consecutive)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.dev = device or DEVICE
        self.Zt = torch.as_tensor((X - self.mu) / self.sd, device=self.dev)   # same device as the queries

    def nearest_union(self, Q, H):
        """Context of H rows for a set of queries Q (e.g. points along a plan): each query
        contributes its nearest rows in turn until H distinct rows are collected."""
        import torch
        q = torch.as_tensor((np.atleast_2d(Q) - self.mu) / self.sd, device=self.dev, dtype=self.Zt.dtype)
        d = torch.cdist(q, self.Zt)                          # (nq, N)
        k = min(len(self.X), H)
        order = torch.topk(d, k, largest=False).indices.T.reshape(-1).cpu().numpy()   # round-robin
        _, first = np.unique(order, return_index=True)
        return order[np.sort(first)][:H]

    def random(self, H, rng):
        return rng.choice(len(self.X), size=min(H, len(self.X)), replace=False)

    def action_seqs(self, idx, P, D):
        """Logged env actions of rows i, i+1, ..., i+P-1 (same episode; padded with the last available action)
        for each i in idx -> (len(idx), P, 3). Actions sit at X[:, 2D:2D+3] (inputs are (s_t, s_t-1, a_t))."""
        assert self.E is not None, "Pool needs episode ids for action_seqs"
        out = np.empty((len(idx), P, 3))
        for j, i in enumerate(idx):
            for h in range(P):
                k = i + h
                if k >= len(self.X) or self.E[k] != self.E[i]:
                    out[j, h:] = out[j, h - 1] if h > 0 else self.X[i, 2 * D: 2 * D + 3]
                    break
                out[j, h] = self.X[k, 2 * D: 2 * D + 3]
        return out

    def nn_dist(self, Q):
        """Distance from each query to its nearest pool row (standardised input space)."""
        import torch
        q = torch.as_tensor((np.atleast_2d(Q) - self.mu) / self.sd, device=self.dev, dtype=self.Zt.dtype)
        return torch.cdist(q, self.Zt).min(1).values.cpu().numpy()

    def nn_ref(self, n=2000, q=0.95, seed=0):
        """Reference scale for nn_dist: the q-quantile of nearest-OTHER-row distances of n pool rows
        (rows of the same episode excluded would be stricter; consecutive rows are near-duplicates, so we
        exclude the 5 rows before and after each sampled row)."""
        import torch
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.X), size=min(n, len(self.X)), replace=False)
        d = torch.cdist(self.Zt[idx], self.Zt)
        for j, i in enumerate(idx):
            d[j, max(0, i - 5): i + 6] = float("inf")
        return float(np.quantile(d.min(1).values.cpu().numpy(), q))
