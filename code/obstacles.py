"""CarRacing with obstacles (prototype).

After a normal reset (the track of the seed is unchanged), `add(env, seed)` places static blocks on the road: one every
`spacing` track points (jittered), starting `start` points after the start line, each covering one half of the road
(left or right at random). The blocks are drawn with the road (after it, so on top) but are not physical bodies (with
static Box2D bodies the car got stuck against a block for the rest of the episode): `step_penalty(env)` returns
-HIT_PENALTY at the first frame of every new contact with a block and cuts the car's speed to HIT_SLOW of its value.

Extra state (car frame, visible in the frame): `obstacle_feats(env)` -> (fwd, lat) of the nearest block ahead within
VIEW units (fwd = distance along the car's forward axis, lat = + left), or (VIEW, 0) if none is ahead.
`AvoidDriver`: the pursuit expert with the target point shifted to the free half of the road near a block.
"""
import os

import numpy as np

import common as C

HIT_PENALTY = 20.0
HIT_SLOW = 0.3
VIEW = 30.0                     # how far ahead a block counts as "visible" (world units; the zoomed frame shows ~35)
BLOCK_HALF = (2.0, 2.0)         # half extents (lateral, along-track), world units; road half-width = TRACK_WIDTH ~ 6.7
OBST_COLOR = np.array([40.0, 70.0, 230.0])      # blue: unlike the red car and the red/white kerbs
OBST_SEED_OFFSET = 5_555_555


def add(env, seed, spacing=30, start=25, side_frac=0.5, color=None, shape="box"):
    """shape: box (training) or tri (test-time visual change: a triangle inside the same footprint, same hit area)."""
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
    u = env.unwrapped
    rng = np.random.default_rng(int(seed) + OBST_SEED_OFFSET)
    remove(env)
    n = len(u.track)
    idx, i = [], start
    while i < n - 10:
        idx.append(i)
        i += int(spacing + rng.integers(-6, 7))
    u.obstacles = []
    u.obst_color = np.array(OBST_COLOR if color is None else color, dtype=np.float64)
    for i in idx:
        _, beta, x, y = u.track[i]
        side = rng.choice([-1.0, 1.0])
        if os.environ.get("CR_OBST_FLIP", "0") == "1":     # counterfactual layout: the same block on the other side
            side = -side
        lat = side * side_frac * TRACK_WIDTH                      # + = to the left of the driving direction
        # CarRacing: road edges = (x -+ W cos b, y -+ W sin b): lateral axis (cos b, sin b), forward axis (-sin b, cos b)
        cx, cy = x - lat * np.cos(beta), y - lat * np.sin(beta)
        hw, hl = BLOCK_HALF
        lx, ly = np.cos(beta), np.sin(beta); fx, fy = -np.sin(beta), np.cos(beta)
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1)) if shape == "box" else ((-1, -1), (1, -1), (0, 1))
        poly = [(cx + sx * hw * lx + sf * hl * fx, cy + sx * hw * ly + sf * hl * fy) for sx, sf in corners]
        u.road_poly.append((poly, u.obst_color))               # colour array shared: recolouring changes it in place
        u.obstacles.append(dict(i=i, x=cx, y=cy, beta=beta, poly=np.array(poly)))
    u.obst_contact = False
    u.obst_hits = 0
    u.state = u._render("state_pixels")
    return u.state


def remove(env):
    u = env.unwrapped
    if getattr(u, "obstacles", None):
        u.road_poly = [p for p in u.road_poly if p[1] is not u.obst_color]
    u.obstacles = []


def recolour(env, seed):
    """unseen-colours test: blocks get a random colour too (drawn from a separate stream)."""
    u = env.unwrapped
    rng = np.random.default_rng(int(seed) + OBST_SEED_OFFSET + 1)
    u.obst_color[:] = rng.uniform(0, 255, size=3)
    u.state = u._render("state_pixels")
    return u.state


def _car_in_block(u, margin=(1.2, 2.2)):                 # car half-width ~1.2, half-length ~2.2
    px, py = u.car.hull.position
    for o in u.obstacles:
        b = o["beta"]
        dx, dy = px - o["x"], py - o["y"]
        lat = dx * np.cos(b) + dy * np.sin(b)
        fwd = -dx * np.sin(b) + dy * np.cos(b)
        if abs(lat) < BLOCK_HALF[0] + margin[0] and abs(fwd) < BLOCK_HALF[1] + margin[1]:
            return True
    return False


def step_penalty(env):
    """call once per env.step: -HIT_PENALTY when a new contact with a block starts, else 0."""
    u = env.unwrapped
    if not getattr(u, "obstacles", None):
        return 0.0
    c = _car_in_block(u)
    pen = -HIT_PENALTY if (c and not u.obst_contact) else 0.0
    if pen < 0:
        for b in [u.car.hull] + [w for w in u.car.wheels]:
            b.linearVelocity = (b.linearVelocity[0] * HIT_SLOW, b.linearVelocity[1] * HIT_SLOW)
            b.angularVelocity *= HIT_SLOW
    u.obst_hits += int(c and not u.obst_contact)
    u.obst_contact = c
    return pen


def obstacle_feats(env, return_block=False):
    """(fwd, lat) of the nearest block ahead in the car frame (lat + = left), (VIEW, 0) if none within VIEW."""
    u = env.unwrapped
    car = u.car
    px, py = car.hull.position; ang = car.hull.angle
    fx, fy = -np.sin(ang), np.cos(ang)
    best, blk = (VIEW, 0.0), None
    for o in getattr(u, "obstacles", []):
        dx, dy = o["x"] - px, o["y"] - py
        fwd = fx * dx + fy * dy
        lat = fx * dy - fy * dx                        # cross(forward, d): + = left (as in rich_from_pose)
        if -BLOCK_HALF[1] < fwd < best[0] and abs(lat) < 2.5 * C_track_width():
            best, blk = (fwd, lat), o
    return (np.array(best, np.float32), blk) if return_block else np.array(best, np.float32)


def C_track_width():
    from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
    return TRACK_WIDTH


class AvoidDriver(C.PursuitDriver):
    """Pursuit expert that steers to the free half of the road when a block is ahead (privileged: block positions)."""
    def __init__(self, rng, env, avoid_dist=25.0, shift=0.55, **kw):
        from collect import EXPERT
        super().__init__(rng, env, **{**EXPERT, **kw})
        self.avoid_dist, self.shift = avoid_dist, shift

    def __call__(self):
        u = self.env.unwrapped
        f, o = obstacle_feats(self.env, return_block=True)
        if o is None or f[0] >= self.avoid_dist:
            return super().__call__()
        # temporarily move the pursuit target: shift the track points laterally away from the block
        from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
        b = o["beta"]
        side_blk = np.sign((o["x"] - u.track[o["i"]][2]) * np.cos(b) + (o["y"] - u.track[o["i"]][3]) * np.sin(b))
        sh = -side_blk * self.shift * TRACK_WIDTH          # opposite side, along (cos b, sin b)
        orig = u.track
        u.track = [(t[0], t[1], t[2] + sh * np.cos(t[1]), t[3] + sh * np.sin(t[1])) for t in orig]
        try:
            a = super().__call__()
        finally:
            u.track = orig
        a[1] = min(a[1], 0.6)                              # a little slower past the block
        return a
