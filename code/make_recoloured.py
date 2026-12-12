"""Domain-randomisation-matched recolourings of the training frames (for train_vae.py --recoloured).

CarRacing's domain_randomize draws the road, background and grass colours independently (each uniform in
[0, 210]^3; grass = background + 20 on one channel). The standard frames have known fixed colours (road 102 + small
per-tile offset, background (102, 204, 102), grass (102, 230, 102)), so each region can be found exactly and
recoloured the same way. Kerbs, car, anti-aliased edges and the status bar (bottom 12 rows) are left unchanged.
Uses only the factor structure of the randomisation, never a frame from a randomised track.
Output: data/recoloured.npz with rc (N_frames, K, 64, 64, 3) uint8, aligned with train_vae.load_all's order
(sorted episodes, frames in time order).
"""
import argparse
import glob
import os

import numpy as np

import common as C

ROAD, BG, GRASS = np.array([102, 102, 102]), np.array([102, 204, 102]), np.array([102, 230, 102])
OBST = np.array([40, 70, 230])            # obstacles.OBST_COLOR


def region_masks(f):
    """f (96, 96, 3) uint8 -> boolean masks road, bg, grass (status bar rows excluded)."""
    x = f.astype(int)
    play = np.zeros(f.shape[:2], bool); play[:84] = True
    road = (np.abs(x - ROAD).max(-1) <= 6) & (np.ptp(x, -1) <= 2) & play       # grey, 102..108
    bg = (np.abs(x - BG).max(-1) <= 6) & play
    grass = (np.abs(x - GRASS).max(-1) <= 6) & play
    return road, bg, grass


def recolour(f, rng):
    road, bg, grass = region_masks(f)
    x = f.astype(float)
    new_road = rng.uniform(0, 210, 3)
    new_bg = rng.uniform(0, 210, 3)
    new_grass = new_bg.copy(); new_grass[rng.integers(3)] += 20
    out = x.copy()
    out[road] = new_road + (x[road] - ROAD)                          # keep the per-tile variation
    out[bg] = new_bg
    out[grass] = new_grass
    # anti-aliased edges between background and grass patches stay green otherwise (a residue of the original
    # colours); clearly green unmasked pixels get the new background colour (car and kerbs are red / white)
    play = np.zeros(f.shape[:2], bool); play[:84] = True
    edge = play & ~(road | bg | grass) & (x[..., 1] > x[..., 0] + 40) & (x[..., 1] > x[..., 2] + 40)
    out[edge] = new_bg
    blk = play & (np.abs(x - OBST).max(-1) <= 8)                    # obstacle blocks (obstacles.py), if any
    if blk.any():                                                   # (no extra random draw without blocks)
        out[blk] = rng.uniform(0, 255, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/rollouts")
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--out", default="data/recoloured.npz")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    paths = sorted(glob.glob(os.path.join(a.data, "ep_*.npz")))
    out, cover = [], []
    for i, pth in enumerate(paths):
        F96 = np.load(pth)["frames96"]
        for f in F96:
            r, b, g = region_masks(f)
            cover.append((r.mean() + b.mean() + g.mean()) / (84 / 96))
            out.append(np.stack([C.to_frame(recolour(f, rng)) for _ in range(a.K)]))
        if i % 50 == 0:
            print(f"{i + 1}/{len(paths)} episodes", flush=True)
    rc = np.asarray(out, np.uint8)
    np.savez_compressed(a.out, rc=rc)
    print(f"saved {a.out}: {rc.shape}; recoloured share of the play area: mean {np.mean(cover):.3f}, "
          f"min {np.min(cover):.3f}", flush=True)
