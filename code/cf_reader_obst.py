"""Reader-level counterfactual on CarRacing with obstacles (CR_OBST=1): the same image except that the blocks are on the
other side of the road. Two copies of a test track, the actual block layout (A) and the mirrored one (B, obstacles.add
with CR_OBST_FLIP=1: same blocks, other side), are driven with the same actions by a centre-line pursuit driver (it never
touches a block in either layout, so the car pose is identical in A and B; checked at every decision). At every decision
with a block ahead, both frames go through a reader. A reader that reads the block itself changes its block-side
reading (obs_lat) as the true value changes, and leaves the road variables unchanged.
python code/cf_reader_obst.py --encoder vlmstate:results/vlmft/qwen2b_obst_nz --out results/counterfactual/obst_reader_vlm.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CR_OBST", "1")
import common as C  # noqa: E402
import encoders as E  # noqa: E402

VIEW = 30.0


def mirrored(env):
    """frame and rich state of the same moment with every block moved to its mirror position about the road centre
    (render only: the blocks' polygons and positions are swapped in, rendered, and restored; physics untouched)."""
    u = env.unwrapped
    n = len(u.obstacles)
    k0 = len(u.road_poly) - n                               # obstacles.add appends the blocks last
    saved = ([(dict(o)) for o in u.obstacles], list(u.road_poly[k0:]))
    for j, o in enumerate(u.obstacles):
        _, _, tx, ty = u.track[o["i"]]
        d = 2 * (np.array([tx, ty]) - np.array([o["x"], o["y"]]))
        poly = o["poly"] + d
        o.update(x=o["x"] + d[0], y=o["y"] + d[1], poly=poly)
        u.road_poly[k0 + j] = ([tuple(p) for p in poly], u.road_poly[k0 + j][1])
    try:
        f = u._render("state_pixels")
        s = C.rich_state(env)
    finally:
        for o, so in zip(u.obstacles, saved[0]):
            o.clear(); o.update(so)
        u.road_poly[k0:] = saved[1]
    return f, s


def paired_frames(seed, max_dec):
    import obstacles
    env = C.make_env()
    obs = C.reset_track(env, seed)
    for _ in range(C.SKIP_START):
        obs, *_ = env.step(np.zeros(3, np.float32))
    drv = obstacles.AvoidDriver(np.random.default_rng(seed), env)
    FA, FB, SA, SB = [], [], [], []
    iF = C.RICH_NAMES.index("obs_fwd")
    for _ in range(max_dec):
        sa = C.rich_state(env)
        if sa[iF] < VIEW - 1:
            fb, sb = mirrored(env)
            if sb[iF] < VIEW - 1:
                fa = env.unwrapped._render("state_pixels")    # both frames rendered at the same moment (the hit
                FA.append(fa); FB.append(fb); SA.append(sa); SB.append(sb)   # penalty can change the speed bars)
        a = drv()
        done = False
        for _ in range(C.REPEAT):
            obs, r, term, trunc, _ = env.step(a)
            C.step_extra(env)
            done |= term or trunc
        if done:
            break
    env.close()
    return FA, FB, SA, SB


def main(a):
    enc = E.make_encoder(a.encoder, None)
    FA, FB, SA, SB = [], [], [], []
    for k in a.seeds:
        fa, fb, sa, sb = paired_frames(a.seed_offset + k, a.max_dec)
        FA += fa; FB += fb; SA += sa; SB += sb
        print(f"track {k}: {len(fa)} paired frames with a block ahead", flush=True)
    SA, SB = np.asarray(SA), np.asarray(SB)
    RA, RB = enc.encode_batch(FA, SA), enc.encode_batch(FB, SB)
    names = list(C.RICH_NAMES)
    iL = names.index("obs_lat")
    dT, dR = SB[:, iL] - SA[:, iL], RB[:, iL] - RA[:, iL]
    big = np.abs(dT) > 1.0
    sd = SA.std(0) + 1e-6
    road = [names.index(v) for v in ("offset", "heading", "ang3", "ang6", "ang12", "ang20", "fwd_speed")]
    out = {
        "encoder": a.encoder, "n_pairs": int(len(SA)),
        "obs_lat_true_change_mean_abs": float(np.abs(dT).mean()),
        "obs_lat_read_change_mean_abs": float(np.abs(dR).mean()),
        "obs_lat_change_corr": float(np.corrcoef(dT, dR)[0, 1]),
        "obs_lat_change_slope": float(np.polyfit(dT, dR, 1)[0]),
        "obs_lat_sign_agreement": float(np.mean(np.sign(dR[big]) == np.sign(dT[big]))),
        "obs_lat_err_A": float(np.abs(RA[:, iL] - SA[:, iL]).mean()),
        "obs_lat_err_B": float(np.abs(RB[:, iL] - SB[:, iL]).mean()),
        # invariance: change of the road readings between the two images (in data std), vs the reader's own error
        "road_change_std": {names[j]: float(np.abs(RB[:, j] - RA[:, j]).mean() / sd[j]) for j in road},
        "road_err_std": {names[j]: float(np.abs(RA[:, j] - SA[:, j]).mean() / sd[j]) for j in road},
    }
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out.replace(".json", ".npz"), SA=SA, SB=SB, RA=RA, RB=RB)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10, 30)))
    p.add_argument("--seed_offset", type=int, default=1_000_000)
    p.add_argument("--max_dec", type=int, default=237)
    p.add_argument("--out", required=True)
    main(p.parse_args())
