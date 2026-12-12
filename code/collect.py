"""Collect CarRacing-v3 rollouts: 30% RandomDriver, 70% NoisyKeeper (lane keeping from the true state
plus action noise ~U(0.1, 0.6); like D4RL behaviour policies, the state is used for collection only).

Each episode -> data/rollouts/ep_XXXX.npz with frames (T+1,64,64,3) and frames96 (T+1,96,96,3) uint8,
true simulator states (T+1, len(STATE_NAMES)), actions (T,3), rewards (T,),
where reward[t] is the env reward after action[t] (summed over the action-repeat frames).
"""
import argparse
import os
from multiprocessing import Pool as MPool

import numpy as np

import common as C


EXPERT = dict(vmax=58, vmin=50, look=6, k_steer=0.8, c_curv=5.0)   # pursuit tuning round 3 (tuning tracks): 870.5


def run_episode(args_ep):
    ep, out_dir, T, repeat, seed0, hires, mix, dr = args_ep
    path = os.path.join(out_dir, f"ep_{ep:04d}.npz")
    if os.path.exists(path):
        return ep, "exists"
    rng = np.random.default_rng(seed0 + ep)
    env = C.make_env(render_mode="rgb_array" if hires else None, domain_randomize=dr)   # hires: + 400x600 render
    obs = C.reset_track(env, seed0 + ep)                 # obstacle mode (CR_OBST=1): + the blocks of the seed
    u = rng.random()
    if mix == "obst":     # obstacle data (CR_OBST=1): mostly the avoiding expert, some plain pursuit (hits blocks)
        import obstacles
        assert C.OBST, "mix obst needs CR_OBST=1"
        sh = float(rng.uniform(0.4, 0.8)); nz = float(rng.uniform(0.0, 0.05))
        if u < 0.15:
            drv, pol = C.RandomDriver(rng), dict(kind="random", noise=-1.0)
        elif u < 0.30:
            drv, pol = obstacles.AvoidDriver(rng, env, shift=sh, noise=0.1), dict(kind="avoid_noisy", noise=0.1)
        elif u < 0.50:
            drv, pol = C.PursuitDriver(rng, env, noise=nz, **EXPERT), dict(kind="expert_noavoid", noise=nz)
        else:
            sc = float(rng.uniform(0.7, 1.0)) if u < 0.65 else 1.0
            drv, pol = (obstacles.AvoidDriver(rng, env, shift=sh, noise=nz, vmax=EXPERT["vmax"] * sc,
                                              vmin=EXPERT["vmin"] * sc), dict(kind="avoid", noise=nz))
    elif mix == "v1":                                       # 30% random, 70% noisy lane keeping (first dataset)
        if u < 0.3:
            drv, pol = C.RandomDriver(rng), dict(kind="random", noise=-1.0)
        else:
            nz = float(rng.uniform(0.1, 0.6))
            drv, pol = C.NoisyKeeper(rng, env, noise=nz), dict(kind="keeper", noise=nz)
    elif mix == "fast":   # expert ABOVE the v2 speed range (v2 data max 61.5): readers must read speeds the students reach
        vmax = float(rng.uniform(60, 85)); nz = float(rng.uniform(0.0, 0.05)) if u < 0.7 else 0.1
        cfg = dict(EXPERT, vmax=vmax, vmin=vmax * EXPERT["vmin"] / EXPERT["vmax"])
        drv, pol = C.PursuitDriver(rng, env, noise=nz, **cfg), dict(kind="expert_fast", noise=nz)
    else:   # v2: fast expert data. Expert noise sweep (tuning tracks): noise 0 -> 886, 0.02 -> 885, 0.05 -> 763,
            # 0.1 -> 421, 0.2 -> -55, so the expert data uses small noise; a minority with noise 0.1 adds mistakes.
        if u < 0.15:
            drv, pol = C.RandomDriver(rng), dict(kind="random", noise=-1.0)
        elif u < 0.30:                                    # mistakes and recoveries
            drv, pol = C.PursuitDriver(rng, env, noise=0.1, **EXPERT), dict(kind="expert_noisy", noise=0.1)
        elif u < 0.50:                                    # expert at a reduced speed (speed diversity)
            sc = float(rng.uniform(0.7, 1.0)); nz = float(rng.uniform(0.0, 0.05))
            cfg = dict(EXPERT, vmax=EXPERT["vmax"] * sc, vmin=EXPERT["vmin"] * sc)
            drv, pol = C.PursuitDriver(rng, env, noise=nz, **cfg), dict(kind="expert_slow", noise=nz)
        else:
            nz = float(rng.uniform(0.0, 0.05))
            drv, pol = C.PursuitDriver(rng, env, noise=nz, **EXPERT), dict(kind="expert", noise=nz)
    for _ in range(C.SKIP_START):                         # zoom-in phase, no control
        obs, *_ = env.step(np.zeros(3, np.float32))
    F, F96, A, R, S, FH, RS = [], [], [], [], [], [], []
    done = False
    while len(A) < T and not done:
        a = drv()
        F.append(C.to_frame(obs)); F96.append(obs.copy()); S.append(C.true_state(env)); RS.append(C.rich_state(env))
        if hires:
            FH.append(env.render())
        r_sum = 0.0
        for _ in range(repeat):
            obs, r, term, trunc, _ = env.step(a)
            r_sum += r + C.step_extra(env)
            if term or trunc:
                done = True
                break
        A.append(a); R.append(r_sum)
    F.append(C.to_frame(obs)); F96.append(obs.copy()); S.append(C.true_state(env)); RS.append(C.rich_state(env))   # final frame (T+1 frames / states)
    if hires:
        FH.append(env.render())
    env.close()
    tmp = os.path.join(out_dir, f"tmp_{os.getpid()}_ep_{ep:04d}.npz")   # atomic write; "tmp_" never matches
                                                         # the ep_*.npz pattern, so a preempted job leaves no
    np.savez_compressed(tmp, frames=np.asarray(F), actions=np.asarray(A, np.float32),   # partial ep_*.npz
                        rewards=np.asarray(R, np.float32), states=np.asarray(S),
                        frames96=np.asarray(F96), policy=pol["kind"], noise=pol["noise"], rich=np.asarray(RS),
                        **({"frames_hi": np.asarray(FH)} if hires else {}))
    os.replace(tmp, path)
    return ep, len(A)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--T", type=int, default=250, help="control steps per episode (after action repeat)")
    p.add_argument("--repeat", type=int, default=C.REPEAT, help="action repeat (frames per control step)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed0", type=int, default=100000)
    p.add_argument("--out", default="data/rollouts")
    p.add_argument("--hires", action="store_true", help="also store the 400x600 rgb_array render (frames_hi)")
    p.add_argument("--domain_randomize", action="store_true", help="random colours (evaluation sets only)")
    p.add_argument("--mix", default="v1", choices=["v1", "v2", "fast", "obst"],
                   help="behaviour policy mix: v1 = random + noisy lane keeping; v2 = tuned pursuit expert (+ noise, "
                        "slower variants) + random")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(e, a.out, a.T, a.repeat, a.seed0, a.hires, a.mix, a.domain_randomize) for e in range(a.n_episodes)]
    with MPool(a.workers) as pool:
        for ep, n in pool.imap_unordered(run_episode, jobs):
            print(f"episode {ep}: {n}", flush=True)
