"""Animated GIFs for the README, all from OUR agent (jobs/video.sbatch -> results/video/<task>_{std,rc}.npz: the frames
the agent saw during one test episode, training colours and unseen colours). One GIF per task, the two colourings side
by side, with the episode outcome under each panel. python code/make_readme_media.py -> docs/media/<task>.gif"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

S = 256
TASKS = {"cr": ("CarRacing - our VLM student", "return"),
         "ob": ("CarRacing with obstacles - our VLM student", "return"),
         "ll": ("LunarLander - our VLM student", "landed"),
         "rc": ("Reacher - our planner on the VLM-read state", "reacher")}


def label(task, t):
    e = json.load(open(f"results/video/{task}_{t}.json"))["episodes"][0]
    name = "training colours" if t == "std" else "unseen colours"
    if task in ("cr", "ob"):
        s = f"{name}: return {e['ret']:.0f}, lap {100 * e['progress']:.0f}%"
        return s + (f", blocks touched {e['hits']}" if e.get("hits", -1) >= 0 else "")
    if task == "ll":
        return f"{name}: return {e['ret']:.0f}, " + ("landed" if e["landed"] else "not landed")
    return f"{name}: return {e['ret']:.1f}, " + ("on target" if e["landed"] else "not on target")


def clean_window(task, t, min_len=60):
    """CarRacing: longest run of decisions with no block touched (step reward > -10) and no 3 consecutive decisions
    without a new tile (on grass / not progressing: reward <= -0.39), from the per-step rewards logged by mpc_drive.
    Returns (first frame, last frame) of the excerpt; frame i is the frame after decision i (frame 0 = start)."""
    r = np.array([l["r"] for l in json.load(open(f"results/video/{task}_{t}.json"))["episodes"][0]["log"]])
    bad = r < -10
    idle = r <= -0.39
    for i in range(len(r)):                      # 3 idle decisions in a row: mark the whole run as bad
        if i >= 2 and idle[i] and idle[i - 1] and idle[i - 2]:
            bad[i - 2:i + 1] = True
    best, start = (0, 0), None
    for i, b in enumerate(list(bad) + [True]):
        if not b and start is None:
            start = i
        if b and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    a, b = best
    assert b - a >= min_len, (task, t, best)
    return a + 1, b + 1                           # frames after decisions a..b-1


def gif(task, step=1, max_frames=240, ms=70):
    F = [np.load(f"results/video/{task}_{t}.npz")["frames"] for t in ("std", "rc")]
    title, _ = TASKS[task]
    labs = [label(task, t) for t in ("std", "rc")]
    if task in ("cr", "ob"):                     # excerpt: on the road, no block touched (both colourings)
        W = [clean_window(task, t) for t in ("std", "rc")]
        L = min(b - a for a, b in W)
        F = [f[a:a + L] for f, (a, _) in zip(F, W)]
        labs = [s.split(":")[0] + "\nexcerpt: on the road, no block touched" for s in labs]
        print(task, "windows", W, "length", L)
    n = min(len(F[0]), len(F[1]))
    idx = np.arange(0, n, max(step, int(np.ceil(n / max_frames))))
    H = int(round(S * F[0].shape[1] / F[0].shape[2]))     # panel height: keep the frame's aspect ratio
    frames = []
    for i in idx:
        im = Image.new("RGB", (2 * S + 12, H + 60), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.text((6, 4), title, fill=(20, 20, 20))
        for j in range(2):
            f = Image.fromarray(F[j][i]).resize((S, H), Image.NEAREST)
            im.paste(f, (4 + j * (S + 4), 20))
            lab = labs[j] if "\n" in labs[j] else labs[j].replace(": ", "\n", 1)
            dr.multiline_text((6 + j * (S + 4), H + 24), lab, fill=(60, 60, 60))
        frames.append(im)
    os.makedirs("docs/media", exist_ok=True)
    out = f"docs/media/{task}.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(out, len(frames), "frames", os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    for t in TASKS:
        if all(os.path.exists(f"results/video/{t}_{c}.npz") for c in ("std", "rc")):
            gif(t)
        else:
            print("missing", t)
