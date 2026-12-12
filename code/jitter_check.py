"""Reading jitter of the fine-tuned readers (VLM v5 vs CNN v5): on held-out episodes (standard colours: rollouts_v2
episodes 170-199; unseen colours: rollouts_dr_eval), per state variable:
  rmse      : reading error (read - true), in units of the variable's std on these frames
  jitter    : RMS of the frame-to-frame change of the error, (e_t - e_{t-1}), same units -> high-frequency noise that
              the planner sees as fake motion when it compares s_t and s_{t-1}
  hf_share  : jitter^2 / (2 * rmse^2) (1 = white noise, 0 = slowly varying bias)
  big       : fraction of frames with |error| > 1 std
Angles are wrapped to (-pi, pi]. Writes results/diag/jitter.json.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import encoders as E
import vlm_finetune as VF

ANGLES = [1, 2, 3, 4, 5]


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def stats(read, true, ep):
    e = read - true
    e[:, ANGLES] = wrap(e[:, ANGLES])
    sd = true.std(0) + 1e-9
    same = ep[1:] == ep[:-1]                                  # consecutive frames of the same episode
    de = e[1:][same] - e[:-1][same]
    de[:, ANGLES] = wrap(de[:, ANGLES])
    rmse = np.sqrt((e ** 2).mean(0)) / sd
    jit = np.sqrt((de ** 2).mean(0)) / sd
    return {n: {"rmse": float(rmse[i]), "jitter": float(jit[i]), "hf_share": float(jit[i] ** 2 / (2 * rmse[i] ** 2 + 1e-12)),
                "big": float((np.abs(e[:, i]) > sd[i]).mean())} for i, n in enumerate(C.RICH_NAMES[:8])}


def main():
    sets = {"standard": ("data/rollouts_v2", "data/states_truerich_v2.npz", slice(170, 200)),
            "unseen": ("data/rollouts_dr_eval", "data/states_truerich_dreval.npz", slice(0, 30))}
    out = {}
    for sname, (ro, lab, sl) in sets.items():
        F, Z = VF.load_set(ro, lab)
        F, Z = F[sl], Z[sl]
        ep = np.concatenate([np.full(len(f), i) for i, f in enumerate(F)])
        Fa, Za = np.concatenate(F), np.concatenate(Z).astype(np.float64)
        m = VF.on_road(Za)
        for rname, spec in (("VLM v5", "vlmstate:results/vlmft/qwen2b_v5"), ("CNN v5", "cnnstate:results/vlmft/cnn_v5")):
            enc = E.make_encoder(spec)
            R = enc.encode_batch(Fa, None).astype(np.float64)
            out[f"{rname} / {sname} / all"] = stats(R, Za, ep)
            out[f"{rname} / {sname} / on-road"] = stats(R[m], Za[m], ep[m])
            del enc
            print(f"done {rname} {sname}: {len(Fa)} frames", flush=True)
    os.makedirs("results/diag", exist_ok=True)
    json.dump(out, open("results/diag/jitter.json", "w"), indent=1)
    for k, v in out.items():
        if k.endswith("all"):
            print(k)
            for n, d in v.items():
                print(f"   {n:9s} rmse {d['rmse']:.2f} jitter {d['jitter']:.2f} hf {d['hf_share']:.2f} big {d['big']:.2f}")


if __name__ == "__main__":
    main()
