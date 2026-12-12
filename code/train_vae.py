"""Train World Models' ConvVAE on the collected frames, then encode every episode.

Loss as in World Models: per-image squared-error reconstruction + KL with a free-bits tolerance
(KL is not penalised below kl_tol * z_dim nats). Output: models/vae.pt, data/latents.npz
(z = posterior mean for every frame, plus actions, rewards and episode ids).
"""
import argparse
import glob
import os
import time

import numpy as np
import torch

import common as C


def colour_jitter(x, p):
    """Random colour change of a batch (B, 3, H, W) in [0, 1], applied to each image with probability p:
    random channel permutation, per-channel gain U(0.5, 1.5) and offset U(-0.25, 0.25), and with probability 0.2
    a partial mix towards grey. Geometry is unchanged. Covers CarRacing's domain_randomize colour changes
    (road, grass, background) without ever using them."""
    B = x.shape[0]
    dev = x.device
    out = x.clone()
    sel = torch.rand(B, device=dev) < p
    if not sel.any():
        return out
    xs = x[sel]
    n = xs.shape[0]
    perm = torch.stack([torch.randperm(3, device=dev) for _ in range(n)])            # (n, 3)
    xs = torch.gather(xs, 1, perm[:, :, None, None].expand(-1, -1, *xs.shape[2:]))
    gain = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.5, 1.5)
    bias = torch.empty(n, 3, 1, 1, device=dev).uniform_(-0.25, 0.25)
    xs = xs * gain + bias
    grey = (torch.rand(n, 1, 1, 1, device=dev) < 0.2).float() * torch.rand(n, 1, 1, 1, device=dev)
    xs = xs * (1 - grey) + xs.mean(1, keepdim=True) * grey
    out[sel] = xs.clamp(0, 1)
    return out


def load_all(paths):
    F, A, R = [], [], []
    for pth in paths:
        d = np.load(pth)
        F.append(d["frames"]); A.append(d["actions"]); R.append(d["rewards"])
    return F, A, R


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/rollouts")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--kl_tol", type=float, default=0.5)
    p.add_argument("--out_model", default="models/vae.pt")
    p.add_argument("--out_latents", default="data/latents.npz")
    p.add_argument("--recoloured", default=None,
                   help="data/recoloured.npz (make_recoloured.py): with probability --p_rc the INPUT is a region-wise "
                        "recolouring of the frame; the target stays the original frame")
    p.add_argument("--p_rc", type=float, default=0.8)
    p.add_argument("--augment", type=float, default=0.0,
                   help="probability of a random colour change of the INPUT; the target stays the original frame, "
                        "so the encoder must discard colour (colour-canonicalising VAE). 0 = World Models VAE")
    p.add_argument("--seed", type=int, default=0, help="training seed; 0 = original runs")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = C.DEVICE
    paths = sorted(glob.glob(os.path.join(a.data, "ep_*.npz")))
    F, A, R = load_all(paths)
    frames = np.concatenate(F)
    print(f"{len(paths)} episodes, {len(frames)} frames", flush=True)

    vae = C.build_vae().to(dev)
    opt = torch.optim.Adam(vae.parameters(), lr=a.lr)
    X = torch.as_tensor(frames, device=dev)                       # uint8 on GPU (~12 KB/frame)
    n = len(X)
    RC = None
    if a.recoloured:
        RC = torch.as_tensor(np.load(a.recoloured)["rc"], device=dev)   # (n, K, 64, 64, 3) uint8
        assert RC.shape[0] == n and RC.shape[2:] == X.shape[1:], (RC.shape, X.shape)
    for ep in range(a.epochs):
        t0, perm, tot_r, tot_k = time.time(), torch.randperm(n, device=dev), 0.0, 0.0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            x = X[idx].permute(0, 3, 1, 2).float() / 255.0
            x_in = colour_jitter(x, a.augment) if a.augment > 0 else x
            if RC is not None:                                    # region-wise recolouring (DR-matched)
                use = torch.rand(len(idx), device=dev) < a.p_rc
                if use.any():
                    k = torch.randint(0, RC.shape[1], (int(use.sum()),), device=dev)
                    x_in = x_in.clone()
                    x_in[use] = RC[idx[use], k].permute(0, 3, 1, 2).float() / 255.0
            xr, mu, lv = vae(x_in)
            rec = ((xr - x) ** 2).sum((1, 2, 3)).mean()           # target: the ORIGINAL frame
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = rec + torch.clamp(kl, min=a.kl_tol * C.Z_DIM)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_r += rec.item() * len(x); tot_k += kl.item() * len(x)
        print(f"epoch {ep}: rec {tot_r / n:.2f} kl {tot_k / n:.2f} ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(a.out_model), exist_ok=True)
    torch.save(vae.state_dict(), a.out_model)

    vae.eval(); Z = []
    with torch.no_grad():
        for f in F:
            Z.append(vae.encode(C.frames_to_tensor(f, dev))[0].cpu().numpy())
    np.savez_compressed(a.out_latents, z=np.concatenate(Z), actions=np.concatenate(A),
                        rewards=np.concatenate(R), n_act=np.array([len(x) for x in A]),
                        paths=np.array(paths))
    print("saved", a.out_model, a.out_latents, flush=True)
