"""Replay the trained update arm and report what the multiplier does."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_phys_update as t                                  # noqa: E402

CKPT = os.path.join("checkpoints", "phys_update", "calce",
                    "update_seed1.pt")


def main() -> None:
    caps, feats, train_cells, test_cell, W, sps, eol, lo, hi, lo_i, hi_i = \
        t.calce_data()
    lo, hi = float(lo), float(hi)
    seq = (caps[test_cell] - lo) / (hi - lo + t.EPS)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = t.build("update", W)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    q0 = float(seq[0])
    d = float(seq[499])
    hist = [float(v) for v in seq[500 - W:500]]
    mults, ss, ds = [], [], []
    ctx = torch.tensor([[q0, 0.0]], dtype=torch.float32, device=t.DEV)
    with torch.no_grad():
        for _ in range(300):
            x = torch.tensor(np.asarray(hist[-W:], dtype=np.float32),
                            dtype=torch.float32,
                            device=t.DEV)[None, :, None]
            q0t = torch.tensor([[q0]], dtype=torch.float32, device=t.DEV)
            dt = torch.tensor([[d]], dtype=torch.float32, device=t.DEV)
            s = torch.relu(q0t - dt)
            mult = m(x, ctx=ctx, return_mult=True)
            k = torch.nn.functional.softplus(
                m.phys_prior_module.k_log).detach().item()
            d = d - k * float(s.item()) * float(mult.item())
            mults.append(float(mult.item()))
            ss.append(float(s.item()))
            ds.append(d)
            hist.append(d)
    mults, ss, ds = map(np.asarray, (mults, ss, ds))
    print(f"k {float(torch.nn.functional.softplus(m.phys_prior_module.k_log).detach()):.5f}")
    print(f"mult mean {mults.mean():.4f}  std {mults.std():.4f}  "
          f"min {mults.min():.4f}  max {mults.max():.4f}")
    for a, b in ((0, 50), (50, 100), (100, 140), (140, 200), (200, 300)):
        print(f"  steps {a:3d}-{b:3d}  mult {mults[a:b].mean():.4f} "
              f"(sd {mults[a:b].std():.4f})  s {ss[a:b].mean():.4f}  "
              f"final D {ds[b - 1]:.4f}")
    print(f"corr(mult, s) {np.corrcoef(mults, ss)[0, 1]:+.3f}   "
          f"corr(mult, step) {np.corrcoef(mults, np.arange(len(mults)))[0, 1]:+.3f}")
    # Same k with the multiplier held at 1.
    d1 = float(seq[499])
    k = float(torch.nn.functional.softplus(
        m.phys_prior_module.k_log).detach())
    for _ in range(300):
        d1 = d1 - k * (q0 - d1)
    print(f"multiplier=1 with the same k: final D {d1:.4f}")


if __name__ == "__main__":
    main()