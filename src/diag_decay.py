"""Mechanism controls for the recurrent-decay physics path.

The physics here does not pass through the cross-scale attention: it modulates
alpha inside every GDN layer, so its gradient path is the recurrence itself.
The controls are the same three as elsewhere (real / shuffled / flat IR
windows) plus the learned gamma_ir values, which say whether the model kept
the coupling at all (init 0.018).

Usage:
  python src/diag_decay.py --ckpt checkpoints/decay/A_main_seed1.pt
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                        # noqa: E402
from test_physics_ir_seeds import load_data, EPS, IR_IDX, DEV  # noqa: E402
from train_per_sp import window_std                          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/decay/A_main_seed1.pt")
    ap.add_argument("--life-frac", type=float, default=0.9)
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    start = int(len(seq) * a.life_frac)

    X = np.stack([seq[i - W:i] for i in range(start, len(seq))])[:, :, None]
    P = np.stack([ir[i - W:i] for i in range(start, len(seq))])[:, :, None]
    truth = seq[start:]
    wm = X[:, :, 0].mean(axis=1)
    ws = np.array([window_std(x[:, 0]) + EPS for x in X])

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_gdn_model(multiscale=True, stage_query=True,
                            input_dim=ck["input_dim"], window_size=W,
                            output_len=1, readout="last", use_physics=True)
    model.load_state_dict(ck["state_dict"])
    model.to(DEV)
    model.eval()

    gammas = []
    for i, b in enumerate(model.branches):
        for j, layer in enumerate(b.layers):
            g = layer["gdn"].gamma_ir
            gammas.append((i, j, float(torch.nn.functional.softplus(g))))
    print("gamma_ir (branch, layer, softplus):", gammas)

    x = torch.tensor(X.astype(np.float32)).to(DEV)
    p_real = torch.tensor(P.astype(np.float32)).to(DEV)
    perm = torch.randperm(p_real.shape[0],
                          generator=torch.Generator().manual_seed(0)).to(DEV)
    p_shuf = p_real[perm]
    p_flat = p_real.mean(dim=1, keepdim=True).expand_as(p_real)

    preds = {}
    with torch.no_grad():
        for name, p in (("real", p_real), ("shuffled", p_shuf), ("flat", p_flat)):
            z = model(x, phys=p).squeeze(-1).cpu().numpy()
            pred = z * ws + wm
            preds[name] = pred
            n = min(len(truth), len(pred))
            mae = float(np.mean(np.abs(pred[:n] - truth[:n])))
            r2 = float(1 - np.sum((truth[:n] - pred[:n]) ** 2)
                       / np.sum((truth[:n] - truth[:n].mean()) ** 2))
            print(f"{name:9s} MAE {mae:.5f}  R2 {r2:.4f}")
    tstd = float(np.std(truth))
    for name in ("shuffled", "flat"):
        d = np.abs(preds[name] - preds["real"])
        print(f"{name:9s} vs real: mean|dpred| {d.mean():.6f} "
              f"max {d.max():.6f}  ({100*d.mean()/tstd:.2f}% of truth std)")


if __name__ == "__main__":
    main()