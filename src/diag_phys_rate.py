"""What the independent physics path does at the NASA tail.

Loads each saved checkpoint, replays the extrapolation windows, and reports
the four physical terms, the correction in capacity units, and what happens
if the correction is switched off at inference.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model          # noqa: E402
from nasa_ir import load_data, DEV             # noqa: E402
from train_query_ir import windows             # noqa: E402
from train_query_ir_3arm import EPS            # noqa: E402

CKPT_DIR = os.path.join("checkpoints", "phys_rate", "nasa")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=CKPT_DIR)
    a = ap.parse_args()
    caps, feats, train_cells, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))
    life = len(caps[test_cell])
    eval_start = int(life * 0.9)
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    X, P = [], []
    for i in range(eval_start, life):
        X.append(seq[i - W:i, None])
        P.append(((feats[test_cell][i - W:i, 3] - lo_i) / (hi_i - lo_i + EPS))[:, None])
    x = torch.tensor(np.stack(X).astype(np.float32)).to(DEV)
    p = torch.tensor(np.stack(P).astype(np.float32)).to(DEV)
    y = torch.tensor(seq[eval_start:].astype(np.float32)).to(DEV)
    wstd = x[:, :, 0].std(dim=1, unbiased=True) + EPS
    wmean = x[:, :, 0].mean(dim=1)
    dq = (y - x[:, -1, 0]).cpu().numpy()
    print(f"test {test_cell}  tail {len(y)} cycles  "
          f"truth {y[0]:.4f} -> {y[-1]:.4f}  "
          f"recovery cycles {int((dq < 0).sum())}")

    for seed in (1, 2, 3):
        ck = torch.load(os.path.join(a.ckpt_dir, f"P_phys_ir_seed{seed}.pt"),
                        map_location="cpu", weights_only=False)
        m = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=W, output_len=1, readout="last",
                            phys_rate="ir").to(DEV)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        with torch.no_grad():
            z1 = m(x, phys=p).squeeze(-1)
            r, rho = m.last_rate.squeeze(-1), m.last_recov.squeeze(-1)
            r_sei, r_lvl, r_net, _ = m.phys_path.terms(p)
            path = m.phys_path
            m.phys_path = None
            z0 = m(x, phys=p).squeeze(-1)
            m.phys_path = path
        pred1 = (z1 * wstd + wmean).cpu().numpy()
        pred0 = (z0 * wstd + wmean).cpu().numpy()
        truth = y.cpu().numpy()
        corr = (rho - r).squeeze(-1).cpu().numpy()
        mae1 = float(np.mean(np.abs(pred1 - truth)))
        mae0 = float(np.mean(np.abs(pred0 - truth)))
        coef = [float(torch.nn.functional.softplus(
                    getattr(m.phys_path, n).detach()))
                for n in ("gamma_log", "lam_log", "eta_log")]
        print(f"\nseed {seed}: MAE {mae1:.4f}   without correction {mae0:.4f}")
        print(f"  softplus(gamma,lam,eta) = {coef[0]:.4f}, {coef[1]:.4f}, {coef[2]:.4f}")
        print(f"  mean r_sei {float(r_sei.mean()):.5f}  r_lvl {float(r_lvl.mean()):.5f}"
              f"  r_net {float(r_net.mean()):.5f}  rho {float(rho.mean()):.5f}")
        print(f"  mean correction {corr.mean():+.5f}   "
              f"corr(correction, dQ) {np.corrcoef(corr, dq)[0, 1]:+.3f}")
        rec = dq < 0
        if rec.any():
            print(f"  recovery cycles: correction {corr[rec].mean():+.5f}  "
                  f"rho {float(rho[rec].mean()):.5f}  "
                  f"truth dQ {dq[rec].mean():+.5f}")
        drop = dq > 0
        print(f"  fade cycles:     correction {corr[drop].mean():+.5f}  "
              f"truth dQ {dq[drop].mean():+.5f}")
        print(f"  last 6 truth {np.round(truth[-6:], 4)}")
        print(f"  last 6 pred1 {np.round(pred1[-6:], 4)}")
        print(f"  last 6 pred0 {np.round(pred0[-6:], 4)}")
        print(f"  last 6 corr  {np.round(corr[-6:], 4)}")


if __name__ == "__main__":
    main()