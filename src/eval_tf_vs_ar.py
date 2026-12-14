"""Teacher-forced vs autoregressive metrics on the same region/horizons.

Loads a saved checkpoint, replays the same SP->SP+k region twice:
  TF  : the capacity window is always the true one (standard one-step eval)
  AR  : the capacity window is self-fed from the start
and reports MAE/R2 at k = 10/20/50/100 for both.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                          # noqa: E402
from train_per_sp import window_std                            # noqa: E402
from test_physics_ir_seeds import load_data, EPS, DEV, IR_IDX  # noqa: E402

HORIZONS = (10, 20, 50, 100)


def build(ck, W):
    m = build_gdn_model(multiscale=True, stage_query=True,
                        input_dim=ck.get("input_dim", 1), window_size=W,
                        output_len=1, readout="last",
                        phys_prior=ck.get("phys_prior", False),
                        phys_eol=ck.get("phys_eol", True),
                        phys_attn=ck.get("phys_attn", True)).to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def metrics(pred, truth):
    out = {}
    ks = [k for k in HORIZONS if k <= len(pred)]
    if len(pred) not in ks:
        ks.append(len(pred))
    for k in ks:
        p, t = pred[:k], truth[:k]
        den = np.sum((t - t.mean()) ** 2)
        out[k] = (float(np.mean(np.abs(p - t))),
                  float(1 - np.sum((t - p) ** 2) / den) if den > 1e-12 else float("nan"))
    return out


def run(m, x_series, W, first, last, ctx, phys_prior, mode):
    hist = [float(v) for v in x_series[first - W:first]]
    preds, truths = [], []
    c = torch.tensor(ctx[None, :]).to(DEV)
    with torch.no_grad():
        for i in range(first, last):
            win = (x_series[i - W:i] if mode == "tf"
                   else np.asarray(hist[-W:], dtype=np.float32))
            x = torch.tensor(win[None, :, None].astype(np.float32)).to(DEV)
            wmean = float(win.mean())
            wstd = float(window_std(win)) + EPS
            z = (float(m(x, ctx=c).squeeze()) if phys_prior
                 else float(m(x).squeeze()))
            y = z * wstd + wmean
            preds.append(y)
            truths.append(float(x_series[i]))
            hist.append(y)
    return np.asarray(preds), np.asarray(truths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="calce", choices=("calce", "nasa"))
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--start", type=int, default=None,
                    help="start point; defaults to the smallest SP")
    ap.add_argument("--roll-steps", type=int, default=100)
    a = ap.parse_args()
    caps, feats, tr, te, W, sps, eol, lo_c, hi_c, lo_i, hi_i = load_data()
    seq = (caps[te] - lo_c) / (hi_c - lo_c + EPS)
    sp = int(min(sps))
    first = int(a.start) if a.start is not None else sp
    last = min(len(seq), first + a.roll_steps)
    eol_norm = (eol - lo_c) / (hi_c - lo_c + EPS)
    x0 = (caps[te][0] - lo_c) / (hi_c - lo_c + EPS)
    ctx = np.array([x0, eol_norm], dtype=np.float32)
    print(f"{a.dataset} {te}  first {first}  last {last}  ctx {ctx}")
    for seed in [int(s) for s in a.seeds.split(",")]:
        path = os.path.join(a.ckpt_dir, f"{a.arm}_seed{seed}.pt")
        if not os.path.exists(path):
            print(f"  seed {seed}: missing {path}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = build(ck, W)
        tf_p, tf_t = run(m, seq, W, first, last, ctx, ck.get("phys_prior", False), "tf")
        ar_p, ar_t = run(m, seq, W, first, last, ctx, ck.get("phys_prior", False), "ar")
        mtf, mar = metrics(tf_p, tf_t), metrics(ar_p, ar_t)
        print(f"  seed {seed}")
        print("    k     TF MAE / R2          AR MAE / R2")
        for k in mtf:
            print(f"    {k:3d}   {mtf[k][0]:.4f} / {mtf[k][1]:+.4f}    "
                  f"{mar[k][0]:.4f} / {mar[k][1]:+.4f}")


if __name__ == "__main__":
    main()