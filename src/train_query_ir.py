"""Does coupling IR into the stage-query help, at equal information and protocol?

Arm A is the main model as reported: multi-scale branches, stage-query exchange,
capacity-only input, per-window z-score target, free readout.

Arm B is the same model with one addition: the query that drives the exchange
becomes  q = W_q vec(S_c) + W_ir * IR_last,  so a measured resistance biases
which scale the coarse state asks the finer branches for.

Everything else is held fixed -- same target space, same readout, same optimizer
budget, same seeds, same evaluation -- so the contrast is the coupling alone.
This is the comparison Section 3.4 could not previously make, because the rate
head changed the target space as well as the mechanism.

Writes src/results/query_ir.json.

Usage: python src/train_query_ir.py [--seeds 10]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                    # noqa: E402
from eval_multiseed import true_rul                      # noqa: E402
from train_per_sp import window_std                      # noqa: E402
from test_physics_ir_seeds import load_data, EPS, DEV, IR_IDX   # noqa: E402

EPOCHS, BATCH, LR = 100, 64, 1e-3


def windows(caps, feats, cells, lo_c, hi_c, lo_i, hi_i, W, max_cycle=None,
            life_frac=1.0):
    """Capacity windows, their absolute targets, and the aligned IR channel.

    life_frac < 1 truncates every cell at that fraction of its life, which is
    how the extrapolation protocol hides the tail from training."""
    X, Y, P = [], [], []
    for c in cells:
        seq = (caps[c] - lo_c) / (hi_c - lo_c + EPS)
        ir = (feats[c][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
        end = len(seq) if max_cycle is None else min(len(seq), max_cycle)
        end = min(end, int(len(seq) * life_frac))
        for i in range(W, end):
            X.append(seq[i - W:i, None])
            Y.append(seq[i])
            P.append(ir[i - W:i, None])
    return (np.stack(X).astype(np.float32), np.array(Y, dtype=np.float32),
            np.stack(P).astype(np.float32))


def ztarget(y, x):
    wmean = x[:, :, 0].mean(dim=1)
    wstd = x[:, :, 0].std(dim=1, unbiased=True) + EPS
    return (y - wmean) / wstd, wmean, wstd


def train(seed, X, Y, P, with_ir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                        window_size=X.shape[1], output_len=1, readout="last",
                        query_ir=with_ir).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    Xt, Yt, Pt = (torch.tensor(a).to(DEV) for a in (X, Y, P))
    n = len(Xt)
    for _ in range(EPOCHS):
        m.train()
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            x, y, p = Xt[idx], Yt[idx], Pt[idx]
            tgt, _, _ = ztarget(y, x)
            pred = m(x, phys=p) if with_ir else m(x)
            loss = (pred.squeeze(-1) - tgt).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def evaluate(m, caps, feats, test_cell, sp, W, lo_c, hi_c, lo_i, hi_i, with_ir):
    m.eval()
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    X, P, wmean, wstd = [], [], [], []
    for i in range(sp, len(seq)):
        win = seq[i - W:i]
        X.append(win[:, None])
        P.append(ir[i - W:i, None])
        wmean.append(float(win.mean()))
        wstd.append(window_std(win) + EPS)
    x = torch.tensor(np.stack(X).astype(np.float32)).to(DEV)
    p = torch.tensor(np.stack(P).astype(np.float32)).to(DEV)
    z = (m(x, phys=p) if with_ir else m(x)).squeeze(-1).cpu().numpy()
    pred = z * np.array(wstd) + np.array(wmean)
    truth = seq[sp:]
    n = min(len(truth), len(pred))
    truth, pred = truth[:n], pred[:n]
    mae = float(np.mean(np.abs(pred - truth)))
    r2 = float(1 - np.sum((truth - pred) ** 2) / np.sum((truth - truth.mean()) ** 2))
    th = None
    return mae, r2, pred, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()

    caps, feats, train_cells, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))
    th = (eol_ah - lo_c) / (hi_c - lo_c + EPS)
    print(f"CALCE  test cell {test_cell}  W={W}  SP={sp}  seeds 1..{a.seeds}")

    Xtr, Ytr, Ptr = windows(caps, feats, train_cells, lo_c, hi_c, lo_i, hi_i, W)
    Xsp, Ysp, Psp = windows(caps, feats, [test_cell], lo_c, hi_c, lo_i, hi_i, W,
                            max_cycle=sp)
    X = np.vstack([Xtr, Xsp]); Y = np.concatenate([Ytr, Ysp]); P = np.vstack([Ptr, Psp])
    print(f"train windows {len(X)}  ({len(Xtr)} from train cells, {len(Xsp)} before SP)")

    out = {}
    for arm, with_ir in (("A_main", False), ("B_query_ir", True)):
        maes, r2s, aes = [], [], []
        for seed in range(1, a.seeds + 1):
            m = train(seed, X, Y, P, with_ir)
            mae, r2, pred, truth = evaluate(m, caps, feats, test_cell, sp, W,
                                            lo_c, hi_c, lo_i, hi_i, with_ir)
            maes.append(mae); r2s.append(r2)
            aes.append(abs(true_rul(truth, th) - true_rul(pred, th)))
            print(f"  {arm:12s} seed {seed:2d}  MAE {mae:.4f}  R2 {r2:.4f}  AE {aes[-1]:.0f}",
                  flush=True)
        out[arm] = {"mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes, ddof=1)),
                    "r2_mean": float(np.mean(r2s)), "ae_mean": float(np.mean(aes))}
        print(f"  {arm}: MAE {out[arm]['mae_mean']:.4f} +- {out[arm]['mae_std']:.4f}  "
              f"R2 {out[arm]['r2_mean']:.4f}  AE {out[arm]['ae_mean']:.1f}\n", flush=True)

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "query_ir.json"), "w") as f:
        json.dump({"sp": sp, "seeds": a.seeds, "arms": out}, f, indent=1)
    print("wrote src/results/query_ir.json")


if __name__ == "__main__":
    main()
