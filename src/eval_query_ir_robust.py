"""Robustness of the two physics placements under capacity corruption.

Arm B routes the measured resistance into the cross-scale query
(q = W_q vec(S_c) + W_ir IR_last); arm C feeds the same channel as an input.
Both therefore see identical information, so any difference in how they
degrade is attributable to the placement rather than to the extra channel.

The capacity channel of the test trajectory is corrupted (drop30 / gauss /
impulse) while the IR channel stays clean, which is the deployment case:
coulomb-counted capacity is the noisy estimate, resistance is measured
directly.  Truth is always the uncorrupted trajectory, and the window
statistics used to decode the z-score are recomputed from the corrupted
window, exactly as a deployment would.

Checkpoints come from train_query_ir_3arm.py --save-ckpt.

Usage:
  python src/eval_query_ir_robust.py --ckpt-dir checkpoints/query_ir --seed 1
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

from gdn_model import build_gdn_model                        # noqa: E402
from eval_multiseed import true_rul                          # noqa: E402
from train_per_sp import window_std                          # noqa: E402
from test_physics_ir_seeds import (                          # noqa: E402
    load_data, corrupt_capacity, EPS, DEV, IR_IDX,
)

MODES = ("clean", "drop30", "gauss", "impulse")
ARMS = ("C_concat_ir", "B_query_ir", "D_both", "E_gate")


def run(model, meta, caps, feats, test_cell, sp, W,
        lo_c, hi_c, lo_i, hi_i, eol_ah, mode, cseed, ir_corrupt=False,
        ir_zero=False, ir_sigma=0.0, ir_fn=None, ir_sparse=0,
        abs_target=False, cap_fn=None, cap_sigma=0.0):
    seq_clean = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    # cap_fn corrupts what the model SEES; the truth stays the clean series.
    seq = cap_fn(seq_clean) if cap_fn is not None else seq_clean
    if cap_sigma > 0.0:
        seq = seq + np.random.RandomState(cseed + 11).normal(0, cap_sigma, len(seq))
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    if ir_sparse > 1:
        # Impedance is measured every ir_sparse cycles; the gaps are filled
        # hold-last for BOTH arms, so the comparison stays architectural.
        n = len(ir)
        keep = np.zeros(n, dtype=bool)
        keep[::ir_sparse] = True
        idx = np.where(keep, np.arange(n), 0)
        np.maximum.accumulate(idx, out=idx)
        ir = ir[idx]
    if ir_fn is not None:
        ir = ir_fn(ir)
    if ir_sigma > 0.0:
        ir = ir + np.random.RandomState(cseed + 7).normal(0, ir_sigma, len(ir))
    if ir_zero:
        ir = np.zeros_like(ir)
    tc = corrupt_capacity(seq, mode, cseed) if mode != "clean" else seq
    if ir_corrupt and mode != "clean":
        # Same corruption, different draw: the physics channel is now as
        # unreliable as the capacity channel, so placement is tested under a
        # noisy feature rather than only under a noisy target.
        ir = corrupt_capacity(ir, mode, cseed + 1000)

    X, P, wmean, wstd = [], [], [], []
    for i in range(sp, len(tc)):
        win = tc[i - W:i]
        X.append(win[:, None])
        P.append(ir[i - W:i, None])
        wmean.append(float(win.mean()))
        wstd.append(float(window_std(win) + EPS))
    x = torch.tensor(np.stack(X).astype(np.float32)).to(DEV)
    p = torch.tensor(np.stack(P).astype(np.float32)).to(DEV)

    zin = torch.cat([x, p], dim=-1) if meta["input_dim"] == 2 else x
    uses_ir = meta["query_ir"] or meta.get("gate_ir", False)
    with torch.no_grad():
        z = (model(zin, phys=p) if uses_ir else model(zin))
        z = z.squeeze(-1).cpu().numpy()

    pred = z if abs_target else z * np.array(wstd) + np.array(wmean)
    truth = seq_clean[sp:]
    n = min(len(truth), len(pred))
    truth, pred = truth[:n], pred[:n]
    mae = float(np.mean(np.abs(pred - truth)))
    r2 = float(1 - np.sum((truth - pred) ** 2)
               / np.sum((truth - truth.mean()) ** 2))
    th = (eol_ah - lo_c) / (hi_c - lo_c + EPS)
    ae = abs(true_rul(truth, th) - true_rul(pred, th))
    return mae, r2, ae


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/query_ir")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="src/results/query_ir_robust.json")
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))

    out = {"seed": a.seed, "test_cell": test_cell, "sp": sp, "arms": {}}
    for arm in ARMS:
        path = os.path.join(a.ckpt_dir, f"{arm}_seed{a.seed}.pt")
        if not os.path.exists(path):
            print(f"missing {path}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = build_gdn_model(multiscale=True, stage_query=True,
                                input_dim=ck["input_dim"], window_size=W,
                                output_len=1, readout="last",
                                query_ir=ck["query_ir"],
                                gate_ir=ck.get("gate_ir", False))
        model.load_state_dict(ck["state_dict"])
        model.to(DEV)
        model.eval()

        res = {}
        for ir_corrupt in (False, True):
            chan = "ir_noisy" if ir_corrupt else "ir_clean"
            for mode in MODES:
                mae, r2, ae = run(model, ck, caps, feats, test_cell, sp, W,
                                  lo_c, hi_c, lo_i, hi_i, eol_ah, mode,
                                  a.seed, ir_corrupt)
                key = f"{mode}|{chan}"
                res[key] = {"mae": mae, "r2": r2, "ae": float(ae)}
                print(f"  {arm:12s} {mode:8s} {chan} MAE {mae:.5f}  "
                      f"R2 {r2:.4f}  AE {ae:.0f}", flush=True)
        out["arms"][arm] = res

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
