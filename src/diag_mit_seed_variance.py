"""Where does the MIT seed-to-seed variance come from?

Loads the saved seed-2/3 checkpoints, rebuilds their tail predictions, and
splits the error by cycle region, by concentration, and against the truth's
own movement, so a large MAE can be attributed to a specific part of the tail
rather than to "seed noise".
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                     # noqa: E402
from mit_ir import load_data, DEV                         # noqa: E402
from train_query_ir_3arm import EPS, evaluate             # noqa: E402
from train_per_sp import window_std                       # noqa: E402

CKPTS = {
    "query": ["B2_query_scaled_seed2.pt", "B2_query_scaled_seed3.pt"],
    "gate": ["E_gate_seed2.pt", "E_gate_seed3.pt"],
}


def main() -> None:
    caps, feats, train_cells, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))
    life = len(caps[test_cell])
    eval_start = int(life * 0.9)
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    truth = seq[eval_start:]
    wstd = np.array([window_std(seq[i - W:i]) + EPS
                     for i in range(eval_start, life)])
    print(f"test cell {test_cell}  life {life}  SP {sp}  W {W}  "
          f"tail {len(truth)} cycles  ({eval_start}..{life - 1})")
    print(f"normalization: lo_c {lo_c:.4f} Ah  hi_c {hi_c:.4f} Ah")
    print(f"tail capacity: {caps[test_cell][eval_start]:.4f} -> "
          f"{caps[test_cell][-1]:.4f} Ah  "
          f"(train min {lo_c:.4f})")
    print(f"truth tail: start {truth[0]:.4f}  end {truth[-1]:.4f}  "
          f"min {truth.min():.4f}  max {truth.max():.4f}  "
          f"std {truth.std():.5f}")
    print(f"window std in tail: median {np.median(wstd):.5f}  "
          f"min {wstd.min():.5f}  max {wstd.max():.5f}\n")

    out = {}
    preds = {}
    for arm, files in CKPTS.items():
        for fn in files:
            path = os.path.join("checkpoints", "mit_extrap", fn)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            m = build_gdn_model(multiscale=True, stage_query=True,
                                input_dim=ck["input_dim"], window_size=W,
                                output_len=1, readout="last",
                                query_ir=ck["query_ir"],
                                gate_ir=ck["gate_ir"],
                                use_physics=False).to(DEV)
            m.load_state_dict(ck["state_dict"])
            mae, r2, pred, tru = evaluate(
                m, caps, feats, test_cell, sp, W, lo_c, hi_c, lo_i, hi_i,
                ck["input_dim"], ck["query_ir"], ck["gate_ir"],
                start=eval_start)
            err = pred - tru
            n = len(err)
            half = n // 2
            absn = np.abs(err)
            order = np.argsort(absn)[::-1]
            top5 = int(max(1, 0.05 * n))
            frac_top5 = absn[order[:top5]].sum() / absn.sum()
            # error level relative to how far the truth moves in this window
            move = np.abs(np.diff(tru)).mean()
            print(f"{arm} {fn}")
            print(f"  MAE {mae:.4f}  R2 {r2:.4f}  max|err| {absn.max():.4f}")
            print(f"  first half MAE {absn[:half].mean():.4f}  "
                  f"second half MAE {absn[half:].mean():.4f}")
            print(f"  MAE before last 10 cycles {absn[:-10].mean():.4f}  "
                  f"last 10 cycles {absn[-10:].mean():.4f}")
            print(f"  top 5% cycles carry {frac_top5 * 100:.0f}% of error")
            print(f"  mean |truth step| {move:.5f}   "
                  f"last truth {tru[-1]:.4f}  last pred {pred[-1]:.4f}")
            print(f"  last 8 truth {np.round(tru[-8:], 4)}")
            print(f"  last 8 pred  {np.round(pred[-8:], 4)}")
            zeros = np.where(absn > 2 * absn.mean())[0]
            if len(zeros):
                print(f"  cycles above 2x mean error: {zeros.min()}.."
                      f"{zeros.max()}  (of 0..{n - 1})")
            out[fn] = {"mae": mae, "r2": r2,
                       "first_half_mae": float(absn[:half].mean()),
                       "second_half_mae": float(absn[half:].mean()),
                       "mae_before_last10": float(absn[:-10].mean()),
                       "mae_last10": float(absn[-10:].mean()),
                       "top5_share": float(frac_top5),
                       "last_truth": float(tru[-1]),
                       "last_pred": float(pred[-1])}
            preds[fn] = pred
            print()

    # One row per checkpoint, columns are tail-relative cycles: the shape of
    # the divergence, not just its size.
    cols = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 50]
    print("error (pred - truth) at tail-relative cycle")
    print(f"{'':34s}" + "".join(f"{c:>8d}" for c in cols))
    print(f"{'truth':34s}" + "".join(f"{truth[c]:>8.3f}" for c in cols))
    for fn, pred in preds.items():
        err = pred - truth[:len(pred)]
        print(f"{fn:34s}" + "".join(f"{err[c]:>8.3f}" for c in cols))

    with open(os.path.join("src", "results",
                           "mit_seed_variance_diag.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez(os.path.join("src", "results", "mit_seed_variance_pred.npz"),
             truth=truth, **preds)


if __name__ == "__main__":
    main()