"""Sparse-IR comparison: concatenated input vs gated exchange.

Impedance is a slow measurement: a BMS records capacity every cycle and EIS or
pulse resistance every few tens of cycles.  A per-token input therefore needs
hold-last filling, which introduces plateaus; a gate that aggregates the
window only needs the observed samples.  This script measures both arms under
the SAME hold-last filling, so any difference is architectural rather than a
difference in imputation.

k = 1 is the dense reference; k = 5/10/20/50 is one impedance measurement every
k cycles.

Usage:
  python src/eval_ir_sparse.py --ckpt-dir checkpoints/query_ir --seed 1 \
      --arms C_concat_ir,E_gate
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
from eval_query_ir_robust import run                         # noqa: E402
from test_physics_ir_seeds import load_data, DEV              # noqa: E402

SPARSITIES = (1, 5, 10, 20, 50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/query_ir")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arms", default="C_concat_ir,E_gate")
    ap.add_argument("--out", default="src/results/ir_sparse.json")
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))

    out = {"seed": a.seed, "test_cell": test_cell, "sp": sp, "arms": {}}
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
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
        for k in SPARSITIES:
            mae, r2, ae = run(model, ck, caps, feats, test_cell, sp, W,
                              lo_c, hi_c, lo_i, hi_i, eol_ah, "clean", a.seed,
                              False, False, 0.0, None, k)
            res[str(k)] = {"mae": mae, "r2": r2, "ae": float(ae)}
            print(f"  {arm:12s} k={k:2d}  MAE {mae:.5f}  R2 {r2:.4f}  "
                  f"AE {ae:.0f}", flush=True)
        out["arms"][arm] = res

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
