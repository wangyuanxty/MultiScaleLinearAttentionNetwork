"""Capacity-channel outage: does the IR channel keep tracking the truth?

The z-score decode uses the window's own mean and standard deviation, so an
extended capacity outage collapses the decoding statistics for every arm,
whether or not IR is present.  This test therefore runs in ABSOLUTE space,
where the prediction does not consume the window statistics.

Corruption: the test trajectory is cut into blocks of `block` cycles; only the
first `coverage` fraction of each block is observed, and the rest is held at
the last observed value (what a BMS does when the capacity estimate stalls).
coverage = 1.0 is the clean series; coverage = 0.0 leaves only the first
sample, so neither arm sees any degradation signal in the capacity channel.

Truth is always the clean trajectory.

Usage:
  python src/eval_capacity_outage.py --ckpt-dir checkpoints/query_ir_abs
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

COVERAGES = (1.0, 0.5, 0.25, 0.1, 0.0)
# checkpoint file -> label used in the output
ARMS = {
    "A_main.pt": "main (capacity only)",
    "C_concat_ir.pt": "concat (+IR)",
}


def outage_fn(coverage: float, block: int = 32):
    def f(seq):
        out = seq.copy()
        n = len(out)
        keep = int(round(block * coverage))
        for st in range(0, n, block):
            blk = min(block, n - st)
            k = min(keep, blk)
            if k <= 0:
                held = out[st - 1] if st > 0 else out[0]
                out[st:st + blk] = held
            else:
                held = out[st + k - 1]
                if k < blk:
                    out[st + k:st + blk] = held
        return out
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/query_ir_abs")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="src/results/capacity_outage.json")
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))

    out = {"seed": a.seed, "test_cell": test_cell, "sp": sp, "arms": {}}
    for fname, label in ARMS.items():
        path = os.path.join(a.ckpt_dir, fname.replace(".pt", f"_seed{a.seed}.pt"))
        if not os.path.exists(path):
            print(f"missing {path}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = build_gdn_model(multiscale=True, stage_query=True,
                                input_dim=ck["input_dim"], window_size=W,
                                output_len=1, readout="last",
                                query_ir=ck.get("query_ir", False),
                                gate_ir=ck.get("gate_ir", False))
        model.load_state_dict(ck["state_dict"])
        model.to(DEV)
        model.eval()

        res = {}
        for cov in COVERAGES:
            mae, r2, ae = run(model, ck, caps, feats, test_cell, sp, W,
                              lo_c, hi_c, lo_i, hi_i, eol_ah, "clean", a.seed,
                              abs_target=True, cap_fn=outage_fn(cov))
            res[f"{cov:g}"] = {"mae": mae, "r2": r2, "ae": float(ae)}
            print(f"  {label:18s} coverage {cov:4.2f}  MAE {mae:.5f}  "
                  f"R2 {r2:.4f}  AE {ae:.0f}", flush=True)
        out["arms"][label] = res

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
