"""Both channels corrupted at the same gaussian level.

The robustness table fixes the gaussian level at +-0.01 on both channels, which
is 0.05 sigma of the capacity signal and 0.11 sigma of the IR signal.  This
script raises that level, still within a range a drifting sensor could explain,
and reports each arm's amplification (corrupted MAE / clean MAE) per seed.

Capacity and IR get independent draws at the same sigma, and the truth is
always the clean trajectory.

Usage:
  python src/eval_both_noise.py --ckpt-dir checkpoints/query_ir --out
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

SIGMAS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.06)
ARMS = ("C_concat_ir", "E_gate")
SEEDS = (1, 2, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/query_ir")
    ap.add_argument("--out", default="src/results/both_noise.json")
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))

    out = {"test_cell": test_cell, "sp": sp, "sigmas": list(SIGMAS),
           "per_seed": {}}
    for seed in SEEDS:
        rec = {}
        for arm in ARMS:
            path = os.path.join(a.ckpt_dir, f"{arm}_seed{seed}.pt")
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
            rec[arm] = {}
            for s in SIGMAS:
                mae, r2, ae = run(model, ck, caps, feats, test_cell, sp, W,
                                  lo_c, hi_c, lo_i, hi_i, eol_ah, "clean",
                                  seed, ir_sigma=s if s > 0 else 0.0,
                                  cap_sigma=s if s > 0 else 0.0)
                rec[arm][f"{s:g}"] = {"mae": mae, "r2": r2, "ae": float(ae)}
                print(f"  seed {seed} {arm:12s} sigma {s:4.2f}  "
                      f"MAE {mae:.5f}  R2 {r2:.4f}", flush=True)
        out["per_seed"][str(seed)] = rec

    summary = {}
    for arm in ARMS:
        rows = [out["per_seed"][k][arm] for k in out["per_seed"]
                if arm in out["per_seed"][k]]
        if not rows:
            continue
        summary[arm] = {}
        for s in SIGMAS:
            key = f"{s:g}"
            maes = np.array([r[key]["mae"] for r in rows])
            aes = np.array([r[key]["ae"] for r in rows])
            clean = np.array([r["0"]["mae"] for r in rows])
            summary[arm][key] = {
                "mae_mean": float(maes.mean()),
                "mae_std": float(maes.std(ddof=1)) if len(maes) > 1 else None,
                "ae_mean": float(aes.mean()),
                "ae_std": float(aes.std(ddof=1)) if len(aes) > 1 else None,
                "amplification_mean": float((maes / clean).mean()),
                "amplification_std": float((maes / clean).std(ddof=1))
                if len(maes) > 1 else None,
            }
    out["summary"] = summary

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
