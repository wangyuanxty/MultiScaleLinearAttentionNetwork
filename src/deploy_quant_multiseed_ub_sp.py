"""Quantization metrics on the per-SP protocol, matching Table 2.

The existing deployment evaluator scans the test cell from the first
window, so its state is warmed up by the time it reaches SP and its MAE
cannot be compared with Table 2's cold-start per-SP numbers.  This script
uses the same windows and the same AE convention as train_per_sp.eval_sp:
windows end at cycles SP..len-1, decode with the unbiased window std, and
AE is the integer first-crossing difference.

Fp32, INT8 and INT4 are evaluated for ten seeds and reported as means.

Writes src/results/deploy_quant_10seed_sp.json.

Usage: cd src && python deploy_quant_multiseed_ub_sp.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from eval_multiseed import true_rul                    # noqa: E402
from make_figures import load_series                   # noqa: E402
from train_per_sp import EPS                           # noqa: E402
from verify_q8_trajectory import (build_and_load,      # noqa: E402
                                  quantize_like_export)

DS, SP = "calce", 300
SEEDS = range(1, 11)
OUT = os.path.join(HERE, "results", "deploy_quant_10seed_sp.json")


def main() -> None:
    caps, _cells, test_cell, _W, _sps, eol_ah = load_series(DS)
    rows = {}
    for seed in SEEDS:
        ck = os.path.join(ROOT, "checkpoints", "per_sp", DS,
                          f"SP{SP}_seed{seed}.pt")
        obj = torch.load(ck, map_location="cpu", weights_only=False)
        state = obj["state_dict"]
        W, lo, hi = int(obj["W"]), float(obj["lo"]), float(obj["hi"])
        span = hi - lo + EPS
        tc = (np.asarray(caps[test_cell], dtype=np.float64) - lo) / span
        th = (eol_ah - lo) / span
        wins = np.stack([tc[i - W:i] for i in range(SP, len(tc))]).astype(np.float32)
        cin = torch.tensor(wins).unsqueeze(-1)
        tv = tc[SP:]
        for label, st in (("fp32", state),
                          ("int8", quantize_like_export(state, 8)),
                          ("int4", quantize_like_export(state, 4))):
            model = build_and_load(st, "ms", W)
            with torch.no_grad():
                pn = np.asarray(model(cin).cpu()).reshape(-1)
            pred = pn * torch.tensor(wins).std(dim=1).numpy() + wins.mean(axis=1)
            n = min(len(pred), len(tv))
            p, t = pred[:n], tv[:n]
            mae = float(np.abs(p - t).mean()) * span
            rmse = float(np.sqrt(((p - t) ** 2).mean())) * span
            r2 = float(1 - np.sum((t - p) ** 2) / (np.sum((t - t.mean()) ** 2) + EPS))
            ae = abs(true_rul(t, th) - true_rul(p, th))
            rows.setdefault(label, []).append(
                {"seed": seed, "MAE": mae, "RMSE": rmse, "R2": r2, "AE": ae})
            del model
    summary = {}
    for label, rs in rows.items():
        summary[label] = {k: float(np.mean([r[k] for r in rs]))
                          for k in ("MAE", "RMSE", "R2", "AE")}
        sd = {k: float(np.std([r[k] for r in rs], ddof=1))
              for k in ("MAE", "RMSE", "R2", "AE")}
        print(f"{label}: MAE {summary[label]['MAE']:.5f}+/-{sd['MAE']:.5f}  "
              f"R2 {summary[label]['R2']:.4f}+/-{sd['R2']:.4f}  "
              f"AE {summary[label]['AE']:.2f}+/-{sd['AE']:.2f}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "summary": summary}, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()