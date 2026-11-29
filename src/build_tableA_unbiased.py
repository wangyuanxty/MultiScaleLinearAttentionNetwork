"""Rebuild Table 2 under the torch-unbiased window std.

Reads the full two-convention matrix, collapses each seed over its test
cells (matching eval_sp), then reports mean +/- std over seeds in Ah next to
the value the paper currently prints, so every changed cell is visible
before the manuscript is touched.

Writes results/tableA_unbiased_rows.json; prints a comparison table.

Usage: cd src && python build_tableA_unbiased.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "results", "tableA_two_conventions_v2.json")
OUT = os.path.join(HERE, "results", "tableA_unbiased_rows.json")

RANGE = {"calce": 0.992287, "nasa": 0.881519, "mit": 0.260980,
         "panasonic": 1.019355, "tju": 0.767295, "gotion": 6.390360}
CURRENT = {
    "calce": {300: (0.0065, 0.0007), 400: (0.0077, 0.0010), 500: (0.0091, 0.0016)},
    "nasa": {50: (0.0086, 0.0016), 70: (0.0078, 0.0008), 90: (0.0071, 0.0008)},
    "panasonic": {300: (0.0038, 0.0003), 400: (0.0037, 0.0002), 500: (0.0041, 0.0003)},
    "tju": {200: (0.0010, 0.0002), 300: (0.0011, 0.0002), 400: (0.0014, 0.0003)},
    "mit": {200: (0.0005, 0.0002), 300: (0.0007, 0.0002), 400: (0.0008, 0.0004)},
    "gotion": {450: (0.0473, 0.0006), 600: (0.0518, 0.0019), 750: (0.0550, 0.0006)},
}
ORDER = ("calce", "nasa", "panasonic", "tju", "mit", "gotion")


def per_seed(rows, conv):
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], []).append(r[conv])
    seeds = sorted(by_seed)
    return {k: np.array([np.mean([x[k] for x in by_seed[s]]) for s in seeds])
            for k in ("MAE", "RMSE", "R2", "AE")}


def main() -> None:
    d = json.load(open(SRC, encoding="utf-8"))
    out, mae_ae, r2_all = {}, [], []
    print(f"{'dataset':10s} {'SP':>4s}  {'old MaE':>7s}  {'new MAE':>15s}  "
          f"delta   {'R2 new':>15s}  {'AE new':>6s}  {'AE old':>6s}")
    for ds in ORDER:
        out[ds] = {}
        for sp in sorted(d[ds], key=int):
            rows = d[ds][sp]
            sc = RANGE[ds]
            new = per_seed(rows, "torch")
            old = per_seed(rows, "numpy_biased")
            mae, mae_sd = new["MAE"].mean() * sc, new["MAE"].std(ddof=1) * sc
            rmse, rmse_sd = new["RMSE"].mean() * sc, new["RMSE"].std(ddof=1) * sc
            r2, r2_sd = new["R2"].mean(), new["R2"].std(ddof=1)
            ae = new["AE"].mean()
            old_mae, old_sd = CURRENT[ds][int(sp)]
            mae_ae.append(ae)
            r2_all.append(r2)
            out[ds][str(sp)] = {"MAE": mae, "MAE_sd": mae_sd,
                                "RMSE": rmse, "RMSE_sd": rmse_sd,
                                "R2": r2, "R2_sd": r2_sd, "AE": ae,
                                "MAE_old_conv": old["MAE"].mean() * sc}
            print(f"{ds:10s} {sp:>4}  {old_mae:7.4f}  "
                  f"{mae:8.4f}+-{mae_sd:.4f}  {100 * (mae - old_mae) / old_mae:+6.1f}%  "
                  f"{r2:8.4f}+-{r2_sd:.4f}  {ae:6.2f}  {old['AE'].mean():6.2f}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\naverage AE {np.mean(mae_ae):.1f}, average R2 {np.mean(r2_all):.4f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()