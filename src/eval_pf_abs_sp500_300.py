"""PatchFormer absolute-target baseline from SP500, 300 self-fed steps.

Reuses the loading, decoding, and rollout functions of
src/ar_abs_pf_rollout.py, but launches at SP500 and runs a fixed 300-step
horizon.  Writes only new files:

    src/results/pf_abs_sp500_300.json

Run with the PatchFormer environment:
    D:/anaconda/envs/patchformer/python.exe src/eval_pf_abs_sp500_300.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import ar_abs_pf_rollout as A          # noqa: E402
import ar_ktable_calce as K            # noqa: E402
import ar_rollout_baselines as arb     # noqa: E402
import run_pf_abs as R                 # noqa: E402

SP = 500
STEPS = 300
HORIZONS = (10, 20, 50, 100, 140)


def main() -> None:
    cfg = R.prepare_cfg("calce")
    cfg["_ds"] = "calce"
    series = arb.official_calce()
    _, _, df_all, minv, maxv = arb.build_frames(series, SP)
    model, ckpt = A.load_abs(cfg, SP, 1)
    _, _, man, diag = A.teacher_forced_abs(model, cfg, df_all, SP)

    cyc = df_all["Cycle"].values
    cap_mm = df_all["Capacity"].values.astype(np.float64)
    start = SP + 1
    i_start = int(np.where(cyc == start)[0][0])
    full = A.rollout_abs(model, cap_mm, i_start, cfg,
                         diag["target_scale_centre"],
                         diag["target_scale_scale"],
                         diag["scaler_mean"], diag["scaler_scale"],
                         minv, maxv, max_steps=STEPS)
    truth_mm = cap_mm[i_start:i_start + STEPS]
    truth = truth_mm * (maxv - minv) * cfg["rated"] + minv * cfg["rated"]
    assert len(full) == len(truth) == STEPS

    def block(n: int) -> dict:
        p, t = full[:n], truth[:n]
        return {"mae_ah": float(np.mean(np.abs(p - t))),
                "mse_ah2": float(np.mean((p - t) ** 2)),
                "last_ah": float(p[-1])}

    horizons = {str(h): block(h) for h in HORIZONS}
    horizons[str(STEPS)] = block(STEPS)
    cross = K.crossing_cycle(full, K.EOL_AH, start)
    out = {"checkpoint": ckpt, "sp": SP, "steps": STEPS,
           "start": start, "true_eol": 640, "threshold_ah": K.EOL_AH,
           "diag": {k: diag[k] for k in
                    ("scaler_mean", "scaler_scale", "target_scale_centre",
                     "target_scale_scale", "decode_err", "n")},
           "horizons": horizons,
           "pred_crossing_cycle": cross,
           "ae": None if cross is None else int(cross - 640),
           "final_pred_ah": float(full[-1]),
           "final_truth_ah": float(truth[-1])}
    os.makedirs(os.path.join(SRC, "results"), exist_ok=True)
    path = os.path.join(SRC, "results", "pf_abs_sp500_300.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"ckpt {os.path.relpath(ckpt, ROOT)}")
    print(f"decode max err {diag['decode_err']:.2e}")
    for h in sorted(horizons, key=int):
        b = horizons[h]
        print(f"  {h:>3}: MAE {b['mae_ah']:.5f} Ah  "
              f"MSE {b['mse_ah2']:.4e} Ah2")
    print(f"  crossing {cross}  AE {out['ae']}  "
          f"final {full[-1]:.4f} truth {truth[-1]:.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()