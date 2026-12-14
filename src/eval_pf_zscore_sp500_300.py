"""Official z-score PatchFormer baseline from SP500, 300 self-fed steps.

Uses every SP500 run (1..10) of the checkpoint family the paper's baseline
uses: results_CALCE_RUL_prediction_sl_64 (.../SP500/runN) with the
EncoderNormalizer decode `z * std(encoder target) + mean(encoder target)`.

Writes only a new file:
    src/results/pf_zscore_sp500_300.json

Run with the PatchFormer environment:
    D:/anaconda/envs/patchformer/python.exe src/eval_pf_zscore_sp500_300.py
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

import ar_rollout_baselines as arb     # noqa: E402

SP = 500
STEPS = 300
HORIZONS = (10, 20, 50, 100, 140)
EOL = 640


def stats(vals):
    a = np.asarray([v for v in vals if v is not None], dtype=np.float64)
    if len(a) == 0:
        return {"n": 0, "mean": None, "std": None}
    return {"n": int(len(a)), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def main() -> None:
    series = arb.official_calce()
    _, _, df_all, minv, maxv = arb.build_frames(series, SP)
    cyc = df_all["Cycle"].values
    cap_mm = df_all["Capacity"].values.astype(np.float64)
    i_sp = int(np.where(cyc == SP)[0][0])
    truth_mm = cap_mm[i_sp:i_sp + STEPS]

    def to_ah(q_mm):
        return np.asarray(q_mm) * (maxv - minv) * arb.RATED + minv * arb.RATED

    truth_ah = to_ah(truth_mm)

    rows = []
    for run in range(1, 11):
        model, ckpt = arb.load_pf(SP, run)
        os.chdir(ROOT)
        y_true, y_pred, man, off, diag = arb.teacher_forced(
            model, df_all, minv, maxv, SP, i_sp, "pf")
        sc_m, sc_s = diag["scaler_mean"], diag["scaler_scale"]
        pred_mm, _ = arb.rollout(model, df_all, minv, maxv, SP, sc_m, sc_s,
                                 max_steps=STEPS, name="pf")
        pred_ah = to_ah(pred_mm)
        tf_mae = float(np.mean(np.abs(y_true - y_pred)))
        rec = {"run": run, "ckpt": os.path.relpath(ckpt, ROOT),
               "tf_mae_ah": tf_mae, "horizons": {}}
        for h in HORIZONS + (STEPS,):
            p, t = pred_ah[:h], truth_ah[:h]
            rec["horizons"][str(h)] = {
                "mae_ah": float(np.mean(np.abs(p - t))),
                "mse_ah2": float(np.mean((p - t) ** 2)),
                "last_ah": float(p[-1])}
        idx = arb.first_crossing(pred_ah, 0.77)
        rec["pred_crossing_cycle"] = None if idx < 0 else int(SP + 1 + idx)
        rec["ae"] = (None if idx < 0
                     else int(SP + 1 + idx - EOL))
        rows.append(rec)
        print(f"  run {run:2d}: TF MAE {tf_mae:.4f}  "
              f"MSE@140 {rec['horizons']['140']['mse_ah2']:.3e}  "
              f"MSE@300 {rec['horizons']['300']['mse_ah2']:.3e}  "
              f"AE {rec['ae']}", flush=True)
        del model

    agg = {}
    for h in HORIZONS + (STEPS,):
        agg[str(h)] = {
            "mae_ah": stats([r["horizons"][str(h)]["mae_ah"] for r in rows]),
            "mse_ah2": stats([r["horizons"][str(h)]["mse_ah2"] for r in rows]),
        }
    ae = stats([r["ae"] for r in rows])
    crossed = sum(1 for r in rows if r["ae"] is not None)
    out = {"sp": SP, "steps": STEPS, "runs": rows, "aggregate": agg,
           "ae": {**ae, "crossed": crossed, "n_runs": len(rows)},
           "true_eol": EOL, "threshold_ah": 0.77,
           "decode": "EncoderNormalizer per-window"}
    path = os.path.join(SRC, "results", "pf_zscore_sp500_300.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("\nmean over 10 runs")
    for h in sorted(agg, key=int):
        m = agg[h]["mae_ah"]
        s = agg[h]["mse_ah2"]
        print(f"  {h:>3}: MAE {m['mean']:.5f} ± {m['std']:.5f}  "
              f"MSE {s['mean']:.4e} ± {s['std']:.4e}")
    print(f"  AE: crossed {crossed}/10, "
          f"mean {ae['mean']} ± {ae['std']} (crossers only)")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()