"""PatchFormer NASA SP90 autoregressive MSE (78 steps from cycle 91)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import ar_rollout_baselines as arb          # noqa: E402
sys.path.insert(0, arb.REF_PF)
import assistant as _assistant              # noqa: E402
_assistant.get_gpus_memory_info = lambda: (0, None)
import run_pf_nasa_adapted as R            # noqa: E402

SP, STEPS = 90, 78
CFG = R.prepare_cfg("nasa")
CFG["_ds"] = "nasa"
SERIES = R._series_dict("nasa")


def load_pf(run: int):
    from ModelsModify.PatchFormer import PatchFormerNetModel
    ckpt_dir = os.path.join(
        arb.REF_PF, "results_RUL_prediction_sl_30", "B0005", "PatchFormer",
        f"SP{SP}", f"run{run}", "checkpoints")
    files = sorted(os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir)
                   if f.endswith(".ckpt"))
    if not files:
        raise FileNotFoundError(ckpt_dir)
    os.chdir(arb.REF_PF)
    sys.path.insert(0, arb.REF_PF)
    model = PatchFormerNetModel.load_from_checkpoint(files[0]).to(arb.DEV).eval()
    return model, files[0]


def rollout(model, minv, maxv, sc_m, sc_s, rated, steps=STEPS):
    df_all = R.build_dfs(CFG, SP)[2]
    cyc = df_all["Cycle"].values
    cap_mm = df_all["Capacity"].values.astype(np.float64)
    i_sp = int(np.where(cyc == SP)[0][0])
    window = list(cap_mm[i_sp - CFG["seql"]:i_sp])
    pred = []
    for _ in range(steps):
        x = np.asarray(window[-CFG["seql"]:], dtype=np.float64)
        x_sc = ((x - sc_m) / sc_s).astype(np.float32)
        z = arb.net_out(model, x_sc.reshape(1, -1, 1), "pf")
        tgt = x * (maxv - minv) + minv
        y_rated = float(z[0] * tgt.std(ddof=1) + tgt.mean())
        pred.append(y_rated * rated)
        window.append((y_rated - minv) / (maxv - minv))
    return np.asarray(pred), cap_mm, i_sp


def main() -> None:
    os.chdir(ROOT)
    df_train, df_test, df_all = R.build_dfs(CFG, SP)
    testing, _ = R.make_dataset(df_test, CFG["batch"], False, False, CFG["seql"])
    sc = testing.scalers["Capacity"]
    sc_m, sc_s = float(sc.mean_[0]), float(sc.scale_[0])
    import pandas as pd
    raw = pd.concat([pd.DataFrame({"BatteryName": n, "Cycle": g["Cycle"],
                                   "Capacity": g["Capacity"]})
                     for n, g in SERIES.items()]).reset_index(drop=True)
    raw["Capacity"] /= CFG["rated"]
    in_test = raw["BatteryName"] == CFG["test"]
    tr = raw[(~in_test) | (in_test & (raw["Cycle"] < SP))]
    minv, maxv = float(tr["Capacity"].min()), float(tr["Capacity"].max())
    truth_all = np.asarray(SERIES["B0005"]["Capacity"].values, dtype=np.float64)
    truth = truth_all[SP:SP + STEPS]
    rows = []
    for run in (1, 2, 3):
        model, ckpt = load_pf(run)
        os.chdir(ROOT)
        pred, _, _ = rollout(model, minv, maxv, sc_m, sc_s, CFG["rated"])
        mse = float(np.mean((pred - truth) ** 2))
        rows.append({"run": run, "ckpt": os.path.relpath(ckpt, ROOT),
                     "mse_ah2": mse, "final_pred": float(pred[-1]),
                     "final_truth": float(truth[-1])})
        print(run, mse, pred[-1], truth[-1], flush=True)
        del model
    out = os.path.join(SRC, "results", "pf_nasa_sp90_ar.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"sp": SP, "steps": STEPS, "runs": rows,
                   "mse_mean": float(np.mean([r["mse_ah2"] for r in rows])),
                   "mse_std": float(np.std([r["mse_ah2"] for r in rows], ddof=1))},
                  f, indent=2)
    print("mean", np.mean([r["mse_ah2"] for r in rows]), flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()