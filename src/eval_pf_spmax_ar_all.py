"""PatchFormer self-fed rollout at each dataset's largest SP."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ar_rollout_baselines as arb                      # noqa: E402
from train_calce_direct_fade import score               # noqa: E402

sys.path.insert(0, arb.REF_PF)
import assistant as _assistant                          # noqa: E402
_assistant.get_gpus_memory_info = lambda: (0, None)
import run_pf_nasa_adapted as R                        # noqa: E402

_orig_series = R._series_dict


def _series_dict(ds):
    if ds in ("panasonic", "gotion"):
        import json
        path = os.path.join(HERE, "results", f"series_{ds}.json")
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return {k: pd.DataFrame(v) for k, v in d.items()}
    return _orig_series(ds)


R._series_dict = _series_dict

PARAMS = {"calce": (500, 0.77), "nasa": (90, 1.40),
          "panasonic": (500, 2.12), "tju": (400, 1.75),
          "gotion": (750, 21.6), "mit": (400, 0.86)}


def load_pf(cfg, sp: int, run: int):
    from ModelsModify.PatchFormer import PatchFormerNetModel
    ckpt_dir = os.path.join(arb.REF_PF, cfg["out_dir"], cfg["test"],
                            "PatchFormer", f"SP{sp}", f"run{run}",
                            "checkpoints")
    files = sorted(os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir)
                   if f.endswith(".ckpt"))
    if not files:
        raise FileNotFoundError(ckpt_dir)
    os.chdir(arb.REF_PF)
    model = PatchFormerNetModel.load_from_checkpoint(files[0]).to(arb.DEV).eval()
    return model, files[0]


def rollout(model, cfg, df_all, minv: float, maxv: float,
            sc_m: float, sc_s: float, sp: int, steps: int):
    cyc = df_all["Cycle"].values
    cap_mm = df_all["Capacity"].values.astype(np.float64)
    i_sp = int(np.where(cyc == sp)[0][0])
    window = list(cap_mm[i_sp - cfg["seql"]:i_sp])
    pred = []
    for _ in range(steps):
        x = np.asarray(window[-cfg["seql"]:], dtype=np.float64)
        x_sc = ((x - sc_m) / sc_s).astype(np.float32)
        z = arb.net_out(model, x_sc.reshape(1, -1, 1), "pf")
        tgt = x * (maxv - minv) + minv
        y_rated = float(z[0] * tgt.std(ddof=1) + tgt.mean())
        if os.environ.get("PF_DEBUG") and (len(pred) % 50 == 0):
            print("step", len(pred), "x_tail", float(x[-1]),
                  "z", float(z[0]), "std", float(tgt.std(ddof=1)),
                  "y", y_rated, flush=True)
        if not pred and os.environ.get("PF_DEBUG"):
            print("step0 x", np.round(x[-3:], 4), "z", float(z[0]),
                  "std", float(tgt.std(ddof=1)), "y", y_rated,
                  "minv", minv, "maxv", maxv, "sc", sc_m, sc_s, flush=True)
        pred.append(y_rated * cfg["rated"])
        window.append((y_rated - minv) / (maxv - minv))
    return np.asarray(pred), np.asarray(cyc, dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True,
                    choices=("calce", "nasa", "panasonic", "tju", "gotion", "mit"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--sp", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    os.chdir(arb.REF_PF)
    sp, threshold = PARAMS[args.dataset]
    if args.sp is not None:
        sp = args.sp
    cfg = R.prepare_cfg(args.dataset)
    cfg["_ds"] = args.dataset
    test = cfg["test"]
    series = R._series_dict(args.dataset)
    steps = len(series[test]) - sp
    df_train, df_test, df_all = R.build_dfs(cfg, sp)
    testing, _ = R.make_dataset(df_test, cfg["batch"], False, False, cfg["seql"])
    sc = testing.scalers["Capacity"]
    sc_m, sc_s = float(sc.mean_[0]), float(sc.scale_[0])
    os.chdir(ROOT)
    raw = pd.concat([pd.DataFrame({"BatteryName": n, "Cycle": g["Cycle"],
                                   "Capacity": g["Capacity"]})
                     for n, g in series.items()]).reset_index(drop=True)
    raw["Capacity"] /= cfg["rated"]
    in_test = raw["BatteryName"] == cfg["test"]
    tr = raw[(~in_test) | (in_test & (raw["Cycle"] < sp))]
    minv, maxv = float(tr["Capacity"].min()), float(tr["Capacity"].max())
    truth_all = np.asarray(series[cfg["test"]]["Capacity"].values, dtype=np.float64)
    truth = truth_all[sp:sp + steps]
    rows = []
    for run in range(1, args.runs + 1):
        model, ckpt = load_pf(cfg, sp, run)
        os.chdir(ROOT)
        pred, _ = rollout(model, cfg, df_all, minv, maxv, sc_m, sc_s, sp, steps)
        m = min(len(pred), len(truth))
        pred, tr_ = pred[:m], truth[:m]
        s = score(pred, tr_, threshold, first_cycle=sp + 1)
        rows.append({"run": run, "ckpt": os.path.relpath(ckpt, ROOT),
                     "mae_ah": s["mae_ah"], "mse_ah2": s["mse_ah2"],
                     "ae": s["ae"], "final_pred": float(pred[-1]),
                     "final_truth": float(tr_[-1])})
        print(run, "MAE %.4f MSE %.3e final %.3f" %
              (s["mae_ah"], s["mse_ah2"], pred[-1]), flush=True)
        del model
    out = args.out or os.path.join(HERE, "results",
                                   f"pf_{args.dataset}_sp{sp}_ar.json")
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "sp": sp, "steps": steps,
                   "seql": cfg["seql"], "runs": rows,
                   "mae_mean": float(np.mean([r["mae_ah"] for r in rows])),
                   "mse_mean": float(np.mean([r["mse_ah2"] for r in rows]))},
                  f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()