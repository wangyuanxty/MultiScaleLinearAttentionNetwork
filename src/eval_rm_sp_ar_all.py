"""RUL-Mamba self-fed rollout at each dataset's smallest SP."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import make_figures as _mf                               # noqa: E402
_orig_load_series = _mf.load_series


def _load_series(ds):
    """numpy-1 env cannot unpickle the numpy-2 caches for these datasets."""
    if ds in ("panasonic", "gotion"):
        with open(os.path.join(HERE, "results", f"series_{ds}.json"),
                  encoding="utf-8") as f:
            d = json.load(f)
        caps = {k: np.asarray(v["Capacity"], dtype=np.float64)
                for k, v in d.items()}
        return caps, None, None, None, None, None
    return _orig_load_series(ds)


_mf.load_series = _load_series

import ar_baselines_tju as T                             # noqa: E402

B = T.B

EXTRA = {
    "panasonic": dict(sp=300, test="Cell03", cells=None, rated=3.03,
                      seql=30, eol_ah=2.12, eol_frac=0.7,
                      pf_root="results_PANASONIC_RUL_prediction_sl_30",
                      rm_ds="PANASONIC", ks=(50, 100), start=None),
    "gotion": dict(sp=450, test="Cell01", cells=None, rated=27.0,
                   seql=30, eol_ah=21.6, eol_frac=0.8,
                   pf_root="results_GOTION_RUL_prediction_sl_30",
                   rm_ds="GOTION", ks=(50, 100), start=None),
}
T.CFG.update(EXTRA)


def crossing(v: np.ndarray, thr: float):
    hits = np.flatnonzero((v[:-1] >= thr) & (v[1:] < thr))
    return int(hits[0]) if hits.size else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ds", required=True, choices=sorted(T.CFG))
    ap.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    T.configure(args.ds)
    sp, test = T.SP, T.TEST_CELL
    series = T.ours_series()
    steps = len(series[test]) - sp
    out = os.path.abspath(args.out or os.path.join(
        HERE, "results", f"rm_{args.ds}_sp{sp}_ar.json"))
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    rows = []
    for run in args.runs:
        try:
            model, ckpt = T.load_rm(sp, run)
        except (FileNotFoundError, IndexError, OSError) as e:
            print("run%d: NO CHECKPOINT (%s)" % (run, e), flush=True)
            continue
        _tr, _te, df_all, minv, maxv = B.build_frames(series, sp)
        i_sp = int(np.where(df_all["Cycle"].values == sp)[0][0])
        _yt, _yp, _man, _off, diag = B.teacher_forced(
            model, df_all, minv, maxv, sp, i_sp, "rm")
        sc_m, sc_s = diag["scaler_mean"], diag["scaler_scale"]
        preds, i_launch = B.rollout(model, df_all, minv, maxv, sp, sc_m, sc_s,
                                    max_steps=steps, name="rm")
        to_ah = lambda v: (np.asarray(v, np.float64) * (maxv - minv)
                           + minv) * T.RATED
        p_ah = to_ah(preds)
        tv = to_ah(df_all["Capacity"].values)
        t_ah = tv[i_launch:i_launch + len(p_ah)]
        m = min(len(p_ah), len(t_ah))
        p_ah, t_ah = p_ah[:m], t_ah[:m]
        pc, tc = crossing(p_ah, T.EOL_AH), crossing(t_ah, T.EOL_AH)
        ae = None if pc is None or tc is None else abs(pc - tc)
        row = {"run": run, "ckpt": os.path.relpath(ckpt, B.PROOT),
               "mae_ah": float(np.mean(np.abs(p_ah - t_ah))),
               "mse_ah2": float(np.mean((p_ah - t_ah) ** 2)),
               "ae": ae, "final_pred": float(p_ah[-1]),
               "final_truth": float(t_ah[-1])}
        rows.append(row)
        print(run, "MAE %.4f MSE %.3e final %.3f" %
              (row["mae_ah"], row["mse_ah2"], row["final_pred"]), flush=True)
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.ds, "sp": sp, "steps": steps,
                   "runs": rows,
                   "mae_mean": float(np.mean([r["mae_ah"] for r in rows])),
                   "mse_mean": float(np.mean([r["mse_ah2"] for r in rows]))},
                  f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()