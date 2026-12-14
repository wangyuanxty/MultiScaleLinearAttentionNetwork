"""MIT extrapolation runner: the missing arms of the seed 2-3 runs.

Reuses the training and evaluation of train_query_ir_3arm without modifying
it, and restores the MIT arm split used for the seed-1 and seed-2/3 runs:
train on the first 90% of every life, evaluate the last 10%.

Writes per-seed values as well as the mean, so a JSON can never again be
mistaken for a three-seed run when it only holds seeds 2 and 3.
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

from train_query_ir_3arm import ARMS, EPS, evaluate, train, windows  # noqa: E402
from eval_multiseed import true_rul                                  # noqa: E402
from mit_ir import load_data                                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="C_concat_ir")
    ap.add_argument("--seed-start", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--life-frac", type=float, default=0.9)
    ap.add_argument("--lam0", type=float, default=0.1)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out", default=os.path.join(
        HERE, "results", "mit_extrap_missing.json"))
    a = ap.parse_args()
    selected = [s.strip() for s in a.arms.split(",") if s.strip()]
    unknown = [s for s in selected if s not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; choose from {list(ARMS)}")

    caps, feats, train_cells, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))
    th = (eol_ah - lo_c) / (hi_c - lo_c + EPS)
    print(f"MIT  test cell {test_cell}  W={W}  SP={sp}  "
          f"seeds {a.seed_start}..{a.seeds}  arms {selected}", flush=True)

    Xtr, Ytr, Ptr = windows(caps, feats, train_cells, lo_c, hi_c, lo_i, hi_i,
                            W, life_frac=a.life_frac)
    Xsp, Ysp, Psp = windows(caps, feats, [test_cell], lo_c, hi_c, lo_i, hi_i,
                            W, max_cycle=sp, life_frac=a.life_frac)
    eval_start = int(len(caps[test_cell]) * a.life_frac)
    X = np.vstack([Xtr, Xsp])
    Y = np.concatenate([Ytr, Ysp])
    P = np.vstack([Ptr, Psp])
    print(f"train windows {len(X)}  ({len(Xtr)} from train cells, "
          f"{len(Xsp)} before SP)  eval from cycle {eval_start}", flush=True)

    out = {}
    for arm in selected:
        input_dim, query_ir, gate_ir = ARMS[arm]
        maes, r2s, aes = [], [], []
        for seed in range(a.seed_start, a.seeds + 1):
            m = train(seed, X, Y, P, input_dim, query_ir, gate_ir,
                      lam0=a.lam0, tag=arm)
            if a.save_ckpt:
                os.makedirs(a.save_ckpt, exist_ok=True)
                sd = {k: v for k, v in m.state_dict().items()
                      if not k.startswith("head_delta_ir")}
                torch.save({"state_dict": sd, "arm": arm, "seed": seed,
                            "input_dim": input_dim, "query_ir": query_ir,
                            "gate_ir": gate_ir},
                           os.path.join(a.save_ckpt, f"{arm}_seed{seed}.pt"))
            mae, r2, pred, truth = evaluate(
                m, caps, feats, test_cell, sp, W, lo_c, hi_c, lo_i, hi_i,
                input_dim, query_ir, gate_ir, start=eval_start)
            ae = abs(true_rul(truth, th) - true_rul(pred, th))
            maes.append(mae)
            r2s.append(r2)
            aes.append(ae)
            print(f"  {arm:12s} seed {seed:2d}  MAE {mae:.4f}  "
                  f"R2 {r2:.4f}  AE {ae:.0f}", flush=True)
        out[arm] = {
            "seeds": list(range(a.seed_start, a.seeds + 1)),
            "maes": maes,
            "r2s": r2s,
            "aes": aes,
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else None,
            "r2_mean": float(np.mean(r2s)),
            "ae_mean": float(np.mean(aes)),
        }
        print(f"  {arm}: MAE {out[arm]['mae_mean']:.4f}  "
              f"R2 {out[arm]['r2_mean']:.4f}  AE {out[arm]['ae_mean']:.1f}\n",
              flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"sp": sp, "life_frac": a.life_frac,
                   "seed_start": a.seed_start, "seed_end": a.seeds,
                   "arms": out}, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()