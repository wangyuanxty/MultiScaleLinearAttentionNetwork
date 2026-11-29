"""Retrain main-model NASA SP50 seeds (default 11-20) into the retrain slot.

Same recipe and evaluator as retrain_main_nasa_sp50_s12.py; the published
checkpoints under checkpoints/per_sp/nasa/ are not touched.

Usage: cd src && python retrain_main_nasa_sp50_extra.py [start] [count]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_per_sp as A                       # noqa: E402
from make_figures import load_series           # noqa: E402

DS, SP = "nasa", 50
START = int(sys.argv[1]) if len(sys.argv) > 1 else 11
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def main() -> None:
    caps, train_cells, test_cell, W, _sps, eol_ah = load_series(DS)
    caps = {c: caps[c].astype(np.float32) for c in caps}
    test_cells = [test_cell] if isinstance(test_cell, str) else list(test_cell)
    all_tr = np.concatenate([caps[c] for c in train_cells])
    lo, hi = float(all_tr.min()), float(all_tr.max())
    Xtr, Ytr = A.build_windows(caps, train_cells, lo, hi, W)
    Xts, Yts = A.build_windows(caps, test_cells, lo, hi, W, max_cycle=SP)
    X_all = np.vstack([Xtr, Xts])
    Y_all = np.concatenate([Ytr, Yts])

    outdir = os.path.join(HERE, "..", "checkpoints", "per_sp_retrain", DS)
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(
        HERE, "results", f"retrain_{DS}_sp{SP}_s{START}-{START + COUNT - 1}.json")
    out = {}
    for seed in range(START, START + COUNT):
        model = A.train_one(seed, X_all, Y_all, W)
        torch.save({"state_dict": model.state_dict(), "seed": seed,
                    "lo": lo, "hi": hi, "W": W, "sp": SP, "eol_ah": eol_ah,
                    "test_cells": test_cells, "train_cells": train_cells,
                    "abs_target": False, "tgt_mode": "zscore"},
                   os.path.join(outdir, f"SP{SP}_seed{seed}.pt"))
        rows = A.eval_sp(model, caps, test_cells, lo, hi, W, SP, eol_ah)
        mae = float(np.mean([r["MAE"] for r in rows]))
        out[str(seed)] = {"rows": rows, "mae": mae}
        print(f"seed {seed}: MAE={mae:.5f} AE={[r['AE'] for r in rows]}",
              flush=True)
        del model
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print("wrote", out_path)


if __name__ == "__main__":
    main()