"""Recompute the PANASONIC SP400 row under both std conventions.

The 2026-09-17 two-convention run predates the loader switch to
[300, 400, 500], so that row is missing from tableA_two_conventions.json.
Everything else in that file stands; only this row is recomputed here.

Writes results/tableA_panasonic_sp400.json (new file; the original is not
touched) and, if it is present, results/tableA_two_conventions_sp400.json
as a merged copy.

Usage: cd src && python recompute_tableA_panasonic_sp400.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import recompute_tableA as R                    # noqa: E402

DS, SP = "panasonic", 400
SEEDS = range(1, 11)
OUT = "results/tableA_panasonic_sp400.json"


def main() -> None:
    caps, _tr, _te, _W, _sps, eol_ah = R.load_series(DS)
    root = R.pick_root(DS, SP)
    if root is None:
        raise SystemExit(f"no checkpoints for {DS} SP{SP}")
    rows = []
    for seed in SEEDS:
        p = os.path.join(root, DS, "SP%d_seed%d.pt" % (SP, seed))
        if not os.path.exists(p):
            print("  missing", p)
            continue
        ck = torch.load(p, map_location=R.DEV, weights_only=False)
        W, lo, hi = int(ck["W"]), float(ck["lo"]), float(ck["hi"])
        mode = ck.get("tgt_mode", "zscore")
        tcs = [c for c in ck.get("test_cells", []) if c in caps]
        model = R.build_gdn_model(multiscale=True, stage_query=True,
                                  input_dim=1, window_size=W, output_len=1,
                                  readout="last").to(R.DEV)
        model.load_state_dict(ck["state_dict"])
        for r in R.eval_both(model, caps, tcs, lo, hi, W, SP, eol_ah, mode):
            r["seed"] = seed
            rows.append(r)
        del model, ck
        torch.cuda.empty_cache()

    def mean(k, f):
        return float(np.mean([r[k][f] for r in rows]))

    print("%s SP%d n=%d  MAE %.6f -> %.6f  R2 %.4f -> %.4f  AE %.2f -> %.2f"
          % (DS, SP, len(rows), mean("numpy_biased", "MAE"), mean("torch", "MAE"),
             mean("numpy_biased", "R2"), mean("torch", "R2"),
             mean("numpy_biased", "AE"), mean("torch", "AE")))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({DS: {str(SP): rows}}, f, indent=2)
    print("wrote", OUT)

    src = os.path.join(HERE, "results", "tableA_two_conventions.json")
    if os.path.exists(src):
        full = json.load(open(src, encoding="utf-8"))
        full.setdefault(DS, {})[str(SP)] = rows
        dst = os.path.join(HERE, "results",
                           "tableA_two_conventions_sp400.json")
        with open(dst, "w", encoding="utf-8") as f:
            json.dump(full, f, indent=2)
        print("wrote", dst)


if __name__ == "__main__":
    main()