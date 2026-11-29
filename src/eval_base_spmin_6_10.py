"""Base-model AR MAE at each dataset's smallest SP, seeds 6-10.

Companion to eval_base_spmin_5seed.py, which covers seeds 1-5 and must not
be overwritten.  Same protocol and evaluator; the two files together give
the ten-seed base side of the long-horizon rollout table.

Usage: cd src && python eval_base_spmin_6_10.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from eval_base_spmin_5seed import rollout                # noqa: E402
from make_figures import load_series                    # noqa: E402
from train_calce_direct_fade import score               # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results", "base_spmin_6_10.json")


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    res = {}
    for ds in ("calce", "nasa", "panasonic", "tju", "gotion", "mit"):
        caps, cells, test, width, sps, thr = load_series(ds)
        sp = min(sps)
        steps = len(caps[test]) - sp
        rows = []
        for seed in range(6, 11):
            ck = torch.load(os.path.join(ROOT, "checkpoints", "per_sp", ds,
                                         f"SP{sp}_seed{seed}.pt"),
                            map_location="cpu", weights_only=False)
            pred = rollout(ck, caps, test, sp, steps)
            truth = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
            s = score(pred, truth, thr, first_cycle=sp + 1)
            rows.append({"seed": seed, "mae": s["mae_ah"],
                         "mse": s["mse_ah2"], "ae": s["ae"]})
            print(f"{ds} SP{sp} seed{seed}: MAE {s['mae_ah']:.4f}", flush=True)
        res[ds] = {"sp": sp, "steps": steps, "rows": rows,
                   "mae": float(np.mean([r["mae"] for r in rows]))}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()