"""Base-model AR MAE at each dataset's smallest SP, seeds 1-5."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                        # noqa: E402
from make_figures import load_series                         # noqa: E402
from train_calce_direct_fade import score                    # noqa: E402
from train_per_sp import EPS, window_std                     # noqa: E402

ROOT = os.path.dirname(HERE)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def rollout(ck: dict, caps: dict, test: str, sp: int, steps: int):
    lo, hi = ck["lo"], ck["hi"]
    unit = hi - lo
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=ck["W"], output_len=1,
                            readout="last").to(DEV)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    hist = list(seq[sp - ck["W"]:sp])
    pred = []
    for _ in range(steps):
        win = np.asarray(hist[-ck["W"]:], dtype=np.float32)
        x = torch.tensor(win[None, :, None]).to(DEV)
        z = float(model(x).squeeze())
        y = z * (float(window_std(win)) + EPS) + float(win.mean())
        pred.append(y * unit + lo)
        hist.append(y)
    return np.asarray(pred)


def main() -> None:
    out = os.path.join(HERE, "results", "base_spmin_5seed.json")
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    res = {}
    for ds in ("calce", "nasa", "panasonic", "tju", "gotion", "mit"):
        caps, cells, test, width, sps, thr = load_series(ds)
        sp = min(sps)
        steps = len(caps[test]) - sp
        rows = []
        for seed in range(1, 6):
            ck = torch.load(os.path.join(ROOT, "checkpoints", "per_sp", ds,
                                         f"SP{sp}_seed{seed}.pt"),
                            map_location="cpu", weights_only=False)
            pred = rollout(ck, caps, test, sp, steps)
            truth = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
            s = score(pred, truth, thr, first_cycle=sp + 1)
            rows.append({"seed": seed, "mae": s["mae_ah"],
                         "mse": s["mse_ah2"], "ae": s["ae"]})
        mae = float(np.mean([r["mae"] for r in rows]))
        mse = float(np.mean([r["mse"] for r in rows]))
        res[ds] = {"sp": sp, "steps": steps, "rows": rows,
                   "mae": mae, "mse": mse}
        print(f"{ds} SP{sp} {steps}: MAE {mae:.4f} MSE {mse:.3e}", flush=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()