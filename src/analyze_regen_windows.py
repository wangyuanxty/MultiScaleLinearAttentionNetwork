"""MAE at capacity-regeneration events, main vs no-exchange, PANASONIC.

A regeneration event is a cycle where the true capacity rises by more than
RISE_Ah over the previous cycle.  Each event marks the cycle where the rise
first becomes visible to the grader (the model has not seen it yet) and the
three cycles that follow.  Errors are averaged over those marked cycles and
over the remaining cycles separately, per seed, then paired across seeds.

Both arms are evaluated with the same unbiased window-std decode.

Writes results/regen_window_mae.json.

Usage: cd src && python analyze_regen_windows.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model          # noqa: E402
from make_figures import load_series           # noqa: E402
from train_per_sp import DEV, EPS              # noqa: E402

DS = sys.argv[1] if len(sys.argv) > 1 else "panasonic"
SPS = {"panasonic": (300, 400, 500), "calce": (300, 400, 500),
       "nasa": (50, 70, 90)}[DS]
SEEDS = range(1, 11)
RISE_Ah = 0.004          # one-cycle rise that counts as an event
N_POST = 3               # cycles after the rise start included in the event
ROOT = os.path.dirname(HERE)


def predict(ck_path: str, caps, test_cell, sp: int):
    ck = torch.load(ck_path, map_location=DEV, weights_only=False)
    W, lo, hi = int(ck["W"]), float(ck["lo"]), float(ck["hi"])
    cfg = ck.get("cfg", None)
    model = build_gdn_model(
        multiscale=True, stage_query=("multi_wide" not in ck_path),
        input_dim=1, window_size=W, output_len=1, readout="last",
        d_model=95 if "multi_wide" in ck_path else 64,
    ).to(DEV)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    seq = (np.asarray(caps[test_cell], dtype=np.float64) - lo) / (hi - lo + EPS)
    idx = np.arange(sp, len(seq))
    X = np.stack([seq[i - W:i, None] for i in idx]).astype(np.float32)
    wmean = X[:, :, 0].mean(axis=1)
    xt = torch.tensor(X, device=DEV)
    wstd = xt[:, :, 0].std(dim=1).cpu().numpy()
    with torch.no_grad():
        raw = model(xt).squeeze(-1).cpu().numpy()
    pred = raw * wstd + wmean
    truth = seq[sp:]
    return pred, truth, (hi - lo)


def event_masks(truth: np.ndarray, rise_norm: float, W: int) -> dict:
    """Four event definitions, all anchored on one-cycle rises."""
    d = np.diff(np.concatenate([[truth[0]], truth]))
    rises = np.flatnonzero(d > rise_norm)
    masks = {}
    for name, span in (("rise_only", 0), ("rise_plus3", N_POST), ("rise_W", W)):
        m = np.zeros(len(truth), dtype=bool)
        for i in rises:
            m[i:min(len(m), i + 1 + span)] = True
        masks[name] = m
    # segment: from the rise until the level falls back to the pre-rise value
    seg = np.zeros(len(truth), dtype=bool)
    for i in rises:
        base = truth[i - 1] if i > 0 else truth[i]
        j = i
        while j < len(truth) and truth[j] > base:
            j += 1
        seg[i:j] = True
    masks["segment"] = seg
    return masks


def main() -> None:
    caps, train_cells, test_cell, _W, _sps, _eol = load_series(DS)
    all_tr = np.concatenate([np.asarray(caps[c], dtype=np.float64)
                             for c in train_cells])
    span = float(all_tr.max() - all_tr.min())
    rise_norm = RISE_Ah / span
    out = {}
    print(f"{DS}: rise > {RISE_Ah} Ah; windows: rise only / +{N_POST} / +W / segment")
    for sp in SPS:
        rows = []
        for seed in SEEDS:
            pmain, truth, span = predict(
                os.path.join(ROOT, "checkpoints", "per_sp", DS,
                             f"SP{sp}_seed{seed}.pt"), caps, test_cell, sp)
            parm, truth2, span2 = predict(
                os.path.join(ROOT, "checkpoints", "per_sp_abl", DS,
                             "multi_wide", f"SP{sp}_seed{seed}.pt"),
                caps, test_cell, sp)
            mask = event_masks(truth, rise_norm, 30)
            err_m = np.abs(pmain - truth) * span
            err_a = np.abs(parm - truth2) * span2
            row = {"seed": seed}
            for name, m in mask.items():
                row[f"main_{name}"] = float(err_m[m].mean())
                row[f"arm_{name}"] = float(err_a[m].mean())
                row[f"n_{name}"] = int(m.sum())
            rows.append(row)
        out[str(sp)] = {"rows": rows}
        print(f"SP{sp}:")
        for name in ("rise_only", "rise_plus3", "rise_W", "segment"):
            mainv = np.array([r[f"main_{name}"] for r in rows])
            armv = np.array([r[f"arm_{name}"] for r in rows])
            p = wilcoxon(mainv, armv).pvalue
            out[str(sp)][name] = {"main": float(mainv.mean()),
                                  "arm": float(armv.mean()),
                                  "p": float(p),
                                  "n_marked": rows[0][f"n_{name}"]}
            print(f"   {name:10s} n={rows[0][f'n_{name}']:3d}  "
                  f"main {mainv.mean():.4f}  arm {armv.mean():.4f}  "
                  f"({100 * (mainv.mean() - armv.mean()) / armv.mean():+.1f}%)  "
                  f"p={p:.3f}")
    with open(os.path.join(HERE, "results", f"regen_window_mae_{DS}.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote results/regen_window_mae_{DS}.json")


if __name__ == "__main__":
    main()