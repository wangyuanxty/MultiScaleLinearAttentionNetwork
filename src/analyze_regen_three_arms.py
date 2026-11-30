"""PANASONIC regeneration-segment MAE for three equal-parameter arms.

main          multi-scale + stage-query exchange (d_model 64, 483,866)
multi_wide    multi-scale, no exchange            (d_model 95, 484,067)
single_wide   single branch, widened              (d_model 304, 483,514)

Errors are reported on the complete regeneration segments (truth from a
local low to the end of the rebound, gain >= RISE_Ah) and on the rest,
per seed, then paired across ten seeds.  Unbiased window-std decode for
all three.

Usage: cd src && python analyze_regen_three_arms.py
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
SPS = {"panasonic": (300, 400, 500), "nasa": (50, 70, 90),
       "calce": (300, 400, 500)}[DS]
SEEDS = range(1, 11)
RISE_Ah = 0.004
ROOT = os.path.dirname(HERE)
ARMS = {
    "main": dict(multiscale=True, stage_query=True, d_model=64, path=None),
    "multi_wide": dict(multiscale=True, stage_query=False, d_model=95,
                       path="per_sp_abl"),
    "single_wide": dict(multiscale=False, stage_query=False, d_model=304,
                        path="per_sp_abl"),
}


def predict(name, cfg, seed, caps, test_cell, sp):
    if cfg["path"]:
        p = os.path.join(ROOT, "checkpoints", "per_sp_abl", DS, name,
                         f"SP{sp}_seed{seed}.pt")
    else:
        p = os.path.join(ROOT, "checkpoints", "per_sp", DS,
                         f"SP{sp}_seed{seed}.pt")
    ck = torch.load(p, map_location=DEV, weights_only=False)
    W, lo, hi = int(ck["W"]), float(ck["lo"]), float(ck["hi"])
    model = build_gdn_model(multiscale=cfg["multiscale"],
                            stage_query=cfg["stage_query"], input_dim=1,
                            window_size=W, output_len=1, readout="last",
                            d_model=cfg["d_model"]).to(DEV)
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
    return raw * wstd + wmean, seq[sp:], hi - lo


def segments(truth: np.ndarray, rise: float) -> np.ndarray:
    d = np.diff(np.concatenate([[truth[0]], truth]))
    mask = np.zeros(len(truth), dtype=bool)
    for i in np.flatnonzero(d > rise):
        base = truth[i - 1] if i > 0 else truth[i]
        j = i
        while j < len(truth) and truth[j] > base:
            j += 1
        mask[i:j] = True
    return mask


def main() -> None:
    caps, train_cells, test_cell, _W, _sps, _eol = load_series(DS)
    all_tr = np.concatenate([np.asarray(caps[c], dtype=np.float64)
                             for c in train_cells])
    rise = RISE_Ah / float(all_tr.max() - all_tr.min())
    out = {}
    print(f"{DS}: complete regeneration segments; rise > {RISE_Ah} Ah")
    for sp in SPS:
        rows = []
        for seed in SEEDS:
            rec = {"seed": seed}
            for name, cfg in ARMS.items():
                pred, truth, span = predict(name, cfg, seed, caps, test_cell, sp)
                mask = segments(truth, rise)
                err = np.abs(pred - truth) * span
                rec[f"{name}_seg"] = float(err[mask].mean())
                rec[f"{name}_rest"] = float(err[~mask].mean())
                rec["n_seg"] = int(mask.sum())
            rows.append(rec)
        out[str(sp)] = {"rows": rows}
        print(f"SP{sp}: segment cycles {rows[0]['n_seg']}")
        for part in ("seg", "rest"):
            vals = {n: np.array([r[f"{n}_{part}"] for r in rows]) for n in ARMS}
            pm = wilcoxon(vals["main"], vals["multi_wide"]).pvalue
            ps = wilcoxon(vals["main"], vals["single_wide"]).pvalue
            out[str(sp)][part] = {n: float(v.mean()) for n, v in vals.items()}
            out[str(sp)][f"p_mw_{part}"] = float(pm)
            out[str(sp)][f"p_sw_{part}"] = float(ps)
            print(f"  {part:4s} main {vals['main'].mean():.4f}  "
                  f"multi_wide {vals['multi_wide'].mean():.4f} "
                  f"({100 * (vals['main'].mean() - vals['multi_wide'].mean()) / vals['multi_wide'].mean():+.1f}%, p={pm:.3f})  "
                  f"single_wide {vals['single_wide'].mean():.4f} "
                  f"({100 * (vals['main'].mean() - vals['single_wide'].mean()) / vals['single_wide'].mean():+.1f}%, p={ps:.3f})")
    with open(os.path.join(HERE, "results", f"regen_three_arms_{DS}.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote results/regen_three_arms_{DS}.json")


if __name__ == "__main__":
    main()