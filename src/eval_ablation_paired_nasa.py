"""Paired test of NASA cross-scale exchange, same protocol as PANASONIC.

The PANASONIC ablation pairs the main model (multi-scale with the
stage-query exchange) against the capacity-matched arm without the
exchange, per starting point over ten seeds, and also averages each
seed over the three starting points.  The stored ablation JSON only
holds the no-exchange arm, so this script evaluates the main-model
checkpoints with the same evaluator and performs the same tests.

Reads checkpoints and one results JSON; writes nothing.

Usage: cd src && python eval_ablation_paired_nasa.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model          # noqa: E402
from make_figures import load_series           # noqa: E402
from train_per_sp import DEV, eval_sp          # noqa: E402

DS = "nasa"
SPS = (50, 70, 90)
SEEDS = tuple(range(1, 11))
ROOT = os.path.dirname(HERE)


def main_mae(sp: int, caps, test_cells, seeds) -> dict[int, float]:
    out = {}
    for seed in seeds:
        p = os.path.join(ROOT, "checkpoints", "per_sp", DS,
                         f"SP{sp}_seed{seed}.pt")
        if not os.path.exists(p):
            print(f"  missing {p}")
            continue
        ck = torch.load(p, map_location=DEV, weights_only=False)
        model = build_gdn_model(multiscale=True, stage_query=True,
                                input_dim=1, window_size=int(ck["W"]),
                                output_len=1, readout="last").to(DEV)
        model.load_state_dict(ck["state_dict"])
        rows = eval_sp(model, caps, test_cells, ck["lo"], ck["hi"],
                       int(ck["W"]), sp, ck["eol_ah"])
        out[seed] = float(np.mean([r["MAE"] for r in rows]))
        del model
    return out


def main() -> None:
    caps, _cells, test_cell, _W, _sps, _eol = load_series(DS)
    caps = {c: np.asarray(caps[c], dtype=np.float32) for c in caps}
    test_cells = [test_cell] if isinstance(test_cell, str) else list(test_cell)

    arm = json.load(open(os.path.join(HERE, "results",
                                      f"per_sp_ablation_{DS}_multi_wide.json")))
    per_sp = {}
    for sp in SPS:
        mainm = main_mae(sp, caps, test_cells, SEEDS)
        noex = {int(s): float(np.mean([r["MAE"] for r in rows]))
                for s, rows in arm[str(sp)].items()}
        seeds = sorted(set(mainm) & set(noex))
        per_sp[sp] = (np.array([mainm[s] for s in seeds]),
                      np.array([noex[s] for s in seeds]), seeds)
        a, b = per_sp[sp][0], per_sp[sp][1]
        p = wilcoxon(a, b).pvalue
        print(f"SP{sp} n={len(seeds)} main {a.mean():.5f}+/-{a.std(ddof=1):.5f}"
              f"  no-exchange {b.mean():.5f}+/-{b.std(ddof=1):.5f}"
              f"  change {100 * (a.mean() - b.mean()) / b.mean():+.1f}%"
              f"  p={p:.3f}")

    common = [s for s in SEEDS if all(s in per_sp[sp][2] for sp in SPS)]
    main_seed = np.array([np.mean([per_sp[sp][0][per_sp[sp][2].index(s)]
                                   for sp in SPS]) for s in common])
    noex_seed = np.array([np.mean([per_sp[sp][1][per_sp[sp][2].index(s)]
                                   for sp in SPS]) for s in common])
    wins = int(np.sum(main_seed < noex_seed))
    p_sign = binomtest(wins, len(common), 0.5).pvalue
    p_avg = wilcoxon(main_seed, noex_seed).pvalue
    red = 100 * (main_seed.mean() - noex_seed.mean()) / noex_seed.mean()
    print(f"\naveraged per seed over the three SPs: {wins} of {len(common)} wins"
          f" (sign test p={p_sign:.3f}), mean reduction {red:.1f}%"
          f" (Wilcoxon p={p_avg:.3f})")
    pairs = sum(len(per_sp[sp][0]) for sp in SPS)
    pair_wins = sum(int(np.sum(per_sp[sp][0] < per_sp[sp][1])) for sp in SPS)
    print(f"pairs: {pair_wins} of {pairs}")


if __name__ == "__main__":
    main()