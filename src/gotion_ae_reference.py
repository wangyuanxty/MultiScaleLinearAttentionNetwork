"""GOTION AE under both EOL references and both window-std conventions.

The table's parenthesised AE is measured against cycle 1392 (the reference
the cited sources use) instead of the first crossing at 1371.  With the
first crossing at 1371 and TRUL = crossing - SP, the alternative reference
is TRUL + 21 at every starting point; the predicted crossing is unchanged.

Recompute both conventions from one forward pass per seed, check that the
old convention reproduces the published 18.2/10.7/15.1 and 2.8/10.3/6.1,
then report the unbiased values.  Writes results/gotion_ae_reference.json.

Usage: cd src && python gotion_ae_reference.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from eval_multiseed import true_rul              # noqa: E402
from gdn_model import build_gdn_model             # noqa: E402
from make_figures import load_series              # noqa: E402
from train_per_sp import DEV, EPS                 # noqa: E402

DS = "gotion"
SPS = (450, 600, 750)
SEEDS = range(1, 11)
REF_SHIFT = 1392 - 1371


def main() -> None:
    caps, _tr, test_cell, _W, _sps, eol_ah = load_series(DS)
    caps = {c: np.asarray(caps[c], dtype=np.float32) for c in caps}
    test_cells = [test_cell] if isinstance(test_cell, str) else list(test_cell)
    out = {}
    for sp in SPS:
        rows = {"torch": [], "numpy_biased": []}
        for seed in SEEDS:
            p = os.path.join(HERE, "..", "checkpoints", "per_sp", DS,
                             f"SP{sp}_seed{seed}.pt")
            ck = torch.load(p, map_location=DEV, weights_only=False)
            W, lo, hi = int(ck["W"]), float(ck["lo"]), float(ck["hi"])
            model = build_gdn_model(multiscale=True, stage_query=True,
                                    input_dim=1, window_size=W, output_len=1,
                                    readout="last").to(DEV)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            th = (eol_ah - lo) / (hi - lo + EPS)
            for tc in test_cells:
                seq = (np.asarray(caps[tc], dtype=np.float64) - lo) / (hi - lo + EPS)
                idx = np.arange(sp, len(seq))
                X = np.stack([seq[i - W:i, None] for i in idx]).astype(np.float32)
                wmean = X[:, :, 0].mean(axis=1)
                xt = torch.tensor(X, device=DEV)
                stds = {"torch": xt[:, :, 0].std(dim=1).cpu().numpy(),
                        "numpy_biased": X[:, :, 0].std(axis=1)}
                with torch.no_grad():
                    raw = model(xt).squeeze(-1).cpu().numpy()
                tv = seq[sp:]
                trul = true_rul(tv, th) + 1
                for conv, ws in stds.items():
                    seg = raw * ws + wmean
                    prul = true_rul(seg, th) + 1
                    rows[conv].append({"seed": seed, "cell": tc,
                                       "trul": int(trul), "prul": int(prul),
                                       "ae_raw": abs(trul - prul),
                                       "ae_1392": abs(trul + REF_SHIFT - prul)})
            del model, ck
            torch.cuda.empty_cache()
        summary = {}
        for conv in rows:
            summary[conv] = {k: float(np.mean([r[k] for r in rows[conv]]))
                             for k in ("ae_raw", "ae_1392")}
        out[str(sp)] = {"summary": summary, "rows": rows}
        print(f"SP{sp}: numpy {summary['numpy_biased']['ae_raw']:.2f}/"
              f"{summary['numpy_biased']['ae_1392']:.2f}   torch "
              f"{summary['torch']['ae_raw']:.2f}/"
              f"{summary['torch']['ae_1392']:.2f}   (raw/1392)")
    with open(os.path.join(HERE, "results", "gotion_ae_reference.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote results/gotion_ae_reference.json")


if __name__ == "__main__":
    main()