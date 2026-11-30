"""PatchFormer ten-run self-fed rollout on NASA SP50.

The AR evaluator defaults to three runs and points at the batch-30
reproduction, which only has run1-3.  The batch-16 training directory has
ten runs and is the one behind Table 3's ten-seed PF numbers, so this
wrapper redirects the checkpoint root and runs all ten.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_pf_spmax_ar_all as M                          # noqa: E402

_orig = M.R.prepare_cfg


def _patched(ds):
    cfg = _orig(ds)
    if ds == "nasa":
        cfg["out_dir"] = "results_RUL_prediction_sl_30_b16"
    return cfg


if __name__ == "__main__":
    M.R.prepare_cfg = _patched
    sys.argv = ["x", "--dataset", "nasa", "--runs", "10",
                "--out", os.path.join(HERE, "results",
                                      "pf_nasa_sp50_ar_10run.json")]
    M.main()