"""Retrain the no-exchange NASA SP50 seeds 1-2 into a fresh output slot.

The existing multi_wide arm is left untouched: this registers a new config
name, so the checkpoints go to checkpoints/per_sp_abl/nasa/multi_wide_rt/
and the results to results/per_sp_ablation_nasa_multi_wide_rt.json.  Same
architecture and training recipe as the original arm.

Purpose: the SP50 exchange gap is carried by main-model seeds 1 and 2
(0.0133 and 0.0108 against the arm's 0.00945 and 0.00784).  Re-running the
arm's own seeds shows whether those two arm values are reproducible or were
lucky draws.

Usage: cd src && python train_ablation_retrain_sp50.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import train_per_sp_ablation as A                 # noqa: E402
import train_per_sp_ablation_wide as W            # noqa: E402

MODE = "multi_wide_rt"
CFG = {"multiscale": True, "stage_query": False}


def main() -> None:
    W.MODES[MODE] = (CFG, 95, None, None)
    W._TAG["d_model"] = 95
    W._TAG["window"] = None
    W._TAG["head_dim"] = None
    A.build_gdn_model = W._build_with_width
    A.load_series = W._load_with_window
    A.CONFIGS[MODE] = dict(CFG)
    sys.argv = ["train_per_sp_ablation.py", "--dataset", "nasa",
                "--config", MODE, "--seeds", "2", "--sps", "50"]
    A.main()


if __name__ == "__main__":
    main()