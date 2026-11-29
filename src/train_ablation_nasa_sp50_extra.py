"""Train extra no-exchange NASA SP50 seeds (default 11-20) into a fresh slot.

Keeps the published multi_wide arm untouched: checkpoints go to
checkpoints/per_sp_abl/nasa/multi_wide_rt/ and results to
results/per_sp_ablation_nasa_multi_wide_rt.json.  Architecture and recipe
match the original arm.

Usage: cd src && python train_ablation_nasa_sp50_extra.py [start] [count]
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
START = int(sys.argv[1]) if len(sys.argv) > 1 else 11
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def main() -> None:
    W.MODES[MODE] = (CFG, 95, None, None)
    W._TAG["d_model"] = 95
    W._TAG["window"] = None
    W._TAG["head_dim"] = None
    A.build_gdn_model = W._build_with_width
    A.load_series = W._load_with_window
    A.CONFIGS[MODE] = dict(CFG)
    sys.argv = ["train_per_sp_ablation.py", "--dataset", "nasa",
                "--config", MODE, "--seeds", str(COUNT),
                "--start-seed", str(START), "--sps", "50"]
    A.main()


if __name__ == "__main__":
    main()