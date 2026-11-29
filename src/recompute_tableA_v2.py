"""Two-convention Table A recompute on the current loader, into a new file.

The 2026-09-17 file predates the PANASONIC SP400 loader switch, and its
CALCE SP300 / GOTION SP450 rows no longer reproduce the table under the old
convention, so the checkpoints behind those rows have changed since.  This
re-runs the whole matrix (all six datasets, three SPs, ten seeds) and writes
results/tableA_two_conventions_v2.json; the original file is untouched.

Usage: cd src && python recompute_tableA_v2.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import recompute_tableA as R          # noqa: E402

if __name__ == "__main__":
    R.OUT = "results/tableA_two_conventions_v2.json"
    R.main()