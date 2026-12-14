"""NASA loader matching the CALCE one used by train_query_ir_3arm.

The training code reads the IR channel at column 3 (`IR_IDX` inherited from
test_physics_ir_seeds), so the single available impedance channel (`Re`) is
placed at that column and the other columns are left at zero.  Only `Re` is
exposed: `Rct` needs its own study and `T_mean` has no spread across the four
cells (31-33 C), so neither is used here.
"""

import numpy as np
import torch

from load_datasets import load_nasa_cells_multivar
from make_figures import load_series

EPS = 1e-8
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IR_IDX = 3


def load_data():
    caps, train_cells, test_cell, W, sps, eol_ah = load_series("nasa")
    data = load_nasa_cells_multivar()
    feats = {}
    for b in caps:
        n = len(caps[b])
        f = np.zeros((n, 4), dtype=np.float32)
        re = np.asarray(data[b]["Re"]).flatten()[:n]
        f[:len(re), IR_IDX] = re
        feats[b] = f
    tr_c = np.concatenate([caps[c] for c in train_cells])
    tr_i = np.concatenate([feats[c][:, IR_IDX] for c in train_cells])
    return (caps, feats, train_cells, test_cell, W, sps, eol_ah,
            float(tr_c.min()), float(tr_c.max()),
            float(tr_i.min()), float(tr_i.max()))