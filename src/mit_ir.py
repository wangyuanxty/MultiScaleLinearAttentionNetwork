"""MIT loader matching the CALCE one used by train_query_ir_3arm.

Same convention as nasa_ir: the single impedance channel (IR) is placed at
column 3 so the training code's inherited IR_IDX reads it unchanged.

The split is the repository's official one: MIT_TRAIN_CELLS (8) for training
and batch2_cell5 as the test cell, window 64, starting points 200/300/400.
"""

import numpy as np
import torch

from load_datasets import load_mit_stanford_multivar, MIT_TRAIN_CELLS, MIT_TEST_CELLS
from make_figures import load_series

EPS = 1e-8
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IR_IDX = 3


def load_data():
    caps, train_cells, test_cell, W, sps, eol_ah = load_series("mit")
    _, feats_all, _ = load_mit_stanford_multivar()
    feats = {}
    for c in caps:
        n = len(caps[c])
        f = np.zeros((n, 4), dtype=np.float32)
        ir = np.asarray(feats_all[c][:, 0]).flatten()[:n]
        f[:len(ir), IR_IDX] = ir
        feats[c] = f
    tr_c = np.concatenate([caps[c] for c in train_cells])
    tr_i = np.concatenate([feats[c][:, IR_IDX] for c in train_cells])
    return (caps, feats, train_cells, test_cell, W, sps, eol_ah,
            float(tr_c.min()), float(tr_c.max()),
            float(tr_i.min()), float(tr_i.max()))