"""Run the SP500-style slow-state law on any dataset at its largest SP."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                       # noqa: E402
from make_figures import load_series                        # noqa: E402
from train_calce_slow_state import (                        # noqa: E402
    EPS, ROOT, make_examples, residual_cap,
)
from train_state_rate_v5 import (                           # noqa: E402
    StateRateModel, evaluate, relative_tail, train,
)
import train_state_rate_v5 as tv5                            # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=("calce", "nasa", "panasonic", "tju",
                                 "gotion", "mit"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sp", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--trend-starts", type=int, default=None)
    parser.add_argument("--eol-starts", type=int, default=None)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("seed and epochs must be positive")
    caps, cells, test, width, sps, threshold = load_series(args.dataset)
    sp = args.sp if args.sp is not None else max(sps)
    if sp not in sps:
        parser.error(f"SP {sp} not in {sps}")
    steps = len(caps[test]) - sp
    if args.batch is not None:
        tv5.BATCH = args.batch
    if args.trend_starts is not None:
        tv5.TREND_STARTS = args.trend_starts
    if args.eol_starts is not None:
        tv5.EOL_STARTS = args.eol_starts
    tag = f"{args.dataset}_state_rate_sp{sp}_seed{args.seed}_ep{args.epochs}_v5"
    if args.batch is not None or args.trend_starts is not None             or args.eol_starts is not None:
        tag += f"_b{args.batch or 64}_t{args.trend_starts or 8}_e{args.eol_starts or 4}"
    out = ROOT / "src" / "results" / f"{tag}.json"
    ckpt = ROOT / "checkpoints" / "state_rate_multi" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        parser.error("refusing to overwrite outputs")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    model = StateRateModel(base).to(device)
    parts = make_examples(caps, cells, test, sp, lo, unit, width)
    cid = []
    for cell_idx, cell in enumerate((*cells, test)):
        end = sp if cell == test else len(caps[cell])
        cid.extend([cell_idx] * (end - width))
    data = tuple(torch.as_tensor(v, dtype=torch.float32, device=device)
                 for v in parts) + (torch.tensor(cid, device=device),)
    tail = tuple(t.to(device) for t in relative_tail(caps, cells, lo, unit))
    th_norm = (threshold - lo) / unit
    counts = []
    for cell in (*cells, test):
        end = sp if cell == test else len(caps[cell])
        counts.append(end - width)
    offs = np.cumsum([0] + counts[:-1])
    eidx, etgt, esteps = [], [], []
    for ci, cell in enumerate(cells):
        seq_c = (np.asarray(caps[cell], dtype=np.float64) - lo) / unit
        q0c = seq_c[0]
        eol_t = next((i for i in range(len(seq_c) - 1)
                      if seq_c[i] >= th_norm > seq_c[i + 1]), None)
        if eol_t is None:
            continue
        for t in range(max(width - 1, eol_t - 60), eol_t):
            idx0 = int(offs[ci]) + (t - (width - 1))
            if 0 <= idx0 < len(data[0]):
                eidx.append(idx0)
                etgt.append(q0c - seq_c[eol_t])
                esteps.append(eol_t - t)
    eol_data = (torch.tensor(eidx, device=device),
                torch.tensor(etgt, dtype=torch.float32, device=device),
                torch.tensor(esteps, device=device))
    print(f"{args.dataset} {test} SP{sp}: {len(data[0])} windows, "
          f"{len(eidx)} EOL starts, {steps} eval steps, {device}", flush=True)
    train(model, data, tail, eol_data, args.epochs, args.seed)
    k = F.softplus(model.k_raw).detach()
    cap = residual_cap(data[:5], k)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({"state_dict": model.state_dict(), "dataset": args.dataset,
                    "sp": sp, "seed": args.seed, "lo": lo, "hi": hi,
                    "residual_cap": cap, "width": width, "steps": steps}, file)
    result = evaluate(model, caps, test, lo, unit, sp, threshold, cap,
                      width, steps)
    print(json.dumps({k2: v for k2, v in result.items() if k2 != "pred_ah"},
                     indent=2), flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump({"dataset": args.dataset, "sp": sp, "steps": steps,
                   "seed": args.seed, "epochs": args.epochs,
                   "test_cell": test, "lo": lo, "hi": hi, "window": width,
                   "residual_cap": cap, "models": {"state_rate": result},
                   "truth_ah": [float(v) for v in caps[test][sp:sp + steps]]},
                  file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()