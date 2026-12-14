"""CALCE SP500 diagnosis: does observed history improve net-loss forecasts?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
RATED_AH = 1.1
SP = 500
HORIZONS = (40, 80)
SCALE_AH = 0.1
SEED = 1


def examples(cap: np.ndarray, window: int, anchors: np.ndarray) -> tuple:
    if anchors.min() < window - 1 or anchors.max() + max(HORIZONS) >= len(cap):
        raise ValueError("incomplete history or target")
    history = np.lib.stride_tricks.sliding_window_view(cap, window)[anchors - window + 1]
    state = np.maximum(cap[0] - cap[anchors], 0) / RATED_AH
    drop = cap[anchors, None] - cap[anchors[:, None] + np.asarray(HORIZONS)]
    return history[:, :, None] / RATED_AH, state[:, None], drop / SCALE_AH


def fit_predict(train: tuple, evaluation: tuple, window: int, epochs: int,
                use_history: bool, device: torch.device) -> np.ndarray:
    from gdn_model import build_gdn_model

    torch.manual_seed(SEED)
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=window, output_len=len(HORIZONS),
                            readout="last", phys_head_state=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, s, y = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in train)
    xt, st, _ = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in evaluation)
    if not use_history:
        # Preserve the current capacity and all model dimensions; discard history only.
        x = x[:, -1:].expand_as(x).contiguous()
        xt = xt[:, -1:].expand_as(xt).contiguous()
    shuffle = torch.Generator(device=device).manual_seed(SEED)
    model.train()
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x), generator=shuffle, device=device).split(64):
            loss = F.mse_loss(model(x[idx], phys_q=s[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(f"history={use_history} epoch={epoch}/{epochs}", flush=True)
    model.eval()
    with torch.inference_mode():
        return (model(xt, phys_q=st).cpu().numpy() * SCALE_AH * 1000)


def main() -> None:
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    caps, cells, test, window, sps, _ = load_series("calce")
    if args.cell not in cells or test in cells or SP not in sps or args.epochs < 1:
        parser.error("expected a CALCE training cell and a positive epoch count")
    out = ROOT / "src" / "results" / f"calce_history_probe_sp500_{args.cell}_ep{args.epochs}.json"
    if out.exists():
        parser.error(f"refusing to overwrite {out}")
    blocks = []
    for cell in cells:
        seq = np.asarray(caps[cell], dtype=np.float64)
        end = SP if cell == args.cell else len(seq)
        blocks.append(examples(seq[:end], window, np.arange(window - 1, end - max(HORIZONS))))
    train = tuple(np.concatenate(parts, axis=0) for parts in zip(*blocks))
    anchors = np.arange(500, 701, 10)
    evaluation = examples(np.asarray(caps[args.cell], dtype=np.float64), window, anchors - 1)
    truth = evaluation[2] * SCALE_AH * 1000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{args.cell}: {len(train[0])} training windows, {device}", flush=True)
    result = {"cell": args.cell, "seed": SEED, "epochs": args.epochs,
              "train_windows": len(train[0]), "anchor_cycles": anchors.tolist(),
              "horizons": HORIZONS, "truth_mah": truth.tolist(), "models": {}}
    for tag, use_history in (("state_only", False), ("observed_history", True)):
        pred = fit_predict(train, evaluation, window, args.epochs, use_history, device)
        error = pred - truth
        result["models"][tag] = {"pred_mah": pred.tolist(),
                                 "mse_mah2": (error ** 2).mean(0).tolist(),
                                 "bias_mah": error.mean(0).tolist(),
                                 "sp500_error_mah": error[0].tolist()}
        print(tag, {k: v for k, v in result["models"][tag].items() if k != "pred_mah"}, flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
