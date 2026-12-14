"""CALCE SP500: isolate whether allowing signed capacity changes aids rollout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_calce_direct_fade import HORIZONS, RATED_AH, RATE_SCALE, ROOT, SP, STEPS, score


def windows(cap: np.ndarray, width: int, horizon: int = 10) -> tuple[np.ndarray, np.ndarray]:
    if width < 1 or horizon < 1 or len(cap) < width + horizon:
        raise ValueError("insufficient capacity history for full labels")
    x = np.lib.stride_tricks.sliding_window_view(cap, width)[:-horizon]
    y = (cap[width - 1:-horizon] - cap[width + horizon - 1:]) / horizon
    return x[:, :, None].copy(), y


def step_drop(raw: torch.Tensor, signed: bool) -> torch.Tensor:
    return RATE_SCALE * (raw if signed else F.softplus(raw))


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, signed: bool,
          epochs: int, seed: int) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    target = y if signed else y.clamp_min(0)
    model.train()
    for epoch in range(1, epochs + 1):
        total = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(x), generator=generator, device=x.device).split(64):
            drop = step_drop(model(x[idx]).squeeze(-1), signed)
            loss = F.l1_loss(drop, target[idx]) / RATE_SCALE
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch}: label MAE {total.item() / len(x) * RATE_SCALE * RATED_AH:.7f} Ah/cycle", flush=True)


@torch.inference_mode()
def rollout(model: nn.Module, prefix: torch.Tensor, width: int,
            signed: bool, steps: int) -> np.ndarray:
    model.eval()
    x = prefix[-width:].reshape(1, width, 1)
    result = []
    for _ in range(steps):
        nxt = x[:, -1, 0] - step_drop(model(x).squeeze(-1), signed)
        result.append(nxt)
        x = torch.cat((x[:, 1:], nxt.reshape(1, 1, 1)), dim=1)
    return torch.cat(result).cpu().numpy().astype(np.float64) * RATED_AH


def save(path: Path, record: dict, *, checkpoint: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint:
        with path.open("xb") as file:
            torch.save(record, file)
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2, allow_nan=False)


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("signed", "nonnegative"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("seed and epochs must be positive")
    tag = f"calce_sp500_signed_probe_{args.variant}_seed{args.seed}_ep{args.epochs}"
    ckpt = ROOT / "checkpoints" / "signed_capacity_probe" / f"{tag}.pt"
    out = ROOT / "src" / "results" / f"{tag}.json"
    if ckpt.exists() or out.exists():
        parser.error("refusing to overwrite existing output")
    caps, cells, test_cell, width, sps, threshold = load_series("calce")
    if SP not in sps or width != 64 or len(caps[test_cell]) < SP + STEPS:
        raise ValueError("CALCE data does not match the SP500 protocol")
    series = {c: np.asarray(caps[c], dtype=np.float32) / RATED_AH for c in (*cells, test_cell)}
    blocks = [windows(series[c] if c != test_cell else series[c][:SP], width)
              for c in (*cells, test_cell)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = (torch.as_tensor(np.concatenate(parts), device=device) for parts in zip(*blocks))
    torch.manual_seed(args.seed)
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=width, output_len=1, readout="last").to(device)
    signed = args.variant == "signed"
    print(f"{test_cell} SP{SP} {args.variant}: {len(y)} windows, W={width}, {device}", flush=True)
    train(model, x, y, signed, args.epochs, args.seed)
    pred = rollout(model, torch.as_tensor(series[test_cell][:SP], device=device), width,
                   signed, STEPS)
    truth = np.asarray(caps[test_cell][SP:SP + STEPS], dtype=np.float64)
    horizons = {str(h): score(pred[:h], truth[:h], threshold) for h in HORIZONS}
    moves = np.diff(np.r_[float(caps[test_cell][SP - 1]), pred])
    meta = dict(dataset="calce", test_cell=test_cell, sp=SP, first_cycle=SP+1,
                window=width, label_horizon=10, variant=args.variant, seed=args.seed,
                epochs=args.epochs, rated_ah=RATED_AH, eol_ah=threshold)
    save(ckpt, {**meta, "state_dict": model.state_dict()}, checkpoint=True)
    save(out, {**meta, "horizons": horizons, "pred_ah": pred.tolist(), "truth_ah": truth.tolist(),
               "pred_rise_steps": int((moves > 0).sum()),
               "pred_total_rise_ah": float(np.maximum(moves, 0).sum()),
               "pred_total_fall_ah": float(np.maximum(-moves, 0).sum())})
    print(json.dumps({h: horizons[h] for h in ("140", "300")}, indent=2), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
