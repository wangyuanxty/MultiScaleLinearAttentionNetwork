"""CALCE SP500: learn per-cycle loss from observed windows; roll only at eval."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
RATED_AH = 1.1
SP = 500
STEPS = 300
RATE_SCALE = 1e-3
HORIZONS = (10, 20, 50, 100, 140, STEPS)


def rate_windows(sequence: np.ndarray, window: int, end: int,
                 horizon: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Use exactly horizon observed cycles for every target, within the prefix."""
    if window < 1 or horizon < 1 or not window + horizon <= end <= len(sequence):
        raise ValueError("prefix must contain a complete window and target horizon")
    prefix = sequence[:end]
    windows = np.lib.stride_tricks.sliding_window_view(prefix, window)[:-horizon]
    drop = (prefix[window - 1:-horizon] - prefix[window + horizon - 1:]) / horizon
    return windows[:, :, None].copy(), np.maximum(drop, 0)


def positive_rate(raw: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    multiplier = F.softplus(scale) if scale is not None else RATE_SCALE
    return multiplier * F.softplus(raw)


def first_crossing(capacity: np.ndarray, threshold: float) -> int | None:
    hits = np.flatnonzero((capacity[:-1] >= threshold) & (capacity[1:] < threshold))
    return int(hits[0]) if hits.size else None


def score(pred: np.ndarray, truth: np.ndarray, threshold: float,
          first_cycle: int = SP + 1) -> dict:
    if pred.shape != truth.shape or not pred.size or not np.isfinite(pred).all():
        raise ValueError("prediction must be finite and aligned to nonempty truth")
    pred_eol = first_crossing(pred, threshold)
    true_eol = first_crossing(truth, threshold)
    ae = None if pred_eol is None or true_eol is None else abs(pred_eol - true_eol)
    return {"mse_ah2": float(np.mean((pred - truth) ** 2)),
            "mae_ah": float(np.mean(np.abs(pred - truth))), "ae": ae,
            "ae_per_step": None if ae is None else ae / len(pred),
            "true_eol_cycle": None if true_eol is None else first_cycle + true_eol,
            "pred_eol_cycle": None if pred_eol is None else first_cycle + pred_eol}


def fade_rate(model: nn.Module, window: torch.Tensor, initial: torch.Tensor,
              scale: torch.Tensor | None = None,
              pass_state: bool = False) -> torch.Tensor:
    loss_state = (initial.reshape(-1) - window[:, -1, 0]).clamp_min(0)
    raw = (model(window, phys_q=loss_state[:, None])
           if pass_state else model(window))
    return positive_rate(raw.squeeze(-1), scale)


def stage_weights(positions: np.ndarray, bins: int = 10) -> torch.Tensor:
    which = np.minimum((positions * bins).astype(np.int64), bins - 1)
    counts = np.bincount(which, minlength=bins)
    weight = 1.0 / counts[which]
    return torch.as_tensor(weight / weight.sum(), dtype=torch.float32)


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
          initial: torch.Tensor, scale_log: torch.Tensor, pass_state: bool,
          epochs: int, seed: int,
          sample_p: torch.Tensor | None = None) -> None:
    opt = torch.optim.Adam([*model.parameters(), scale_log], lr=1e-3)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n = len(x)
    model.train()
    for ep in range(1, epochs + 1):
        total = torch.zeros((), device=x.device)
        order = (torch.multinomial(sample_p.to(x.device), n, replacement=True,
                                   generator=gen)
                 if sample_p is not None
                 else torch.randperm(n, device=x.device, generator=gen))
        for idx in order.split(64):
            rate = fade_rate(model, x[idx], initial[idx], F.softplus(scale_log),
                             pass_state)
            loss = (rate - y[idx]).abs().mean() / RATE_SCALE
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        if ep == 1 or ep % 10 == 0:
            print(f"epoch {ep:3d}: rate MAE "
                  f"{total.item() / n * RATE_SCALE * RATED_AH:.7f} Ah/cycle  "
                  f"scale {float(F.softplus(scale_log).detach()) * RATED_AH:.7f} Ah",
                  flush=True)


@torch.no_grad()
def rollout(model: nn.Module, prefix: torch.Tensor, window: int,
            scale: torch.Tensor, pass_state: bool, steps: int) -> np.ndarray:
    model.eval()
    x = prefix[-window:].view(1, window, 1)
    initial = prefix[:1]
    pred = []
    for _ in range(steps):
        next_cap = x[:, -1, 0] - fade_rate(model, x, initial, scale, pass_state)
        pred.append(next_cap)
        x = torch.cat((x[:, 1:], next_cap.reshape(1, 1, 1)), dim=1)
    return torch.cat(pred).cpu().numpy().astype(np.float64) * RATED_AH


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True,
                        choices=("direct", "loss-query", "head", "head-query"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("--seed and --epochs must be positive")
    name = f"calce_direct_fade_sp500_{args.variant}_seed{args.seed}"
    out = ROOT / "src" / "results" / f"{name}.json"
    ckpt = ROOT / "checkpoints" / "phys_direct_rate" / "calce" / f"{name}.pt"
    if out.exists() or ckpt.exists():
        parser.error("output already exists; refusing to overwrite")
    caps, train_cells, test_cell, window, sps, threshold = load_series("calce")
    if SP not in sps or window != 64 or len(caps[test_cell]) < SP + STEPS:
        raise ValueError("CALCE data does not match the SP500 diagnostic protocol")
    samples, targets, initial, positions = [], [], [], []
    for cell in (*train_cells, test_cell):
        seq = np.asarray(caps[cell], dtype=np.float32) / RATED_AH
        end = SP if cell == test_cell else len(seq)
        x, y = rate_windows(seq, window, end)
        samples.append(x)
        targets.append(y)
        initial.append(np.full(len(y), seq[0], dtype=np.float32))
        ends = np.arange(window - 1, end - 10, dtype=np.float64)
        positions.append(ends / max(len(seq) - 1, 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt, yt, q0 = (torch.as_tensor(np.concatenate(blocks), device=device)
                  for blocks in (samples, targets, initial))
    pos = np.concatenate(positions)
    head = args.variant in ("head", "head-query")
    query = args.variant in ("loss-query", "head-query")
    pass_state = args.variant != "direct"
    torch.manual_seed(args.seed)
    # Identical shared initialization where possible; extra zero-init query maps
    # must not shift the common weights.
    model_opts = dict(multiscale=True, stage_query=True, input_dim=1,
                      window_size=window, output_len=1, readout="last",
                      phys_head_state=head)
    model = build_gdn_model(**model_opts, phys_query=query)
    if query:
        with torch.random.fork_rng(devices=[]):
            base = build_gdn_model(**model_opts)
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        if not missing or any(not key.endswith(".W_r.weight") for key in missing) or unexpected:
            raise RuntimeError("unexpected differences in the query model state")
    model = model.to(device)
    scale_log = nn.Parameter(torch.tensor(
        math.log(math.expm1(RATE_SCALE)), device=device))
    sample_p = (stage_weights(pos) if args.variant in ("head", "head-query")
                else None)
    print(f"CALCE {test_cell} {args.variant} seed {args.seed}: {len(yt)} windows, "
          f"W={window}, balanced={sample_p is not None}, {device}", flush=True)
    train(model, xt, yt, q0, scale_log, pass_state, args.epochs, args.seed,
          sample_p)
    scale = F.softplus(scale_log).detach()
    prefix = torch.as_tensor(caps[test_cell][:SP] / RATED_AH, device=device,
                             dtype=xt.dtype)
    pred = rollout(model, prefix, window, scale, pass_state, STEPS)
    truth = np.asarray(caps[test_cell][SP:SP + STEPS], dtype=np.float64)
    horizons = {str(h): score(pred[:h], truth[:h], threshold) for h in HORIZONS}
    metadata = {"dataset": "calce", "test_cell": test_cell, "variant": args.variant,
                "seed": args.seed, "epochs": args.epochs, "sp": SP,
                "first_cycle": SP + 1, "window": window, "label_horizon": 10,
                "rated_ah": RATED_AH, "eol_ah": threshold,
                "phys_head_state": head, "phys_query": query,
                "balanced_sampling": sample_p is not None,
                "rate_scale_ah": float(scale * RATED_AH)}
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({**metadata, "state_dict": model.state_dict(),
                    "scale_log": scale_log.detach().cpu()}, file)
    with out.open("x", encoding="utf-8") as file:
        json.dump({**metadata, "horizons": horizons, "pred_ah": pred.tolist(),
                   "truth_ah": truth.tolist()}, file, indent=2, allow_nan=False)
    print(json.dumps(horizons, indent=2), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()