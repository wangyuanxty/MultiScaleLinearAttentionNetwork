"""CALCE SP500: current-loss trend carried by the law, with a bounded residual."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_calce_direct_fade import HORIZONS, score

ROOT = Path(__file__).resolve().parents[1]
SP = 500
STEPS = 300
WIDTH = 64
EPOCHS = 100
BATCH = 64
EPS = 1e-6
K_TAIL_WEIGHT = 1.0
RESIDUAL_WEIGHT = 1.0
Z_CLIP = 5.0


def law_step(loss: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return loss * (1.0 + k)


def decode(z: torch.Tensor, std: torch.Tensor, q0: torch.Tensor,
           loss: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return q0 - law_step(loss, k) + std * z


class SlowStateModel(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.k_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.0019))))
        self.link = nn.Linear(1, base.cross_stage[0].W_q.out_features, bias=False)
        nn.init.zeros_(self.link.weight)

    def forward(self, window: torch.Tensor, loss: torch.Tensor,
                use_link: bool = True) -> torch.Tensor:
        hook = None
        if use_link:
            scaled = (loss * 10.0).unsqueeze(-1)
            hook = self.base.cross_stage[0].W_q.register_forward_hook(
                lambda _m, _i, out: out + self.link(scaled))
        try:
            return self.base(window).squeeze(-1)
        finally:
            if hook is not None:
                hook.remove()


def make_examples(caps: dict, cells: tuple, test: str, sp: int,
                  lo: float, unit: float, width: int = WIDTH):
    xs, losses, stds, nexts, q0s = [], [], [], [], []
    for cell in (*cells, test):
        seq = (np.asarray(caps[cell], dtype=np.float64) - lo) / unit
        end = sp if cell == test else len(seq)
        q0 = float(seq[0])
        for t in range(width - 1, end - 1):
            window = seq[t - width + 1:t + 1]
            xs.append(window[:, None])
            losses.append(max(q0 - float(seq[t]), 0.0))  # current loss, not the min
            stds.append(float(window.std(ddof=1)) + EPS)
            nexts.append(float(seq[t + 1]))
            q0s.append(q0)
    return tuple(np.asarray(v, dtype=np.float32) for v in
                 (xs, losses, stds, nexts, q0s))


def k_tail(caps: dict, cells: tuple, lo: float, unit: float):
    anchors, ends, steps = [], [], []
    for cell in cells:
        seq = (np.asarray(caps[cell], dtype=np.float64) - lo) / unit
        a, e = int(len(seq) * 0.5), int(len(seq) * 0.9)
        anchors.append(max(seq[0] - seq[a], 0.0))
        ends.append(max(seq[0] - seq[e], 0.0))
        steps.append(e - a)
    return (torch.tensor(anchors, dtype=torch.float32),
            torch.tensor(ends, dtype=torch.float32),
            torch.tensor(steps, dtype=torch.float32))


def residual_target(loss: torch.Tensor, std: torch.Tensor, target: torch.Tensor,
                    q0: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    trend = q0 - law_step(loss, k.detach())
    return target - trend


def train(model: SlowStateModel, data: tuple[torch.Tensor, ...],
          tail: tuple[torch.Tensor, ...], epochs: int, seed: int) -> None:
    x, loss, std, target, q0 = data
    anchor, tail_end, tail_steps = tail
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n = len(x)
    model.train()
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(3, device=x.device)
        for idx in torch.randperm(n, generator=gen, device=x.device).split(BATCH):
            k = F.softplus(model.k_raw)
            z = model(x[idx], loss[idx])
            residual = residual_target(loss[idx], std[idx], target[idx], q0[idx], k)
            z_target = (residual / std[idx]).clamp(-Z_CLIP, Z_CLIP)
            main = (z - z_target).abs().mean()
            k_loss = (anchor * (1.0 + k) ** tail_steps - tail_end).abs().mean() * 100.0
            predicted = std[idx] * z
            bias = (predicted.mean() - residual.mean()).abs() * 100.0
            total = main + K_TAIL_WEIGHT * k_loss + RESIDUAL_WEIGHT * bias
            opt.zero_grad()
            total.backward()
            opt.step()
            totals += torch.stack((main.detach(), k_loss.detach(), bias.detach())) * len(idx)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch:3d}/{epochs}: z MAE {float(totals[0] / n):.5f} "
                  f"k loss {float(totals[1] / n):.5f} residual bias "
                  f"{float(totals[2] / n):.5f} k "
                  f"{float(F.softplus(model.k_raw).detach()):.6f}", flush=True)


def residual_cap(data: tuple[torch.Tensor, ...], k: torch.Tensor) -> float:
    x, loss, std, target, q0 = data
    with torch.no_grad():
        r = residual_target(loss, std, target, q0, k)
        return float(torch.quantile(r.abs(), 0.995))


@torch.no_grad()
def evaluate(model: SlowStateModel, caps: dict, test: str, lo: float,
             unit: float, sp: int, threshold: float, cap: float,
             width: int = WIDTH, steps: int = STEPS) -> dict:
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    k = F.softplus(model.k_raw)
    device = next(model.parameters()).device
    q0 = torch.tensor([float(seq[0])], device=device)
    loss = torch.tensor([float(seq[0] - seq[sp - 1])], device=device)
    hist = list(seq[sp - width:sp])
    pred, residuals = [], []
    nonfinite = clipped = 0
    for step in range(steps):
        window = torch.tensor(np.asarray(hist[-width:])[:, None],
                              dtype=torch.float32, device=device)[None]
        std = window[:, :, 0].std(1) + EPS
        z = model(window, loss).clamp(-Z_CLIP, Z_CLIP)
        residual = float((std * z).item())
        if not np.isfinite(residual):
            nonfinite = step + 1
            break
        clipped += int(abs(residual) > cap)
        residual = float(np.clip(residual, -cap, cap))
        next_cap = float((q0 - law_step(loss, k) + residual).item())
        if not np.isfinite(next_cap):
            nonfinite = step + 1
            break
        next_cap = min(max(next_cap, 0.0), float(q0.item()))
        pred.append(next_cap)
        residuals.append(residual)
        hist.append(next_cap)
        loss = law_step(loss, k)  # the law carries the state, not the prediction
    pred_ah = np.asarray(pred, dtype=np.float64) * unit + lo
    truth = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
    usable = min(len(pred_ah), len(truth))
    horizons = {str(h): score(pred_ah[:h], truth[:h], threshold)
                for h in HORIZONS if h <= usable}
    if usable and str(usable) not in horizons:
        horizons[str(usable)] = score(pred_ah[:usable], truth[:usable], threshold)
    return {"k": float(k), "pred_ah": pred_ah.tolist(), "horizons": horizons,
            "residual_mean_ah": float(np.mean(residuals) * unit) if residuals else None,
            "residual_max_ah": float(np.max(np.abs(residuals)) * unit) if residuals else None,
            "residual_cap_ah": float(cap * unit),
            "final_pred": float(pred_ah[-1]) if usable else None,
            "final_truth": float(truth[-1]) if usable else None,
            "steps_completed": usable, "nonfinite_step": nonfinite or None,
            "clipped_steps": clipped}


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("seed and epochs must be positive")
    tag = f"calce_slow_state_sp500_seed{args.seed}_ep{args.epochs}_v3"
    out = ROOT / "src" / "results" / f"{tag}.json"
    ckpt = ROOT / "checkpoints" / "slow_state" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        parser.error("refusing to overwrite outputs")
    caps, cells, test, width, sps, threshold = load_series("calce")
    if width != WIDTH or SP not in sps or len(caps[test]) < SP + STEPS:
        raise ValueError("CALCE data does not match the SP500 protocol")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=WIDTH, output_len=1, readout="last").to(device)
    model = SlowStateModel(base).to(device)
    data = make_examples(caps, cells, test, SP, lo, unit)
    data = tuple(torch.as_tensor(v, dtype=torch.float32, device=device) for v in data)
    tail = tuple(t.to(device) for t in k_tail(caps, cells, lo, unit))
    print(f"{test} SP{SP}: {len(data[0])} windows; {device}; "
          f"current-loss trend carried by k, bounded residual", flush=True)
    train(model, data, tail, args.epochs, args.seed)
    k = F.softplus(model.k_raw).detach()
    cap = residual_cap(data, k)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({"state_dict": model.state_dict(), "sp": SP, "seed": args.seed,
                    "lo": lo, "hi": hi, "residual_cap": cap}, file)
    result = evaluate(model, caps, test, lo, unit, SP, threshold, cap)
    print(json.dumps({k2: v for k2, v in result.items() if k2 != "pred_ah"},
                     indent=2), flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump({"sp": SP, "seed": args.seed, "epochs": args.epochs,
                   "test_cell": test, "lo": lo, "hi": hi, "window": WIDTH,
                   "residual_cap": cap, "models": {"slow_state": result}},
                  file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()