"""v7c: multiplicative loss law plus a positive constant-rate increment."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                       # noqa: E402
from make_figures import load_series                        # noqa: E402
from train_calce_direct_fade import score                   # noqa: E402
from train_calce_slow_state import EPS, ROOT, make_examples  # noqa: E402
from train_state_rate_v5 import relative_tail               # noqa: E402

HORIZONS = (10, 20, 50, 140, 300)
BATCH = 64
DK_SCALE = 1.5
C_INIT = 1e-5
TREND_H = 20
TREND_STARTS = 4
EOL_STARTS = 2
EOL_MAX = 60
TREND_WEIGHT = 0.15
EOL_WEIGHT = 0.15
RESIDUAL_WEIGHT = 1.0
Z_CLIP = 5.0


class FloorRateModel(nn.Module):
    """Backbone, a damage-proportional rate, and a constant-rate increment."""

    def __init__(self, base: nn.Module, dk_scale: float = DK_SCALE) -> None:
        super().__init__()
        self.base = base
        self.dk_scale = float(dk_scale)
        self.k_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.0019))))
        self.link = nn.Linear(1, base.cross_stage[0].W_q.out_features, bias=False)
        nn.init.zeros_(self.link.weight)
        hidden = base.head_cap[0].in_features
        self.dk = nn.Linear(hidden + 1, 1)
        nn.init.zeros_(self.dk.weight)
        nn.init.zeros_(self.dk.bias)
        self.cf = nn.Linear(hidden + 1, 1)
        nn.init.zeros_(self.cf.weight)
        with torch.no_grad():
            self.cf.bias.fill_(math.log(math.expm1(C_INIT)))
        self._held: list[torch.Tensor] = []
        base.head_cap[0].register_forward_pre_hook(
            lambda _m, args: self._held.append(args[0]))

    def forward(self, window: torch.Tensor, loss: torch.Tensor,
                use_link: bool = True, return_extra: bool = False):
        hook = None
        if use_link:
            scaled = (loss * 10.0).unsqueeze(-1)
            hook = self.base.cross_stage[0].W_q.register_forward_hook(
                lambda _m, _i, out: out + self.link(scaled))
        try:
            z = self.base(window).squeeze(-1)
        finally:
            if hook is not None:
                hook.remove()
        hidden = self._held.pop()
        state = torch.log1p(loss.clamp_min(0.0) * 10.0).unsqueeze(-1)
        feat = torch.cat([hidden, state], dim=-1)
        delta = self.dk_scale * (F.softplus(self.dk(feat).squeeze(-1))
                                 - 0.6931471805599453)
        floor = F.softplus(self.cf(feat).squeeze(-1))
        if return_extra:
            return z, delta, floor
        return z


def law_floor(loss: torch.Tensor, k: torch.Tensor, delta: torch.Tensor,
              floor: torch.Tensor) -> torch.Tensor:
    return loss * (1.0 + k * torch.exp(delta)) + floor


def residual_target(loss: torch.Tensor, target: torch.Tensor,
                    q0: torch.Tensor, k: torch.Tensor,
                    floor: torch.Tensor) -> torch.Tensor:
    base = loss * (1.0 + k.detach()) + floor.detach()
    return target - (q0 - base)


def train(model: FloorRateModel, data: tuple[torch.Tensor, ...],
          tail: tuple[torch.Tensor, ...], eol_data, epochs: int,
          seed: int) -> None:
    x, loss, std, target, q0, cid = data
    anchor, tail_end, tail_steps = tail
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n = len(x)
    eidx, etgt, esteps = eol_data
    model.train()
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(4, device=x.device)
        for idx in torch.randperm(n, generator=gen, device=x.device).split(BATCH):
            k = F.softplus(model.k_raw)
            z, _, floor = model(x[idx], loss[idx], return_extra=True)
            residual = residual_target(loss[idx], target[idx], q0[idx], k,
                                       floor)
            z_target = (residual / std[idx]).clamp(-Z_CLIP, Z_CLIP)
            main = (z - z_target).abs().mean()
            k_loss = (anchor * (1.0 + k) ** tail_steps - tail_end).abs()
            k_loss = (k_loss / tail_end).mean() * 100.0
            bias = (std[idx] * z).mean().sub(residual.mean()).abs() * 100.0

            start = idx[torch.randperm(len(idx), generator=gen,
                                       device=x.device)[:TREND_STARTS]]
            start = start[start + TREND_H < len(x)]
            start = start[cid[start] == cid[start + TREND_H]]
            trend = torch.zeros((), device=x.device)
            if len(start):
                hs = torch.arange(1, TREND_H + 1, device=x.device)
                pos = start[:, None] + hs[None, :] - 1
                _, delta, flo = model(x[pos].reshape(-1, *x.shape[1:]),
                                      loss[pos].reshape(-1),
                                      return_extra=True)
                delta = delta.view(len(start), TREND_H)
                flo = flo.view(len(start), TREND_H)
                state = loss[start]
                for h in range(TREND_H):
                    state = law_floor(state, k, delta[:, h], flo[:, h])
                trend = (state - loss[start + TREND_H]).abs().mean() * 100.0

            eol = torch.zeros((), device=x.device)
            if len(eidx):
                which = torch.randint(len(eidx), (EOL_STARTS,), generator=gen,
                                      device=x.device)
                sel, e_steps, e_target = eidx[which], esteps[which], etgt[which]
                hs = torch.arange(1, EOL_MAX + 1, device=x.device)
                pos = (sel[:, None] + hs[None, :] - 1).clamp_max(len(x) - 1)
                _, delta, flo = model(x[pos].reshape(-1, *x.shape[1:]),
                                      loss[pos].reshape(-1),
                                      return_extra=True)
                delta = delta.view(len(sel), EOL_MAX)
                flo = flo.view(len(sel), EOL_MAX)
                state = loss[sel]
                for h in range(EOL_MAX):
                    new = law_floor(state, k, delta[:, h], flo[:, h])
                    active = ((h + 1) <= e_steps).float()
                    state = state + active * (new - state)
                eol = (state - e_target).abs().mean() * 100.0

            total = (main + k_loss + RESIDUAL_WEIGHT * bias
                     + TREND_WEIGHT * trend + EOL_WEIGHT * eol)
            opt.zero_grad()
            total.backward()
            opt.step()
            totals += torch.stack((main.detach(), k_loss.detach(),
                                   bias.detach(), trend.detach())) * len(idx)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch:3d}/{epochs}: z MAE {float(totals[0] / n):.5f} "
                  f"k loss {float(totals[1] / n):.5f} bias "
                  f"{float(totals[2] / n):.5f} trend {float(totals[3] / n):.5f} "
                  f"k {float(F.softplus(model.k_raw).detach()):.6f} "
                  f"c {float(floor.detach().mean()):.6f}", flush=True)


@torch.no_grad()
def evaluate(model: FloorRateModel, caps: dict, test: str, lo: float,
             unit: float, sp: int, threshold: float, cap: float,
             width: int, steps: int) -> dict:
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    k = F.softplus(model.k_raw)
    device = next(model.parameters()).device
    q0 = torch.tensor([float(seq[0])], device=device)
    state = torch.tensor([float(seq[0] - seq[sp - 1])], device=device)
    hist = list(seq[sp - width:sp])
    pred, deltas, floors = [], [], []
    nonfinite = clipped = 0
    for step in range(steps):
        window = torch.tensor(np.asarray(hist[-width:])[:, None],
                              dtype=torch.float32, device=device)[None]
        std = window[:, :, 0].std(1) + EPS
        z, delta, floor = model(window, state, return_extra=True)
        z = z.clamp(-Z_CLIP, Z_CLIP)
        nxt_law = law_floor(state, k, delta, floor)
        residual = float((std * z).item())
        if not np.isfinite(residual):
            nonfinite = step + 1
            break
        clipped += int(abs(residual) > cap)
        residual = float(np.clip(residual, -cap, cap))
        next_cap = float((q0 - nxt_law + residual).item())
        if not np.isfinite(next_cap):
            nonfinite = step + 1
            break
        next_cap = min(max(next_cap, 0.0), float(q0.item()))
        pred.append(next_cap)
        deltas.append(float(delta.item()))
        floors.append(float(floor.item()))
        hist.append(next_cap)
        state = nxt_law
    pred_ah = np.asarray(pred, dtype=np.float64) * unit + lo
    truth = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
    usable = min(len(pred_ah), len(truth))
    hs = [h for h in HORIZONS if h <= usable]
    if usable and usable not in hs:
        hs.append(usable)
    horizons = {str(h): score(pred_ah[:h], truth[:h], threshold,
                             first_cycle=sp + 1) for h in hs}
    return {"k": float(k), "pred_ah": pred_ah.tolist(), "horizons": horizons,
            "delta_mean": float(np.mean(deltas)) if deltas else None,
            "delta_max": float(np.max(deltas)) if deltas else None,
            "floor_mean": float(np.mean(floors)) if floors else None,
            "floor_max": float(np.max(floors)) if floors else None,
            "final_pred": float(pred_ah[-1]) if usable else None,
            "final_truth": float(truth[-1]) if usable else None,
            "steps_completed": usable, "nonfinite_step": nonfinite or None,
            "clipped_steps": clipped}


@torch.no_grad()
def residual_cap(data: tuple[torch.Tensor, ...], model: FloorRateModel) -> float:
    x, loss, std, target, q0, cid = data
    rows = torch.nonzero(cid < int(cid.max()), as_tuple=False).squeeze(1)
    k = F.softplus(model.k_raw)
    parts = []
    for idx in rows.split(256):
        _, _, floor = model(x[idx], loss[idx], return_extra=True)
        r = residual_target(loss[idx], target[idx], q0[idx], k, floor)
        parts.append(r.abs())
    return float(torch.quantile(torch.cat(parts), 0.995))


def main() -> None:
    global TREND_STARTS, EOL_STARTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="mit",
                        choices=("calce", "nasa", "panasonic", "tju",
                                 "gotion", "mit"))
    parser.add_argument("--sp", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--trend-starts", type=int, default=TREND_STARTS)
    parser.add_argument("--eol-starts", type=int, default=EOL_STARTS)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("seed and epochs must be positive")
    TREND_STARTS, EOL_STARTS = args.trend_starts, args.eol_starts
    caps, cells, test, width, sps, threshold = load_series(args.dataset)
    sp = args.sp if args.sp is not None else min(sps)
    if sp not in sps:
        parser.error(f"SP {sp} not in {sps}")
    steps = len(caps[test]) - sp
    tag = (f"{args.dataset}_floor_sp{sp}_seed{args.seed}_ep{args.epochs}_v7c"
           f"_t{TREND_STARTS}_e{EOL_STARTS}")
    out = ROOT / "src" / "results" / f"{tag}.json"
    ckpt = ROOT / "checkpoints" / "state_rate_floor" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        parser.error("refusing to overwrite outputs")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    model = FloorRateModel(base).to(device)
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
        for t in range(max(width - 1, eol_t - EOL_MAX), eol_t):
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
    cap = residual_cap(data, model)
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
                   "residual_cap": cap, "truth_ah":
                   [float(v) for v in caps[test][sp:sp + steps]],
                   "models": {"floor": result}},
                  file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()