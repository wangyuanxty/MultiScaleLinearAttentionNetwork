"""NASA/CALCE v6: additive positive loss increment, residual in Ah scale."""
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
from train_calce_slow_state import EPS, ROOT, Z_CLIP, make_examples  # noqa: E402

HORIZONS = (10, 20, 50, 140, 300)
BATCH = 64
TREND_H = 20
TREND_STARTS = 8
TREND_WEIGHT = 0.15
EOL_STARTS = 4
EOL_MAX = 60
EOL_WEIGHT = 0.15
RESIDUAL_WEIGHT = 1.0


class AdditiveStateModel(nn.Module):
    """Monotone loss law plus a residual with a step-sized scale."""

    def __init__(self, base: nn.Module, res_scale: float) -> None:
        super().__init__()
        self.base = base
        self.res_scale = float(res_scale)
        self.link = nn.Linear(1, base.cross_stage[0].W_q.out_features, bias=False)
        nn.init.zeros_(self.link.weight)
        hidden = base.head_cap[0].in_features
        self.step = nn.Linear(hidden + 1, 1)
        nn.init.zeros_(self.step.weight)
        with torch.no_grad():
            self.step.bias.fill_(math.log(math.expm1(0.002)))
        self._held: list[torch.Tensor] = []
        base.head_cap[0].register_forward_pre_hook(
            lambda _m, args: self._held.append(args[0]))

    def forward(self, window: torch.Tensor, loss: torch.Tensor,
                use_link: bool = True, return_delta: bool = False):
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
        raw = self.step(torch.cat([hidden, state], dim=-1)).squeeze(-1)
        increment = F.softplus(raw)
        self.last_delta = increment
        return (z, increment) if return_delta else z


def residual_target(loss: torch.Tensor, target: torch.Tensor,
                    q0: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
    return target - (q0 - (loss + increment.detach()))


@torch.no_grad()
def residual_cap(data: tuple[torch.Tensor, ...],
                 model: AdditiveStateModel) -> float:
    x, loss, std, target, q0, cid = data
    rows = torch.nonzero(cid < int(cid.max()), as_tuple=False).squeeze(1)
    parts = []
    for idx in rows.split(256):
        model(x[idx], loss[idx])
        r = residual_target(loss[idx], target[idx], q0[idx],
                            model.last_delta)
        parts.append(r.abs())
    return float(torch.quantile(torch.cat(parts), 0.995))


def train(model: AdditiveStateModel, data: tuple[torch.Tensor, ...],
          eol_data, epochs: int, seed: int,
          trend_weight: float, eol_weight: float) -> None:
    x, loss, std, target, q0, cid = data
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n = len(x)
    eidx, etgt, esteps = eol_data
    model.train()
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(3, device=x.device)
        for idx in torch.randperm(n, generator=gen, device=x.device).split(BATCH):
            z = model(x[idx], loss[idx])
            residual = residual_target(loss[idx], target[idx], q0[idx],
                                       model.last_delta)
            z_target = (residual / model.res_scale).clamp(-Z_CLIP, Z_CLIP)
            main = (z - z_target).abs().mean()
            bias = (model.res_scale * z).mean().sub(residual.mean()).abs() * 100.0

            start = idx[torch.randperm(len(idx), generator=gen,
                                       device=x.device)[:TREND_STARTS]]
            start = start[start + TREND_H < len(x)]
            start = start[cid[start] == cid[start + TREND_H]]
            trend = torch.zeros((), device=x.device)
            if len(start):
                hs = torch.arange(1, TREND_H + 1, device=x.device)
                pos = start[:, None] + hs[None, :] - 1
                _, incs = model(x[pos].reshape(-1, *x.shape[1:]),
                                loss[pos].reshape(-1), return_delta=True)
                incs = incs.view(len(start), TREND_H)
                state = loss[start]
                for h in range(TREND_H):
                    state = state + incs[:, h]
                trend = (state - loss[start + TREND_H]).abs().mean() * 100.0

            eol = torch.zeros((), device=x.device)
            if len(eidx):
                which = torch.randint(len(eidx), (EOL_STARTS,), generator=gen,
                                      device=x.device)
                sel, e_steps, e_target = eidx[which], esteps[which], etgt[which]
                hs = torch.arange(1, EOL_MAX + 1, device=x.device)
                pos = (sel[:, None] + hs[None, :] - 1).clamp_max(len(x) - 1)
                _, incs = model(x[pos].reshape(-1, *x.shape[1:]),
                                loss[pos].reshape(-1), return_delta=True)
                incs = incs.view(len(sel), EOL_MAX)
                state = loss[sel]
                for h in range(EOL_MAX):
                    new = state + incs[:, h]
                    active = ((h + 1) <= e_steps).float()
                    state = state + active * (new - state)
                eol = (state - e_target).abs().mean() * 100.0

            total = main + RESIDUAL_WEIGHT * bias + TREND_WEIGHT * trend \
                + EOL_WEIGHT * eol
            opt.zero_grad()
            total.backward()
            opt.step()
            totals += torch.stack((main.detach(), trend.detach(),
                                   eol.detach())) * len(idx)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch:3d}/{epochs}: z MAE {float(totals[0] / n):.5f} "
                  f"trend {float(totals[1] / n):.5f} eol "
                  f"{float(totals[2] / n):.5f} inc "
                  f"{float(model.last_delta.mean().detach()):.5f}", flush=True)


@torch.no_grad()
def evaluate(model: AdditiveStateModel, caps: dict, test: str, lo: float,
             unit: float, sp: int, threshold: float, cap: float,
             width: int, steps: int) -> dict:
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    device = next(model.parameters()).device
    q0 = torch.tensor([float(seq[0])], device=device)
    state = torch.tensor([float(seq[0] - seq[sp - 1])], device=device)
    hist = list(seq[sp - width:sp])
    pred, incs = [], []
    nonfinite = clipped = 0
    for step_i in range(steps):
        window = torch.tensor(np.asarray(hist[-width:])[:, None],
                              dtype=torch.float32, device=device)[None]
        z, inc = model(window, state, return_delta=True)
        z = z.clamp(-Z_CLIP, Z_CLIP)
        residual = float((model.res_scale * z).item())
        if not np.isfinite(residual):
            nonfinite = step_i + 1
            break
        clipped += int(abs(residual) > cap)
        residual = float(np.clip(residual, -cap, cap))
        next_cap = float((q0 - (state + inc) + residual).item())
        if not np.isfinite(next_cap):
            nonfinite = step_i + 1
            break
        next_cap = min(max(next_cap, 0.0), float(q0.item()))
        pred.append(next_cap)
        incs.append(float(inc.item()))
        hist.append(next_cap)
        state = state + inc
    pred_ah = np.asarray(pred, dtype=np.float64) * unit + lo
    truth = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
    usable = min(len(pred_ah), len(truth))
    hs = [h for h in HORIZONS if h <= usable]
    if usable and usable not in hs:
        hs.append(usable)
    horizons = {str(h): score(pred_ah[:h], truth[:h], threshold,
                             first_cycle=sp + 1) for h in hs}
    return {"inc_mean": float(np.mean(incs)) if incs else None,
            "inc_min": float(np.min(incs)) if incs else None,
            "inc_max": float(np.max(incs)) if incs else None,
            "pred_ah": pred_ah.tolist(), "horizons": horizons,
            "residual_scale_ah": float(model.res_scale * unit),
            "final_pred": float(pred_ah[-1]) if usable else None,
            "final_truth": float(truth[-1]) if usable else None,
            "steps_completed": usable, "nonfinite_step": nonfinite or None,
            "clipped_steps": clipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="nasa",
                        choices=("calce", "nasa", "panasonic", "tju",
                                 "gotion", "mit"))
    parser.add_argument("--sp", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--trend-starts", type=int, default=None)
    parser.add_argument("--eol-starts", type=int, default=None)
    parser.add_argument("--trend-weight", type=float, default=TREND_WEIGHT)
    parser.add_argument("--eol-weight", type=float, default=EOL_WEIGHT)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("seed and epochs must be positive")
    caps, cells, test, width, sps, threshold = load_series(args.dataset)
    sp = args.sp if args.sp is not None else min(sps)
    if sp not in sps:
        parser.error(f"SP {sp} not in {sps}")
    steps = len(caps[test]) - sp
    TREND_STARTS = args.trend_starts or TREND_STARTS
    EOL_STARTS = args.eol_starts or EOL_STARTS
    globals()["TREND_STARTS"] = TREND_STARTS
    globals()["EOL_STARTS"] = EOL_STARTS
    tag = f"{args.dataset}_additive_sp{sp}_seed{args.seed}_ep{args.epochs}_v6"
    if args.trend_starts is not None or args.eol_starts is not None:
        tag += f"_t{TREND_STARTS}_e{EOL_STARTS}"
    if args.trend_weight != TREND_WEIGHT or args.eol_weight != EOL_WEIGHT:
        tag += f"_tw{args.trend_weight}_ew{args.eol_weight}"
    out = ROOT / "src" / "results" / f"{tag}.json"
    ckpt = ROOT / "checkpoints" / "additive" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        parser.error("refusing to overwrite outputs")
    if len(caps[test]) < sp + steps:
        raise ValueError("data does not match the requested protocol")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    parts = make_examples(caps, cells, test, sp, lo, unit, width)
    x, loss, std, target, q0 = (torch.as_tensor(v, dtype=torch.float32,
                                                device=device) for v in parts)
    cid = []
    for cell_idx, cell in enumerate((*cells, test)):
        end = sp if cell == test else len(caps[cell])
        cid.extend([cell_idx] * (end - width))
    cid = torch.tensor(cid, device=device)
    train_rows = cid < len(cells)
    step_changes = (target[train_rows] - (q0[train_rows] - loss[train_rows])).abs()
    res_scale = float(step_changes.median())
    data = (x, loss, std, target, q0, cid)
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
            if 0 <= idx0 < len(x):
                eidx.append(idx0)
                etgt.append(q0c - seq_c[eol_t])
                esteps.append(eol_t - t)
    eol_data = (torch.tensor(eidx, device=device),
                torch.tensor(etgt, dtype=torch.float32, device=device),
                torch.tensor(esteps, device=device))
    model = AdditiveStateModel(base, res_scale).to(device)
    print(f"{args.dataset} {test} SP{sp}: {len(x)} windows, "
          f"{len(eidx)} EOL starts, residual scale {res_scale * unit:.4f} Ah, "
          f"{device}", flush=True)
    train(model, data, eol_data, args.epochs, args.seed,
          args.trend_weight, args.eol_weight)
    cap = residual_cap(data, model)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({"state_dict": model.state_dict(), "dataset": args.dataset,
                    "sp": sp, "seed": args.seed, "lo": lo, "hi": hi,
                    "res_scale": res_scale, "residual_cap": cap}, file)
    result = evaluate(model, caps, test, lo, unit, sp, threshold, cap,
                      width, steps)
    print(json.dumps({k2: v for k2, v in result.items() if k2 != "pred_ah"},
                     indent=2), flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump({"dataset": args.dataset, "sp": sp, "steps": steps,
                   "seed": args.seed, "epochs": args.epochs,
                   "test_cell": test, "lo": lo, "hi": hi, "window": width,
                   "res_scale": res_scale, "residual_cap": cap,
                   "trend_weight": args.trend_weight,
                   "models": {"additive": result}},
                  file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()