"""CALCE SP500: let the multi-scale model set the carried fade rate."""
from __future__ import annotations

import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_calce_slow_state import (
    BATCH, EPS, EPOCHS, K_TAIL_WEIGHT, RESIDUAL_WEIGHT, ROOT, SP, STEPS,
    WIDTH, Z_CLIP, SlowStateModel, decode, k_tail, law_step, make_examples,
    residual_cap, residual_target,
)
from train_calce_direct_fade import HORIZONS, score

DK_SCALE = 0.5
TREND_H = 10
TREND_HS = (10, 20, 30)
TREND_BATCH = 16
TREND_WEIGHT = 1.0
RATE_WEIGHT = 0.0
EOL_WEIGHT = 0.0
EOL_MAX = 60
EOL_BATCH = 8


class RateHeadModel(SlowStateModel):
    def __init__(self, base: nn.Module, dk_scale: float = DK_SCALE,
                 delta_mode: str = "tanh") -> None:
        super().__init__(base)
        self.dk_scale = float(dk_scale)
        self.delta_mode = str(delta_mode)
        self.dk = nn.Linear(base.head_cap[0].in_features, 1)
        nn.init.zeros_(self.dk.weight)
        nn.init.zeros_(self.dk.bias)
        self._held: list[torch.Tensor] = []
        base.head_cap[0].register_forward_pre_hook(
            lambda _m, args: self._held.append(args[0]))

    def forward(self, window: torch.Tensor, loss: torch.Tensor,
                use_link: bool = True, return_delta: bool = False):
        z = super().forward(window, loss, use_link)
        hidden = self._held.pop()
        raw = self.dk(hidden).squeeze(-1)
        if self.delta_mode == "softplus_shift":
            delta = self.dk_scale * (F.softplus(raw) - 0.6931471805599453)
        else:
            delta = self.dk_scale * torch.tanh(raw)
        self.last_delta = delta
        return (z, delta) if return_delta else z


def train(model: RateHeadModel, data: tuple[torch.Tensor, ...],
          tail: tuple[torch.Tensor, ...], epochs: int, seed: int,
          trend_hs: tuple[int, ...] = TREND_HS,
          trend_batch: int = TREND_BATCH, rate_weight: float = RATE_WEIGHT,
          eol_weight: float = EOL_WEIGHT, eol_data=None,
          eol_max: int = EOL_MAX, eol_batch: int = EOL_BATCH) -> None:
    x, loss, std, target, q0, cid = data
    anchor, tail_end, tail_steps = tail
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n = len(x)
    max_h = max(trend_hs)
    valid = torch.nonzero(cid[:-max_h] == cid[max_h:]).squeeze(1)
    model.train()
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(4, device=x.device)
        for idx in torch.randperm(n, generator=gen, device=x.device).split(BATCH):
            k = F.softplus(model.k_raw)
            z = model(x[idx], loss[idx])
            residual = residual_target(loss[idx], std[idx], target[idx], q0[idx], k)
            z_target = (residual / std[idx]).clamp(-Z_CLIP, Z_CLIP)
            main = (z - z_target).abs().mean()
            k_loss = (anchor * (1.0 + k) ** tail_steps - tail_end).abs().mean() * 100.0
            bias = (std[idx] * z).mean().sub(residual.mean()).abs() * 100.0
            next_loss = (q0[idx] - target[idx]).clamp_min(0.0)
            growth = next_loss / loss[idx].clamp_min(EPS) - 1.0
            mask = (loss[idx] > EPS) & (growth > 0)
            target_delta = torch.log((growth / k).clamp_min(1e-6)).clamp(
                -model.dk_scale, model.dk_scale)
            rate_loss = ((model.last_delta - target_delta).abs() * mask).sum()
            rate_loss = rate_loss / mask.sum().clamp_min(1.0)
            total = (main + K_TAIL_WEIGHT * k_loss + RESIDUAL_WEIGHT * bias
                     + rate_weight * rate_loss)
            opt.zero_grad()
            total.backward()
            opt.step()
            totals[:3] += torch.stack((main.detach(), k_loss.detach(), bias.detach())) * len(idx)
        sel = valid[torch.randint(len(valid), (trend_batch,), generator=gen,
                                  device=x.device)]
        k = F.softplus(model.k_raw)
        state = loss[sel]
        parts = []
        for h in range(1, max_h + 1):
            _, delta = model(x[sel + h - 1], loss[sel + h - 1], return_delta=True)
            state = law_step(state, k * torch.exp(delta))
            if h in trend_hs:
                parts.append((state - loss[sel + h]).abs())
        trend = torch.stack(parts).mean() * 100.0
        opt.zero_grad()
        (TREND_WEIGHT * trend).backward()
        opt.step()
        totals[3] = trend.detach()
        if eol_weight > 0 and eol_data is not None:
            eidx, etgt, esteps = eol_data
            which = torch.randint(len(eidx), (eol_batch,), generator=gen,
                                  device=x.device)
            sel, e_steps, e_target = eidx[which], esteps[which], etgt[which]
            state = loss[sel]
            k = F.softplus(model.k_raw)
            for h in range(1, eol_max + 1):
                pos = (sel + h - 1).clamp_max(len(x) - 1)
                _, delta = model(x[pos], loss[pos], return_delta=True)
                new = law_step(state, k * torch.exp(delta))
                active = (h <= e_steps).float()
                state = state + active * (new - state)
            eol = (state - e_target).abs().mean() * 100.0
            opt.zero_grad()
            (eol_weight * eol).backward()
            opt.step()
            totals[3] = eol.detach()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"epoch {epoch:3d}/{epochs}: z MAE {float(totals[0] / n):.5f} "
                  f"k loss {float(totals[1] / n):.5f} residual bias "
                  f"{float(totals[2] / n):.5f} trend {float(totals[3]):.5f} k "
                  f"{float(F.softplus(model.k_raw).detach()):.6f}", flush=True)


@torch.no_grad()
def evaluate(model: RateHeadModel, caps: dict, test: str, lo: float,
             unit: float, sp: int, threshold: float, cap: float,
             width: int = WIDTH, steps: int = STEPS) -> dict:
    import numpy as np
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    k = F.softplus(model.k_raw)
    device = next(model.parameters()).device
    q0 = torch.tensor([float(seq[0])], device=device)
    state = torch.tensor([float(seq[0] - seq[sp - 1])], device=device)
    hist = list(seq[sp - width:sp])
    pred, residuals, deltas, rates = [], [], [], []
    nonfinite = clipped = 0
    for step in range(steps):
        window = torch.tensor(np.asarray(hist[-width:])[:, None],
                              dtype=torch.float32, device=device)[None]
        std = window[:, :, 0].std(1) + EPS
        z, delta = model(window, state, return_delta=True)
        z = z.clamp(-Z_CLIP, Z_CLIP)
        rate = k * torch.exp(delta)
        residual = float((std * z).item())
        if not np.isfinite(residual):
            nonfinite = step + 1
            break
        clipped += int(abs(residual) > cap)
        residual = float(np.clip(residual, -cap, cap))
        next_cap = float((q0 - law_step(state, rate) + residual).item())
        if not np.isfinite(next_cap):
            nonfinite = step + 1
            break
        next_cap = min(max(next_cap, 0.0), float(q0.item()))
        pred.append(next_cap)
        residuals.append(residual)
        deltas.append(float(delta.item()))
        rates.append(float(rate.item()))
        hist.append(next_cap)
        state = law_step(state, rate)
    pred_ah = np.asarray(pred, dtype=np.float64) * unit + lo
    truth = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
    usable = min(len(pred_ah), len(truth))
    horizons = {str(h): score(pred_ah[:h], truth[:h], threshold, first_cycle=sp + 1)
                for h in HORIZONS if h <= usable}
    if usable and str(usable) not in horizons:
        horizons[str(usable)] = score(pred_ah[:usable], truth[:usable], threshold, first_cycle=sp + 1)
    return {"k": float(k), "pred_ah": pred_ah.tolist(), "horizons": horizons,
            "residual_mean_ah": float(np.mean(residuals) * unit) if residuals else None,
            "residual_max_ah": float(np.max(np.abs(residuals)) * unit) if residuals else None,
            "residual_cap_ah": float(cap * unit),
            "delta_mean": float(np.mean(deltas)) if deltas else None,
            "delta_max_abs": float(np.max(np.abs(deltas))) if deltas else None,
            "rate_mean": float(np.mean(rates)) if rates else None,
            "final_pred": float(pred_ah[-1]) if usable else None,
            "final_truth": float(truth[-1]) if usable else None,
            "steps_completed": usable, "nonfinite_step": nonfinite or None,
            "clipped_steps": clipped}


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("calce", "nasa"), default="calce")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--sp", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--dk-scale", type=float, default=DK_SCALE)
    parser.add_argument("--delta-mode", choices=("tanh", "softplus_shift"),
                        default="tanh")
    parser.add_argument("--trend-hs", default="10,20,30")
    parser.add_argument("--trend-batch", type=int, default=TREND_BATCH)
    parser.add_argument("--rate-weight", type=float, default=RATE_WEIGHT)
    parser.add_argument("--eol-weight", type=float, default=EOL_WEIGHT)
    parser.add_argument("--eol-max", type=int, default=EOL_MAX)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.seed < 1 or args.epochs < 1:
        parser.error("seed and epochs must be positive")
    defaults = {"calce": (64, 500, 300), "nasa": (30, 90, 78)}
    width = args.width or defaults[args.dataset][0]
    sp = args.sp or defaults[args.dataset][1]
    steps = args.steps or defaults[args.dataset][2]
    tag = f"{args.dataset}_rate_head_sp{sp}_seed{args.seed}_ep{args.epochs}_v4"
    if args.dk_scale != DK_SCALE:
        tag += f"_dk{args.dk_scale}"
    if args.delta_mode != "tanh":
        tag += f"_m{args.delta_mode}"
    trend_hs = tuple(int(v) for v in args.trend_hs.split(",") if v)
    if trend_hs != TREND_HS or args.trend_batch != TREND_BATCH:
        tag += f"_h{'-'.join(map(str, trend_hs))}_b{args.trend_batch}"
    if args.rate_weight != RATE_WEIGHT:
        tag += f"_r{args.rate_weight}"
    if args.eol_weight != EOL_WEIGHT:
        tag += f"_eol{args.eol_weight}"
    out = ROOT / "src" / "results" / f"{tag}.json"
    ckpt = ROOT / "checkpoints" / "rate_head" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        parser.error("refusing to overwrite outputs")
    caps, cells, test, loaded_width, sps, threshold = load_series(args.dataset)
    if width != loaded_width or sp not in sps or len(caps[test]) < sp + steps:
        raise ValueError("data does not match the requested SP/width/horizon")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    model = RateHeadModel(base, args.dk_scale, args.delta_mode).to(device)
    parts = make_examples(caps, cells, test, sp, lo, unit, width)
    cid = []
    for cell_idx, cell in enumerate((*cells, test)):
        end = sp if cell == test else len(caps[cell])
        cid.extend([cell_idx] * (end - width))
    data = tuple(torch.as_tensor(v, dtype=torch.float32, device=device)
                 for v in parts) + (torch.tensor(cid, device=device),)
    tail = tuple(t.to(device) for t in k_tail(caps, cells, lo, unit))
    if args.eol_weight > 0:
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
            for t in range(max(width - 1, eol_t - args.eol_max), eol_t):
                idx0 = int(offs[ci]) + (t - (width - 1))
                if 0 <= idx0 < len(data[0]):
                    eidx.append(idx0)
                    etgt.append(q0c - seq_c[eol_t])
                    esteps.append(eol_t - t)
        eol_data = (torch.tensor(eidx, device=device),
                    torch.tensor(etgt, dtype=torch.float32, device=device),
                    torch.tensor(esteps, device=device))
        print(f"  EOL starts {len(eidx)}", flush=True)
    print(f"{args.dataset} {test} SP{sp}: {len(data[0])} windows; {device}; "
          f"model sets the fade rate",
          flush=True)
    train(model, data, tail, args.epochs, args.seed,
          trend_hs, args.trend_batch, args.rate_weight,
          args.eol_weight, eol_data if args.eol_weight > 0 else None,
          args.eol_max)
    k = F.softplus(model.k_raw).detach()
    cap = residual_cap(data[:5], k)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({"state_dict": model.state_dict(), "dataset": args.dataset,
                    "sp": sp, "seed": args.seed, "lo": lo, "hi": hi,
                    "residual_cap": cap}, file)
    result = evaluate(model, caps, test, lo, unit, sp, threshold, cap, width, steps)
    print(json.dumps({k2: v for k2, v in result.items() if k2 != "pred_ah"},
                     indent=2), flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump({"dataset": args.dataset, "sp": sp, "steps": steps,
                   "seed": args.seed, "epochs": args.epochs,
                   "test_cell": test, "lo": lo, "hi": hi, "window": width,
                   "residual_cap": cap, "models": {"rate_head": result}},
                  file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()