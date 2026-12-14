"""CALCE SP500: route predicted future net drops into the second exchange query."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_calce_long_history_aux as aux
from train_calce_direct_fade import HORIZONS, score

AUX_WEIGHT = 0.1


class DropQuery(nn.Module):
    def __init__(self, model: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.head = head
        query_dim = model.cross_stage[1].W_q.out_features
        self.projection = nn.Linear(len(aux.HORIZONS), query_dim, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, window: torch.Tensor, enabled: bool = True
                ) -> tuple[torch.Tensor, torch.Tensor]:
        drops: list[torch.Tensor] = []

        def read_drop(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            drops.append(self.head(output))

        def link(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
            return output + self.projection(drops[0])

        first = self.model.cross_stage[0].W_q.register_forward_hook(read_drop)
        second = self.model.cross_stage[1].W_q.register_forward_hook(link) if enabled else None
        try:
            pred = self.model(window).squeeze(-1)
        finally:
            first.remove()
            if second is not None:
                second.remove()
        return pred, drops[0]


def losses(model: DropQuery, window: torch.Tensor, target: torch.Tensor,
           observed_drop: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, ...]:
    pred, drop = model(window)
    cap = window[:, :, 0]
    z = (target - cap.mean(1)) / (cap.std(1) + aux.EPS)
    error = (drop - observed_drop).abs().masked_fill(~valid, 0)
    return F.l1_loss(pred, z), error.sum() / valid.sum().clamp_min(1)


def train(model: DropQuery, groups: list[tuple[torch.Tensor, ...]],
          epochs: int, seed: int) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(2, device=groups[0][0].device)
        pending = count = 0
        opt.zero_grad()
        for j in torch.randperm(len(groups), generator=rng).tolist():
            batch = groups[j]
            for start in range(0, len(batch[1]), aux.BATCH):
                x, y, drop, valid = (v[start:start + aux.BATCH] for v in batch)
                main, extra = losses(model, x, y, drop, valid)
                ((main + AUX_WEIGHT * extra) * len(y)).backward()
                totals += torch.stack((main.detach(), extra.detach())) * len(y)
                pending += len(y)
                count += len(y)
                if pending >= aux.BATCH:
                    aux.apply_gradients(opt, pending)
                    pending = 0
        if pending:
            aux.apply_gradients(opt, pending)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs}: z-score MAE / auxiliary MAE {(totals / count).tolist()}", flush=True)


def decode(z: torch.Tensor, windows: torch.Tensor) -> torch.Tensor:
    cap = windows[:, :, 0]
    return cap.mean(1) + z * (cap.std(1) + aux.EPS)


@torch.inference_mode()
def evaluate(model: DropQuery, seq: torch.Tensor, width: int, enabled: bool,
             truth: np.ndarray, lo: float, unit: float, threshold: float) -> dict:
    model.eval()
    ends = torch.arange(aux.SP, aux.SP + aux.STEPS, 10, device=seq.device)
    windows = torch.stack([seq[end - width:end] for end in ends.tolist()]).unsqueeze(-1)
    z, drop = model(windows, enabled)
    tf = decode(z, windows).cpu().numpy().astype(np.float64) * unit + lo
    target, valid = aux.labels(seq, ends, unit)
    error = (drop - target) * (aux.DROP_UNIT_AH * 1000)
    extra = {str(h): dict(mse_mah2=float(e.square().mean()), bias_mah=float(e.mean()), n=len(e))
             for j, h in enumerate(aux.HORIZONS) if len(e := error[valid[:, j], j])}
    hist = seq[:aux.SP]
    for _ in range(aux.STEPS):
        window = hist[-width:].reshape(1, width, 1)
        hist = torch.cat((hist, decode(model(window, enabled)[0], window)))
    pred = hist[aux.SP:].cpu().numpy().astype(np.float64) * unit + lo
    return dict(teacher_mse_ah2=float(np.mean((tf - truth[::10]) ** 2)),
                horizons={str(h): score(pred[:h], truth[:h], threshold) for h in HORIZONS},
                auxiliary_teacher=extra, pred_ah=pred.tolist())


def run(seed: int, epochs: int) -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    tag = f"calce_drop_query_sp500_seed{seed}_ep{epochs}"
    out = aux.ROOT / "src" / "results" / f"{tag}.json"
    ckpt = aux.ROOT / "checkpoints" / "drop_query" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        raise FileExistsError(f"refusing to overwrite {tag}")
    caps, cells, test, width, sps, threshold = load_series("calce")
    if width != 64 or aux.SP not in sps or len(caps[test]) < aux.SP + aux.STEPS:
        raise ValueError("CALCE data does not match the SP500 protocol")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + aux.EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    head = nn.Linear(base.cross_stage[0].W_q.out_features, len(aux.HORIZONS)).to(device)
    with torch.random.fork_rng(devices=[]):
        model = DropQuery(base, head).to(device)
    seqs = {c: torch.as_tensor((caps[c] - lo) / unit, dtype=torch.float32, device=device)
            for c in (*cells, test)}
    seq = seqs[test]
    grouped = aux.examples([*(seqs[c] for c in cells), seq[:aux.SP]], width,
                           base.branches[2].patch_size, unit)
    groups = [(x[:, -width:].contiguous(), y, d, v) for x, y, d, v in grouped]
    print(f"{test} SP{aux.SP}: {sum(len(g[1]) for g in groups)} windows; {device}; "
          f"auxiliary weight {AUX_WEIGHT}; predicted drops modulate query 2", flush=True)
    train(model, groups, epochs, seed)
    truth = caps[test][aux.SP:aux.SP + aux.STEPS].astype(np.float64)
    meta = dict(sp=aux.SP, seed=seed, epochs=epochs, test_cell=test, lo=lo, hi=hi,
                window=width, initialization="random", train_history="window",
                auxiliary_horizons=aux.HORIZONS, auxiliary_weight=AUX_WEIGHT)
    outputs = {}
    for name, enabled in (("drop_query", True), ("link_ablation", False)):
        record = evaluate(model, seq, width, enabled, truth, lo, unit, threshold)
        outputs[name] = record
        print(name, json.dumps({k: v for k, v in record.items() if k != "pred_ah"}), flush=True)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({**meta, "state_dict": model.state_dict()}, file)
    with out.open("x", encoding="utf-8") as file:
        json.dump({**meta, "models": outputs}, file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 1:
        parser.error("epochs and seed must be positive")
    run(args.seed, args.epochs)


if __name__ == "__main__":
    main()
