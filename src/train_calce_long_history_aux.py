"""CALCE SP500: supervise the existing long-history query with future net drops."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diag_calce_long_query_wq import aligned_history, coarse_state
from train_calce_long_history_full import (
    EPS, ROOT, SP, STEPS, apply_gradients, metrics, save_outputs, training_state,
)

HORIZONS = (40, 80)
DROP_UNIT_AH = 0.1
BATCH = 64


def labels(seq: torch.Tensor, ends: torch.Tensor, unit: float) -> tuple[torch.Tensor, torch.Tensor]:
    future = ends[:, None] - 1 + ends.new_tensor(HORIZONS)
    valid = future < len(seq)
    drop = (seq[ends - 1, None] - seq[future.clamp_max(len(seq) - 1)]) * (unit / DROP_UNIT_AH)
    return drop.masked_fill(~valid, 0), valid


def examples(sequences: list[torch.Tensor], width: int, patch: int,
             unit: float) -> list[tuple[torch.Tensor, ...]]:
    groups = defaultdict(list)
    for seq in sequences:
        ends = torch.arange(width, len(seq), device=seq.device)
        drop, valid = labels(seq, ends, unit)
        for i, end in enumerate(range(width, len(seq))):
            history = aligned_history(seq[:end], width, patch)
            groups[len(history)].append((history[:, None], seq[end], drop[i], valid[i]))
    return [tuple(torch.stack(part) for part in zip(*rows)) for rows in groups.values()]


def losses(model: nn.Module, head: nn.Module, history: torch.Tensor,
           target: torch.Tensor, drop: torch.Tensor, valid: torch.Tensor,
           width: int) -> tuple[torch.Tensor, torch.Tensor]:
    window = history[:, -width:]
    state = training_state(model, history, width)
    exchange = model.cross_stage[0]
    queries = []

    def capture(_module: nn.Module, _args: tuple, output: torch.Tensor) -> None:
        queries.append(output)

    hook_state = exchange.register_forward_pre_hook(lambda _, args: (state, *args[1:]))
    hook_query = exchange.W_q.register_forward_hook(capture)
    try:
        pred = model(window).squeeze(-1)
    finally:
        hook_query.remove()
        hook_state.remove()
    cap = window[:, :, 0]
    z = (target - cap.mean(1)) / (cap.std(1) + EPS)
    error = (head(queries[0]) - drop).abs()
    aux = error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    return F.l1_loss(pred, z), aux


def train(model: nn.Module, head: nn.Module, groups: list[tuple[torch.Tensor, ...]],
          width: int, epochs: int, seed: int, weight: float) -> None:
    model.train()
    opt = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=1e-3)
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(2, device=groups[0][0].device)
        pending = count = 0
        opt.zero_grad()
        for i in torch.randperm(len(groups), generator=rng).tolist():
            batch = groups[i]
            for start in range(0, len(batch[1]), BATCH):
                x, y, drop, valid = (v[start:start + BATCH] for v in batch)
                main, aux = losses(model, head, x, y, drop, valid, width)
                ((main + weight * aux) * len(y)).backward()
                totals += torch.stack((main.detach(), aux.detach())) * len(y)
                pending += len(y)
                count += len(y)
                if pending >= BATCH:
                    apply_gradients(opt, pending)
                    pending = 0
        if pending:
            apply_gradients(opt, pending)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs}: z-score MAE / auxiliary MAE {(totals / count).tolist()}", flush=True)


@torch.no_grad()
def auxiliary_metrics(model: nn.Module, head: nn.Module, seq: torch.Tensor,
                      width: int, unit: float, long_history: bool) -> dict:
    patch = model.branches[2].patch_size
    ends = torch.arange(SP, SP + STEPS, 10, device=seq.device)
    drop, valid = labels(seq, ends, unit)
    histories = [aligned_history(seq[:end], width, patch) if long_history
                 else seq[end - width:end] for end in ends.tolist()]
    states = torch.cat([coarse_state(model, h.view(1, -1, 1)) for h in histories])
    error = (head(model.cross_stage[0].W_q(states)) - drop) * (DROP_UNIT_AH * 1000)
    return {str(h): {"mse_mah2": float(e.square().mean()), "bias_mah": float(e.mean()), "n": len(e)}
            for j, h in enumerate(HORIZONS) if len(e := error[valid[:, j], j])}


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 1:
        parser.error("epochs and seed must be positive")
    tag = f"calce_long_history_aux_sp500_seed{args.seed}_ep{args.epochs}"
    out = ROOT / "src" / "results" / f"{tag}.json"
    ckpt = ROOT / "checkpoints" / "long_history_aux" / f"{tag}.pt"
    if out.exists() or ckpt.exists():
        parser.error("refusing to overwrite outputs")
    caps, cells, test, width, sps, threshold = load_series("calce")
    if width != 64 or SP not in sps or len(caps[test]) < SP + STEPS:
        raise ValueError("CALCE data does not match the SP500 protocol")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=width, output_len=1, readout="last").to(device)
    head = nn.Linear(model.cross_stage[0].W_q.out_features, len(HORIZONS)).to(device)
    seqs = {c: torch.as_tensor((caps[c] - lo) / unit, dtype=torch.float32, device=device)
            for c in (*cells, test)}
    seq = seqs[test]
    groups = examples([*(seqs[c] for c in cells), seq[:SP]], width,
                      model.branches[2].patch_size, unit)
    weight = 0.1
    print(f"{test} SP{SP}: {sum(len(g[1]) for g in groups)} windows; {device}; auxiliary weight {weight}", flush=True)
    train(model, head, groups, width, args.epochs, args.seed, weight)
    truth = np.asarray(caps[test][SP:SP + STEPS], dtype=np.float64)
    result = dict(sp=SP, seed=args.seed, epochs=args.epochs, test_cell=test, lo=lo, hi=hi,
                  window=width, initialization="random", train_history="carried",
                  auxiliary_horizons=HORIZONS, auxiliary_weight=weight, models={})
    for name, enabled in (("long_history", True), ("window_ablation", False)):
        record = metrics(model, seq, width, enabled, truth, lo, unit, threshold)
        record["auxiliary_teacher"] = auxiliary_metrics(model, head, seq, width, unit, enabled)
        result["models"][name] = record
        print(name, json.dumps({k: v for k, v in record.items() if k != "pred_ah"}), flush=True)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open("xb") as file:
        torch.save({"state_dict": model.state_dict(), "auxiliary_head": head.state_dict(),
                    **{k: v for k, v in result.items() if k != "models"}}, file)
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
