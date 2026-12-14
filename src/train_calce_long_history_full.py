"""Train the full CALCE model with a carried first-layer coarse query state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diag_calce_long_query_joint import apply_gradients, grouped_examples
from diag_calce_long_query_wq import EPS, continue_state, evaluate, predict
from train_calce_direct_fade import HORIZONS, ROOT, SP, STEPS, score


def training_state(model: nn.Module, history: torch.Tensor, width: int) -> torch.Tensor:
    """Carry the old prefix forward; backpropagate through recent patches only."""
    branch = model.branches[2]
    block = branch.layers[0]['gdn']
    old, recent = history[:, :-width], history[:, -width:]
    carry = None
    if old.size(1):
        with torch.no_grad():
            carry = continue_state(block, branch.init_proj(old))
    state, _ = continue_state(block, branch.init_proj(recent), carry)
    return state.flatten(1)


def zscore_loss(model: nn.Module, history: torch.Tensor, target: torch.Tensor,
                width: int) -> torch.Tensor:
    recent = history[:, -width:]
    state = training_state(model, history, width)
    hook = model.cross_stage[0].register_forward_pre_hook(lambda _, args: (state, *args[1:]))
    try:
        output = model(recent).squeeze(-1)
    finally:
        hook.remove()
    cap = recent[:, :, 0]
    return F.l1_loss(output, (target - cap.mean(1)) / (cap.std(1) + EPS))


def train(model: nn.Module, groups: list[tuple[torch.Tensor, torch.Tensor]],
          width: int, epochs: int, seed: int) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        total = torch.zeros((), device=groups[0][0].device)
        count, pending = 0, 0
        opt.zero_grad()
        for i in torch.randperm(len(groups), generator=rng).tolist():
            histories, targets = groups[i]
            for start in range(0, len(targets), 64):
                x, y = histories[start:start + 64], targets[start:start + 64]
                loss = zscore_loss(model, x, y, width)
                (loss * len(y)).backward()
                total += loss.detach() * len(y)
                pending += len(y)
                count += len(y)
                if pending >= 64:
                    apply_gradients(opt, pending)
                    pending = 0
        if pending:
            apply_gradients(opt, pending)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f'epoch {epoch}/{epochs}: z-score MAE {float(total / count):.6f}', flush=True)


def metrics(model: nn.Module, seq: torch.Tensor, width: int, long_history: bool,
            truth: np.ndarray, lo: float, unit: float, threshold: float) -> dict:
    model.eval()
    tf, rollout = evaluate(model, seq, width, long_history)
    tf_ah, pred = (v.astype(np.float64) * unit + lo for v in (tf, rollout))
    return dict(teacher_mse_ah2=float(np.mean((tf_ah - truth[::10]) ** 2)),
                horizons={str(h): score(pred[:h], truth[:h], threshold) for h in HORIZONS},
                pred_ah=pred.tolist())


def save_outputs(out: Path, ckpt: Path, result: dict, model: nn.Module) -> None:
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with ckpt.open('xb') as file:
        torch.save({k: v for k, v in result.items() if k != 'models'} |
                   {'state_dict': model.state_dict()}, file)
    with out.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, allow_nan=False)


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 1:
        parser.error('epochs and seed must be positive')
    tag = f'calce_long_history_full_sp500_seed{args.seed}_ep{args.epochs}'
    out = ROOT / 'src' / 'results' / f'{tag}.json'
    ckpt = ROOT / 'checkpoints' / 'long_history_full' / f'{tag}.pt'
    if out.exists() or ckpt.exists():
        parser.error('refusing to overwrite outputs')
    caps, cells, test, width, sps, threshold = load_series('calce')
    if width != 64 or SP not in sps or len(caps[test]) < SP + STEPS:
        raise ValueError('CALCE data does not match the SP500 protocol')
    lo, hi = min(float(caps[c].min()) for c in cells), max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    opts = dict(multiscale=True, stage_query=True, input_dim=1, window_size=width,
                output_len=1, readout='last')
    model = build_gdn_model(**opts).to(device)
    seqs = {c: torch.as_tensor((caps[c] - lo) / unit, dtype=torch.float32, device=device)
            for c in (*cells, test)}
    seq = seqs[test]
    groups = grouped_examples([*(seqs[c] for c in cells), seq[:SP]], width,
                              model.branches[2].patch_size)
    print(f'{test} SP{SP}: {sum(len(y) for _, y in groups)} windows, {device}; random init, full train', flush=True)
    train(model, groups, width, args.epochs, args.seed)
    truth = np.asarray(caps[test][SP:SP + STEPS], dtype=np.float64)
    result = dict(sp=SP, seed=args.seed, epochs=args.epochs, test_cell=test, lo=lo, hi=hi,
                  window=width, initialization='random', train_history='carried', models={})
    for mode, use_history in (('long_history', True), ('window_ablation', False)):
        record = metrics(model, seq, width, use_history, truth, lo, unit, threshold)
        result['models'][mode] = record
        print(mode, record['teacher_mse_ah2'], {h: record['horizons'][h] for h in ('140', '300')}, flush=True)
    save_outputs(out, ckpt, result, model)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
