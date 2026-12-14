"""Train the first coarse GDN layer and original W_q for both history lengths."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diag_calce_long_query_wq import EPS, aligned_history, continue_state, evaluate, predict
from train_calce_direct_fade import HORIZONS, ROOT, SP, STEPS, score


def paired_loss(model: nn.Module, history: torch.Tensor, target: torch.Tensor,
                width: int) -> tuple[torch.Tensor, torch.Tensor]:
    branch = model.branches[2]
    block = branch.layers[0]["gdn"]
    recent = history[:, -width:]
    old = history[:, :-width]
    carry = None
    if old.size(1):
        # Rebuild the old state with current weights, but backpropagate only
        # through the recent window, not the entire preceding lifetime.
        with torch.no_grad():
            carry = continue_state(block, branch.init_proj(old))
    state, _ = continue_state(block, branch.init_proj(recent), carry)
    return (F.mse_loss(predict(model, recent), target),
            F.mse_loss(predict(model, recent, state.flatten(1)), target))


def grouped_examples(sequences: list[torch.Tensor], width: int,
                     patch: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    groups = defaultdict(list)
    for seq in sequences:
        for end in range(width, len(seq)):
            history = aligned_history(seq[:end], width, patch)
            groups[len(history)].append((history, seq[end]))
    return [(torch.stack(h).unsqueeze(-1), torch.stack(y))
            for h, y in (zip(*entries) for entries in groups.values())]


def train(model: nn.Module, groups: list[tuple[torch.Tensor, torch.Tensor]],
          width: int, epochs: int) -> None:
    coarse = model.branches[2].layers[0]["gdn"]
    query = model.cross_stage[0].W_q
    coarse.requires_grad_(True)
    query.requires_grad_(True)
    opt = torch.optim.Adam([*coarse.parameters(), *query.parameters()], lr=1e-4)
    rng = torch.Generator().manual_seed(1)
    for epoch in range(1, epochs + 1):
        totals = torch.zeros(2, device=groups[0][0].device)
        count = 0
        pending = 0
        opt.zero_grad()
        for index in torch.randperm(len(groups), generator=rng).tolist():
            histories, targets = groups[index]
            # Accumulate gradient sums across same-length groups, without padding.
            for start in range(0, len(targets), 64):
                x, y = histories[start:start + 64], targets[start:start + 64]
                local, carried = paired_loss(model, x, y, width)
                ((local + carried) * (len(y) / 2)).backward()
                totals += torch.stack((local.detach(), carried.detach())) * len(y)
                pending += len(y)
                count += len(y)
                if pending >= 64:
                    apply_gradients(opt, pending)
                    pending = 0
        if pending:
            apply_gradients(opt, pending)
        print(f"epoch {epoch}: window/long train MSE {(totals / count).tolist()}", flush=True)


def apply_gradients(opt: torch.optim.Optimizer, count: int) -> None:
    for group in opt.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.div_(count)
    opt.step()
    opt.zero_grad()


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    tag = f"calce_long_query_joint_sp500_seed1_ep{args.epochs}"
    out = ROOT / "src" / "results" / f"{tag}.json"
    saved = ROOT / "checkpoints" / "long_query_joint" / f"{tag}.pt"
    if out.exists() or saved.exists():
        parser.error("refusing to overwrite existing outputs")
    caps, cells, test, width, _, threshold = load_series("calce")
    ckpt = ROOT / "checkpoints" / "per_sp" / "calce" / "SP500_seed1.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    lo = float(ck.get("lo", min(np.min(caps[c]) for c in cells)))
    hi = float(ck.get("hi", max(np.max(caps[c]) for c in cells)))
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=width, output_len=1, readout="last").to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval().requires_grad_(False)
    seqs = {c: torch.as_tensor((caps[c] - lo) / unit, dtype=torch.float32, device=device)
            for c in (*cells, test)}
    seq = seqs[test]
    groups = grouped_examples([*(seqs[c] for c in cells), seq[:SP]], width,
                              model.branches[2].patch_size)
    print(f"{test} SP{SP}: {sum(len(y) for _, y in groups)} windows; {device}; coarse GDN + W_q", flush=True)
    train(model, groups, width, args.epochs)
    truth = np.asarray(caps[test][SP:SP + STEPS], dtype=np.float64)
    result = dict(sp=SP, seed=1, epochs=args.epochs, test_cell=test,
                  initial_checkpoint=str(ckpt.relative_to(ROOT)), models={})
    for name, enabled in (("window", False), ("long_history", True)):
        tf, rollout = evaluate(model, seq, width, enabled)
        tf_ah, pred = (v.astype(np.float64) * unit + lo for v in (tf, rollout))
        horizons = {str(h): score(pred[:h], truth[:h], threshold) for h in HORIZONS}
        mse = float(np.mean((tf_ah - truth[::10]) ** 2))
        result["models"][name] = dict(teacher_mse_ah2=mse, horizons=horizons, pred_ah=pred.tolist())
        print(name, mse, horizons["140"], horizons["300"], flush=True)
    saved.parent.mkdir(parents=True, exist_ok=True)
    with saved.open("xb") as file:
        torch.save(dict(state_dict=model.state_dict(), sp=SP, seed=1, lo=lo, hi=hi), file)
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
