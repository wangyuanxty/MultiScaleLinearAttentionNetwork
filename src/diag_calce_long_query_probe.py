"""Frozen CALCE SP500 checkpoint: learn how much older history to use in query 1."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from train_calce_direct_fade import HORIZONS, ROOT, SP, STEPS, score

EPS = 1e-6


def aligned_history(history: torch.Tensor, window: int, patch: int) -> torch.Tensor:
    if patch < 1 or window % patch or history.numel() < window:
        raise ValueError("need a complete recent window and whole patches")
    return history[history.numel() % patch:]


def mix_state(local: torch.Tensor, older: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return local + gate.tanh() * (older - local)


@torch.no_grad()
def coarse_state(model: nn.Module, history: torch.Tensor) -> torch.Tensor:
    branch = model.branches[2]
    _, state = branch.apply_layer(branch.init_proj(history), 0, return_state=True)
    return state.flatten(1)


def predict(model: nn.Module, window: torch.Tensor, older: torch.Tensor | None,
            gate: torch.Tensor) -> torch.Tensor:
    hook = None
    if older is not None:
        def replace(_module: nn.Module, args: tuple) -> tuple:
            return (mix_state(args[0], older, gate), *args[1:])
        hook = model.cross_stage[0].register_forward_pre_hook(replace)
    try:
        z = model(window).squeeze(-1)
    finally:
        if hook is not None:
            hook.remove()
    cap = window[:, :, 0]
    return cap.mean(1) + z * (cap.std(1) + EPS)


@torch.no_grad()
def training_examples(model: nn.Module, sequences: list[torch.Tensor],
                      width: int) -> tuple[torch.Tensor, ...]:
    patch = model.branches[2].patch_size
    groups = defaultdict(list)
    for seq in sequences:
        for end in range(width, len(seq)):
            history = aligned_history(seq[:end], width, patch)
            groups[len(history)].append((history, seq[end]))
    windows, states, targets = [], [], []
    for group in groups.values():
        history = torch.stack([pair[0] for pair in group]).unsqueeze(-1)
        windows.append(history[:, -width:])
        states.append(coarse_state(model, history))
        targets.append(torch.stack([pair[1] for pair in group]))
    return tuple(torch.cat(parts) for parts in (windows, states, targets))


@torch.no_grad()
def evaluate(model: nn.Module, seq: torch.Tensor, width: int, gate: torch.Tensor,
             use_history: bool) -> tuple[torch.Tensor, torch.Tensor]:
    patch = model.branches[2].patch_size

    def step(history: torch.Tensor) -> torch.Tensor:
        window = history[-width:].reshape(1, width, 1)
        state = (coarse_state(model, aligned_history(history, width, patch).reshape(1, -1, 1))
                 if use_history else None)
        return predict(model, window, state, gate)

    teacher = torch.cat([step(seq[:end]) for end in range(SP, SP + STEPS, 10)])
    history = seq[:SP]
    for _ in range(STEPS):
        history = torch.cat((history, step(history)))
    return teacher, history[SP:]


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    out = ROOT / "src" / "results" / f"calce_long_query_probe_sp500_seed1_ep{args.epochs}.json"
    if out.exists():
        parser.error("refusing to overwrite results")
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
    x, state, y = training_examples(model, [*(seqs[c] for c in cells), seq[:SP]], width)
    gate = nn.Parameter(torch.zeros((), device=device))
    opt = torch.optim.Adam([gate], lr=0.01)
    rng = torch.Generator(device=device).manual_seed(1)
    print(f"{test} SP{SP}: {len(y)} observed windows, {device}; only query gate trainable", flush=True)
    with torch.no_grad():
        torch.testing.assert_close(predict(model, x[:8], state[:8], gate),
                                   predict(model, x[:8], None, gate))
    for ep in range(1, args.epochs + 1):
        for idx in torch.randperm(len(y), device=device, generator=rng).split(64):
            loss = (predict(model, x[idx], state[idx], gate) - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep}: query coefficient {gate.detach().tanh().item():+.6f}", flush=True)
    truth = np.asarray(caps[test][SP:SP + STEPS], dtype=np.float64)
    result = {"sp": SP, "seed": 1, "epochs": args.epochs, "test_cell": test,
              "query_coefficient": gate.detach().tanh().item(), "models": {}}
    for name, enabled in (("window", False), ("long_history", True)):
        tf, pred = evaluate(model, seq, width, gate, enabled)
        tf_ah, pred_ah = (a.cpu().numpy().astype(np.float64) * unit + lo for a in (tf, pred))
        horizons = {str(h): score(pred_ah[:h], truth[:h], threshold) for h in HORIZONS}
        result["models"][name] = {"teacher_mse_ah2": float(np.mean((tf_ah - truth[::10]) ** 2)),
                                  "horizons": horizons, "pred_ah": pred_ah.tolist()}
        print(name, result["models"][name]["teacher_mse_ah2"], horizons["140"], horizons["300"], flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
