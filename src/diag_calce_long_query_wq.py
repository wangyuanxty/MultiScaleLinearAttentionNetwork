"""CALCE SP500: tune the existing query projection to read carried GDN state."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diag_calce_long_query_probe import aligned_history, coarse_state, training_examples
from train_calce_direct_fade import HORIZONS, ROOT, SP, STEPS, score

EPS = 1e-6
Carry = tuple[torch.Tensor, torch.Tensor]


def continue_state(block: nn.Module, tokens: torch.Tensor,
                   carry: Carry | None = None) -> Carry:
    """Capacity-only GDN scan, retaining S and its causal convolution context."""
    batch, length, _ = tokens.shape
    heads, dk, dv = block.num_heads, block.head_k_dim, block.head_v_dim
    context = block.k_conv.conv.kernel_size[0] - 1
    if carry is None:
        state = tokens.new_zeros(batch, heads, dk, dv)
        combined = tokens
    else:
        state, previous = carry
        combined = torch.cat((previous, tokens), dim=1)

    def split(x: torch.Tensor, width: int) -> torch.Tensor:
        return x.reshape(batch, length, heads, width).transpose(1, 2)

    k = split(F.normalize(block.k_conv(block.k_proj(combined))[:, -length:], dim=-1), dk)
    v = split(block.v_conv(block.v_proj(combined))[:, -length:], dv)
    b = split(block.b_proj(tokens).sigmoid(), dk)
    w = split(block.w_proj(tokens).sigmoid(), dv)
    raw = split(block.f_proj(tokens), dk) + block.dt_bias.reshape(1, heads, 1, dk)
    decay = torch.exp(-block.A_log.exp().reshape(1, heads, 1, 1) * F.softplus(raw))
    identity = torch.eye(dk, device=tokens.device, dtype=tokens.dtype).reshape(1, 1, dk, dk)
    for i in range(length):
        kt = k[:, :, i]
        erase = identity - (kt * b[:, :, i]).unsqueeze(-1) * kt.unsqueeze(-2)
        write = kt.unsqueeze(-1) * (v[:, :, i] * w[:, :, i]).unsqueeze(-2)
        state = erase @ (decay[:, :, i].unsqueeze(-1) * state) + write
    return state, combined[:, -context:].clone()


def predict(model: nn.Module, window: torch.Tensor,
            state: torch.Tensor | None = None) -> torch.Tensor:
    hook = None
    if state is not None:
        hook = model.cross_stage[0].register_forward_pre_hook(
            lambda _module, args: (state, *args[1:]))
    try:
        z = model(window).squeeze(-1)
    finally:
        if hook is not None:
            hook.remove()
    cap = window[:, :, 0]
    return cap.mean(1) + z * (cap.std(1) + EPS)


def tune_query(model: nn.Module, x: torch.Tensor, states: torch.Tensor,
               y: torch.Tensor, epochs: int) -> None:
    query = model.cross_stage[0].W_q
    query.requires_grad_(True)
    opt = torch.optim.Adam(query.parameters(), lr=1e-4)
    rng = torch.Generator(device=x.device).manual_seed(1)
    for epoch in range(1, epochs + 1):
        total = torch.zeros(2, device=x.device)
        for idx in torch.randperm(len(y), generator=rng, device=x.device).split(64):
            local = F.mse_loss(predict(model, x[idx]), y[idx])
            carried = F.mse_loss(predict(model, x[idx], states[idx]), y[idx])
            opt.zero_grad()
            ((local + carried) / 2).backward()
            opt.step()
            total += torch.stack((local.detach(), carried.detach())) * len(idx)
        print(f"epoch {epoch}: window/long train MSE {(total / len(y)).tolist()}", flush=True)


@torch.no_grad()
def evaluate(model: nn.Module, seq: torch.Tensor, width: int,
             long_history: bool) -> tuple[np.ndarray, np.ndarray]:
    branch = model.branches[2]
    patch = branch.patch_size
    block = branch.layers[0]['gdn']
    teacher = []
    for end in range(SP, SP + STEPS, 10):
        history = seq[:end]
        x = history[-width:].reshape(1, width, 1)
        state = (coarse_state(model, aligned_history(history, width, patch).reshape(1, -1, 1))
                 if long_history else None)
        teacher.append(predict(model, x, state))

    # Each patch alignment has its own carry. A phase advances by exactly
    # one whole patch when revisited, never by the overlapping window.
    carries: dict[int, Carry] = {}
    history = seq[:SP]
    for end in range(SP, SP + STEPS):
        x = history[-width:].reshape(1, width, 1)
        state = None
        if long_history:
            phase = end % patch
            prior = carries.get(phase)
            chunk = (history[-patch:] if prior is not None
                     else aligned_history(history, width, patch))
            carry = continue_state(block, branch.init_proj(chunk.reshape(1, -1, 1)), prior)
            if end < SP + 2 * patch:
                reference = coarse_state(
                    model, aligned_history(history, width, patch).reshape(1, -1, 1))
                torch.testing.assert_close(carry[0].flatten(1), reference, rtol=1e-5, atol=1e-6)
            carries[phase] = carry
            state = carry[0].flatten(1)
        history = torch.cat((history, predict(model, x, state)))
    return torch.cat(teacher).cpu().numpy(), history[SP:].cpu().numpy()


def main() -> None:
    from gdn_model import build_gdn_model
    from make_figures import load_series

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    out = ROOT / 'src' / 'results' / f'calce_long_query_wq_sp500_seed1_ep{args.epochs}.json'
    if out.exists():
        parser.error('refusing to overwrite results')
    caps, cells, test, width, _, threshold = load_series('calce')
    ckpt = ROOT / 'checkpoints' / 'per_sp' / 'calce' / 'SP500_seed1.pt'
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    lo = float(ck.get('lo', min(np.min(caps[c]) for c in cells)))
    hi = float(ck.get('hi', max(np.max(caps[c]) for c in cells)))
    unit = hi - lo + EPS
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                            window_size=width, output_len=1, readout='last').to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval().requires_grad_(False)
    seqs = {c: torch.as_tensor((caps[c] - lo) / unit, dtype=torch.float32, device=device)
            for c in (*cells, test)}
    seq = seqs[test]
    x, states, y = training_examples(model, [*(seqs[c] for c in cells), seq[:SP]], width)
    print(f'{test} SP{SP}: {len(y)} observed windows, {device}; tune first W_q only', flush=True)
    tune_query(model, x, states, y, args.epochs)
    truth = np.asarray(caps[test][SP:SP + STEPS], dtype=np.float64)
    result = dict(sp=SP, seed=1, epochs=args.epochs, test_cell=test, models={})
    for tag, enabled in (('window', False), ('long_history', True)):
        tf, rollout = evaluate(model, seq, width, enabled)
        tf_ah, pred = (a.astype(np.float64) * unit + lo for a in (tf, rollout))
        horizons = {str(h): score(pred[:h], truth[:h], threshold) for h in HORIZONS}
        mse = float(np.mean((tf_ah - truth[::10]) ** 2))
        result['models'][tag] = dict(teacher_mse_ah2=mse, horizons=horizons, pred_ah=pred.tolist())
        print(tag, mse, horizons['140'], horizons['300'], flush=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
