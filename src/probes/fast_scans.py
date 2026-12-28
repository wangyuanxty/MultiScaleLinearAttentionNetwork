"""Non-destructive TorchScript rank-1 / pure-tensor scan patches for probe scripts.

Never modifies tracked src/gdn_v2.py or reference_repos/.
Uses list append + torch.stack (no in-place slice assignment) so autograd is exact.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "reference_repos" / "ref_rul_mamba") not in sys.path:
    sys.path.insert(0, str(ROOT / "reference_repos" / "ref_rul_mamba"))


@torch.jit.script
def fast_gdn_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
):
    B, H, L, Dk = k.shape
    Dv = v.shape[-1]
    decay = torch.exp(g)
    kb = k * b
    vw = v * w
    S = torch.zeros((B, H, Dk, Dv), device=k.device, dtype=k.dtype)
    outs: List[torch.Tensor] = []
    for t in range(L):
        kt = k[:, :, t]                    # (B, H, Dk)
        qt = q[:, :, t]                    # (B, H, Dk)
        kbt = kb[:, :, t]                  # (B, H, Dk)
        vwt = vw[:, :, t]                  # (B, H, Dv)
        dt = decay[:, :, t]                # (B, H, Dk)
        S_dec = dt.unsqueeze(-1) * S       # (B, H, Dk, Dv)
        # Rank-1 exact identity: (I - (k*b) k^T) S_dec = S_dec - (k*b) (k^T S_dec)
        proj = (kt.unsqueeze(-1) * S_dec).sum(dim=-2)  # (B, H, Dv)
        S = S_dec - kbt.unsqueeze(-1) * proj.unsqueeze(-2) + kt.unsqueeze(-1) * vwt.unsqueeze(-2)
        outs.append((qt.unsqueeze(-1) * S).sum(dim=-2))
    return torch.stack(outs, dim=2), S


@torch.jit.script
def fast_mamba_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
):
    b, l, d_in = u.shape
    n = A.shape[1]
    deltaA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
    deltaB_u = (delta * u).unsqueeze(-1) * B.unsqueeze(2)
    x = torch.zeros((b, d_in, n), device=u.device, dtype=u.dtype)
    ys: List[torch.Tensor] = []
    for i in range(l):
        x = deltaA[:, i] * x + deltaB_u[:, i]
        ys.append((x * C[:, i].unsqueeze(1)).sum(dim=-1))
    return torch.stack(ys, dim=1) + u * D


def _eager_rank1_unbind(self, q, k, v, b, w, g, return_state: bool = False):
    B, H, L, Dk = k.shape
    Dv = v.shape[-1]
    ks = k.unbind(2)
    qs = q.unbind(2)
    kbs = (k * b).unbind(2)
    vws = (v * w).unbind(2)
    ds = torch.exp(g).unbind(2)
    S = torch.zeros((B, H, Dk, Dv), device=k.device, dtype=k.dtype)
    outs: List[torch.Tensor] = []
    for t in range(L):
        S_dec = ds[t].unsqueeze(-1) * S
        kt = ks[t]
        proj = (kt.unsqueeze(-1) * S_dec).sum(dim=-2)
        S = S_dec - kbs[t].unsqueeze(-1) * proj.unsqueeze(-2) + kt.unsqueeze(-1) * vws[t].unsqueeze(-2)
        outs.append((qs[t].unsqueeze(-1) * S).sum(dim=-2))
    out = torch.stack(outs, dim=2)
    return (out, S) if return_state else out


def patch_gdn() -> None:
    import gdn_v2

    gdn_v2.GDN2Block._scan = _eager_rank1_unbind


def patch_mamba() -> None:
    import Models.MambaSimple as ms

    def _patched_selective_scan(self, u, delta, A, B, C, D):
        return fast_mamba_scan(u, delta, A, B, C, D)

    ms.MambaBlock.selective_scan = _patched_selective_scan


def _self_test() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"fast_scans self-test on {dev}", flush=True)

    # 1. GDN-2 equivalence + backward + speed
    import gdn_v2
    from gdn_model import build_gdn_model

    orig_gdn_scan = gdn_v2.GDN2Block._scan
    torch.manual_seed(0)
    m = build_gdn_model(
        multiscale=True, stage_query=True, input_dim=1,
        window_size=64, output_len=1, readout="last",
    ).to(dev)
    m.eval()
    x = torch.randn(512, 64, 1, device=dev)
    with torch.no_grad():
        y_ref = m(x).detach()
    patch_gdn()
    with torch.no_grad():
        y_fast = m(x).detach()
    gdn_diff = float((y_ref - y_fast).abs().max().item())
    m.train()
    m.zero_grad()
    m(x).sum().backward()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        m.zero_grad()
        m(x).sum().backward()
    torch.cuda.synchronize()
    gdn_ms = (time.time() - t0) / 5.0 * 1000.0
    print(f"GDN2 bs=512: max_diff={gdn_diff:.2e}, fwd+bwd={gdn_ms:.1f} ms", flush=True)

    # 2. RULMambaVAN equivalence + backward + speed
    from Models.RULMambaVAN import RULMambaVAN

    torch.manual_seed(0)
    rm = RULMambaVAN(enc_in=17, d_model=16, n_dec_layer=2, dropout=0.01).to(dev)
    rm.eval()
    xm = torch.randn(256, 64, 17, device=dev)
    with torch.no_grad():
        r_ref = rm(xm, None).detach()
    patch_mamba()
    with torch.no_grad():
        r_fast = rm(xm, None).detach()
    mamba_diff = float((r_ref - r_fast).abs().max().item())
    rm.train()
    rm.zero_grad()
    rm(xm, None).sum().backward()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        rm.zero_grad()
        rm(xm, None).sum().backward()
    torch.cuda.synchronize()
    mamba_ms = (time.time() - t0) / 5.0 * 1000.0
    print(f"RULMambaVAN(17) bs=256: max_diff={mamba_diff:.2e}, fwd+bwd={mamba_ms:.1f} ms", flush=True)

    # Restore just in case
    gdn_v2.GDN2Block._scan = orig_gdn_scan
    assert gdn_diff < 1e-4, f"GDN2 diff too large: {gdn_diff}"
    assert mamba_diff < 1e-4, f"RULMambaVAN diff too large: {mamba_diff}"
    print("SELF-TEST PASSED!", flush=True)


if __name__ == "__main__":
    _self_test()
