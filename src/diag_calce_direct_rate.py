"""Locate why the direct-rate models undershoot the observed fade.

Compares, for both variants, the rate on true windows, the rate on self-fed
windows during the SP500 rollout, the 10-cycle true drop, and the pure-law
rate at the same capacity state.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gdn_model import build_gdn_model                     # noqa: E402
from make_figures import load_series                      # noqa: E402
from train_calce_direct_fade import fade_rate, positive_rate  # noqa: E402

RATED = 1.1
SP = 500
STEPS = 300
LAW_K = 0.003043703269213438
CKPT = ROOT / "checkpoints" / "phys_direct_rate" / "calce"


def model_for(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    query = ck["variant"] in ("loss-query", "head-query")
    head = bool(ck.get("phys_head_state", False))
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                        window_size=ck["window"], output_len=1,
                        readout="last", phys_query=query,
                        phys_head_state=head)
    m.load_state_dict(ck["state_dict"])
    scale = (torch.tensor(ck["rate_scale_ah"] / RATED)
             if "rate_scale_ah" in ck else None)
    pass_state = ck["variant"] != "direct"
    return m.eval(), ck["variant"], ck["window"], scale, pass_state


@torch.no_grad()
def rate_true(m, seq, end: int, window: int, scale, pass_state: bool) -> float:
    x = torch.tensor(seq[end - window:end][None, :, None], dtype=torch.float32)
    q0 = torch.tensor([seq[0]], dtype=torch.float32)
    return float(fade_rate(m, x, q0, scale, pass_state))


@torch.no_grad()
def rate_rollout(m, seq, window: int, scale, pass_state: bool):
    x = torch.tensor(seq[SP - window:SP][None, :, None], dtype=torch.float32)
    q0 = torch.tensor([seq[0]], dtype=torch.float32)
    pred, rates = [], []
    for _ in range(STEPS):
        r = fade_rate(m, x, q0, scale, pass_state)
        rates.append(float(r))
        nxt = x[:, -1, 0] - r
        pred.append(float(nxt))
        x = torch.cat((x[:, 1:], nxt.reshape(1, 1, 1)), dim=1)
    return np.asarray(pred), np.asarray(rates)


def band(v, a, b):
    return float(np.mean(v[a:b])) if len(v[a:b]) else float("nan")


def main() -> None:
    caps, train_cells, test_cell, window, sps, eol = load_series("calce")
    seq = np.asarray(caps[test_cell], dtype=np.float64) / RATED
    print(f"{test_cell}  W={window}  SP={SP}  q0={seq[0]:.5f}")
    for path in sorted(CKPT.glob("calce_direct_fade_sp500_*_seed1.pt")):
        m, variant, window, scale, pass_state = model_for(path)
        print(f"\n= {variant}  ({path.name})")
        print("  end  true10  model  law")
        for end in (100, 200, 300, 400, 450, 490, 500):
            if end < window or end + 10 > len(seq):
                continue
            true10 = float(np.mean(seq[end:end + 10] - seq[end + 1:end + 11])) \
                if end + 11 <= len(seq) else float("nan")
            r = rate_true(m, seq, end, window, scale, pass_state)
            law = LAW_K * max(seq[0] - seq[end - 1], 0.0)
            print(f"  {end:4d}  {true10:+.6f}  {r:.6f}  {law:.6f}")

        pred, rates = rate_rollout(m, seq, window, scale, pass_state)
        # true 10-cycle drop at the same cycle for reference (uses all data)
        true10 = np.array([np.mean(seq[SP + i:SP + i + 10]
                                  - seq[SP + i + 1:SP + i + 11])
                           if SP + i + 11 <= len(seq) else np.nan
                           for i in range(STEPS)])
        law = np.array([LAW_K * max(seq[0] - (pred[i - 1] if i else seq[SP - 1]), 0)
                        for i in range(STEPS)])
        print("  self-fed bands: rate / true10 / law / D")
        for a, b in ((0, 50), (50, 100), (100, 140), (140, 200), (200, 300)):
            print(f"   {a:3d}-{b:3d}  {band(rates, a, b):.6f}  "
                  f"{band(true10, a, b):+.6f}  {band(law, a, b):.6f}  "
                  f"{band(pred, a, b):.4f}")
        print(f"  final pred {pred[-1]:.4f}  truth {seq[min(SP + STEPS, len(seq)) - 1]:.4f}")


if __name__ == "__main__":
    main()