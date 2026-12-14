"""Decode a trained v6 checkpoint with the law context frozen at the start window."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                        # noqa: E402
from make_figures import load_series                         # noqa: E402
from train_calce_direct_fade import score                    # noqa: E402
from train_calce_slow_state import EPS                       # noqa: E402
from train_state_additive_v6 import AdditiveStateModel       # noqa: E402


@torch.no_grad()
def rollout(model: AdditiveStateModel, seq: np.ndarray, lo: float, unit: float,
            cap: float, sp: int, width: int, steps: int, frozen: bool,
            scale_obs: bool = False):
    device = next(model.parameters()).device
    q0 = torch.tensor([float(seq[0])], device=device)
    state = torch.tensor([float(seq[0] - seq[sp - 1])], device=device)
    hist = list(seq[sp - width:sp])
    first = torch.tensor(np.asarray(hist[-width:])[:, None],
                         dtype=torch.float32, device=device)[None]
    if frozen:
        model.base(first)
        held = model._held.pop()
    scale = 1.0
    if scale_obs:
        level = torch.log1p(state.clamp_min(0.0) * 10.0).unsqueeze(-1)
        inc0 = float(F.softplus(model.step(torch.cat([held, level], dim=-1))))
        obs = float((seq[sp - width] - seq[sp - 1]) / (width - 1))
        scale = max(obs, 1e-5) / max(inc0, 1e-6)
    pred, incs = [], []
    for _ in range(steps):
        window = torch.tensor(np.asarray(hist[-width:])[:, None],
                              dtype=torch.float32, device=device)[None]
        z, inc = model(window, state, return_delta=True)
        if frozen:
            level = torch.log1p(state.clamp_min(0.0) * 10.0).unsqueeze(-1)
            inc = scale * F.softplus(model.step(torch.cat([held, level], dim=-1))
                                     ).squeeze(-1)
        z = z.clamp(-5.0, 5.0)
        residual = float((model.res_scale * z).item())
        residual = float(np.clip(residual, -cap, cap))
        nxt = float((q0 - (state + inc) + residual).item())
        nxt = min(max(nxt, 0.0), float(q0.item()))
        pred.append(nxt)
        incs.append(float(inc.item()))
        hist.append(nxt)
        state = state + inc
    pred_ah = np.asarray(pred) * unit + lo
    truth = np.asarray(seq[sp:sp + steps]) * unit + lo
    return pred_ah, truth, incs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="nasa_additive_sp90_seed{seed}_ep100_v6")
    args = ap.parse_args()
    tag = args.tag.format(seed=args.seed)
    root = os.path.dirname(HERE)
    ckpt = os.path.join(root, "checkpoints", "additive", f"{tag}.pt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    caps, cells, test, width, sps, threshold = load_series("nasa")
    sp, steps = 90, 78
    lo, hi = ck["lo"], ck["hi"]
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=width, output_len=1, readout="last").to(device)
    model = AdditiveStateModel(base, ck["res_scale"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    out = {}
    for frozen, scaled in ((False, False), (True, False), (True, True)):
        pred, truth, incs = rollout(model, seq, lo, unit, ck["residual_cap"],
                                    sp, width, steps, frozen, scaled)
        key = ("frozen_scaled" if scaled else
               ("frozen" if frozen else "rolling"))
        out[key] = {"mae": float(np.mean(np.abs(pred - truth))),
                    "mse": float(np.mean((pred - truth) ** 2)),
                    "final": float(pred[-1]), "truth": float(truth[-1]),
                    "inc_mean": float(np.mean(incs)),
                    "inc_min": float(np.min(incs)),
                    "inc_max": float(np.max(incs))}
        print(key, json.dumps(out[key]))


if __name__ == "__main__":
    main()