"""Mechanism controls for the sqrt(t) gate.

Claim under test: the gate should respond to HOW FAR the cell's resistance has
grown along the SEI sqrt(t) law within the window, and that response should set
how much cross-scale information flows.

Three evaluations on the same weights, extrapolation split:
  real      the measured IR window
  shuffled  the same IR windows permuted across the trajectory: the marginals
            are identical, only the correspondence to the current state's
            growth is destroyed
  flat      every window replaced by its own mean, which drives the sqrt(t)
            slope to zero and freezes the gate at sigmoid(b)

If the gain is a real physical modulation, shuffled and flat both fall back to
the concatenation level.  If they do not, the gain does not depend on the
physical alignment of the channel.

Usage:
  python src/eval_gate_mechanism.py --ckpt checkpoints/query_ir_rt/H_gate_physrt_seed1.pt
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                        # noqa: E402
from test_physics_ir_seeds import load_data, EPS, IR_IDX, DEV  # noqa: E402
from train_per_sp import window_std                          # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/query_ir_rt/"
                                     "H_gate_physrt_seed1.pt")
    ap.add_argument("--life-frac", type=float, default=0.9)
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    start = int(len(seq) * a.life_frac)

    X = np.stack([seq[i - W:i] for i in range(start, len(seq))])[:, :, None]
    P = np.stack([ir[i - W:i] for i in range(start, len(seq))])[:, :, None]
    truth = seq[start:]
    wm = X[:, :, 0].mean(axis=1)
    ws = np.array([window_std(x[:, 0]) + EPS for x in X])

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = build_gdn_model(multiscale=True, stage_query=True,
                            input_dim=ck["input_dim"], window_size=W,
                            output_len=1, readout="last",
                            query_ir=ck.get("query_ir", False),
                            gate_ir=ck.get("gate_ir", False))
    model.load_state_dict(ck["state_dict"])
    model.to(DEV)
    model.eval()

    x = torch.tensor(X.astype(np.float32)).to(DEV)
    p_real = torch.tensor(P.astype(np.float32)).to(DEV)
    perm = torch.randperm(p_real.shape[0], generator=torch.Generator()
                          .manual_seed(0)).to(DEV)
    p_shuf = p_real[perm]
    p_flat = p_real.mean(dim=1, keepdim=True).expand_as(p_real)

    preds = {}
    with torch.no_grad():
        for name, p in (("real", p_real), ("shuffled", p_shuf), ("flat", p_flat)):
            z = model(x, phys=p).squeeze(-1).cpu().numpy()
            pred = z * ws + wm
            preds[name] = pred
            n = min(len(truth), len(pred))
            mae = float(np.mean(np.abs(pred[:n] - truth[:n])))
            r2 = float(1 - np.sum((truth[:n] - pred[:n]) ** 2)
                       / np.sum((truth[:n] - truth[:n].mean()) ** 2))
            print(f"{name:9s} MAE {mae:.5f}  R2 {r2:.4f}")
    ref = preds["real"]
    tstd = float(np.std(truth))
    for name in ("shuffled", "flat"):
        d = np.abs(preds[name] - ref)
        print(f"{name:9s} vs real: mean|dpred| {d.mean():.6f} "
              f"max {d.max():.6f}  ({100*d.mean()/tstd:.2f}% of truth std)")

    # gate statistics under the real input
    m = model.cross_stage[0]
    mode = getattr(m, "ir_gate", False)
    g = None
    if mode == "physrt":
        y = p_real[:, :, 0]
        xc = m._xc
        k = ((y - y.mean(dim=1, keepdim=True)) * xc).sum(1) / (m._den + 1e-6)
        R0 = y.mean(dim=1) - k * m._xmean
        rel = (k * m._sqrtW / (R0.abs() + 1e-6)).cpu().numpy()
        rel_t = torch.tensor(rel, dtype=m.gate_a.dtype).to(m.gate_a.device)
        g = torch.sigmoid(m.gate_a * rel_t.unsqueeze(-1)
                          + m.gate_b).detach().cpu().numpy()
        print(f"a = {m.gate_a.detach().tolist()}  b = {m.gate_b.detach().tolist()}")
    elif mode == "physfeat":
        y = p_real[:, :, 0]
        mval = y.mean(dim=1) + 1e-6
        last = y[:, -1]
        b3 = max(1, y.shape[1] // 3)
        trend = (y[:, -b3:].mean(dim=1) - y[:, :b3].mean(dim=1)) / mval
        k = ((y - mval.unsqueeze(1)) * m._xc).sum(1) / (m._den + 1e-6)
        R0 = mval - k * m._xmean
        sei = k * m._sqrtW / (R0.abs() + 1e-6)
        feats = torch.stack([mval, (last - mval) / mval, sei, trend], dim=1)
        g = torch.sigmoid(m.gate_w(feats)).detach().cpu().numpy()
        print("gate_w =", m.gate_w.weight.detach().tolist(),
              "bias =", m.gate_w.bias.detach().tolist())
    elif mode in (True, "scaled"):
        g = torch.sigmoid(m.gate_ir(p_real[:, :, 0])).detach().cpu().numpy()
    if g is not None:
        cyc = np.arange(start, len(seq))
        for b, nm in ((0, "fine"), (1, "mid")):
            rho, pv = spearmanr(cyc, g[:, b])
            rho = float(np.ravel(rho)[0]); pv = float(np.ravel(pv)[0])
            print(f"layer0 gate {nm}: mean {g[:,b].mean():.3f} "
                  f"std {g[:,b].std():.3f}  rho_with_age {rho:+.3f} (p={pv:.1e})")


if __name__ == "__main__":
    main()