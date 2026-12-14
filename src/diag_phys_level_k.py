"""Evaluate the prefix-anchored physical level with the jointly trained k.

Loads the three CALCE checkpoints from the long-horizon joint training
(checkpoints/phys_long/calce), reads the learned rate k from each, and
integrates the first-order capacity law from the observed prefix to the
140-step horizon.  The main model (no physics) is replayed on the same
steps so both arms are measured identically.

The law is the one used in the earlier level sweep::

    u_t = clip((q0 - Q_t) / (q0 - eol), 0, 0.999)
    Q_{t+1} = q0 - (q0 - Q_t) exp(k (1 + u_t^2))

q0 is the cell's initial normalized capacity and Q starts at the last
observed capacity before the rollout.  The blend weight is lambda = 1,
i.e. the pure physical level.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                       # noqa: E402
from test_physics_ir_seeds import load_data, EPS, DEV       # noqa: E402
from train_per_sp import window_std                         # noqa: E402

HORIZONS = (50, 100, 140)


def mae_at(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    return {str(k): float(np.mean(np.abs(pred[:k] - truth[:k])))
            for k in HORIZONS if k <= len(pred)}


def v0_rollout(caps, test_cell, W: int, lo: float, hi: float,
               ckpt_dir: str, seed: int, first: int,
               steps: int) -> tuple[np.ndarray, np.ndarray]:
    seq = (caps[test_cell] - lo) / (hi - lo + EPS)
    ck = torch.load(os.path.join(ckpt_dir, f"SP500_seed{seed}.pt"),
                    map_location="cpu", weights_only=False)
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                        window_size=W, output_len=1, readout="last").to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    last = min(len(seq), first + steps)
    hist = [float(v) for v in seq[first - W:first]]
    pred, truth = [], []
    with torch.no_grad():
        for i in range(first, last):
            win = np.asarray(hist[-W:], dtype=np.float32)
            x = torch.tensor(win[None, :, None]).to(DEV)
            wmean = float(win.mean())
            wstd = float(window_std(win)) + EPS
            z = float(m(x).squeeze())
            y = z * wstd + wmean
            pred.append(y)
            truth.append(float(seq[i]))
            hist.append(y)
    return np.asarray(pred), np.asarray(truth)


def learned_k(ckpt_path: str) -> float:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    key = next(k for k in ck["state_dict"] if k.endswith("k_log"))
    return float(torch.nn.functional.softplus(ck["state_dict"][key]))


def phys_level(seq: np.ndarray, q0: float, eol_norm: float, first: int,
               steps: int, k: float) -> np.ndarray:
    q = float(seq[first - 1])
    pred = []
    for _ in range(min(steps, len(seq) - first)):
        u = min(max((q0 - q) / max(q0 - eol_norm, 1e-6), 0.0), 0.999)
        q = q0 - (q0 - q) * float(np.exp(k * (1.0 + u * u)))
        pred.append(q)
    return np.asarray(pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", type=int, default=500)
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--v0-dir", default=os.path.join(
        "checkpoints", "per_sp", "calce"))
    ap.add_argument("--phys-dir", default=os.path.join(
        "checkpoints", "phys_long", "calce"))
    ap.add_argument("--out", default=os.path.join(
        HERE, "results", "calce_phys_level_k.json"))
    a = ap.parse_args()

    caps, feats, train_cells, test_cell, W, sps, eol, lo, hi, lo_i, hi_i = \
        load_data()
    lo, hi = float(lo), float(hi)
    seq = (caps[test_cell] - lo) / (hi - lo + EPS)
    q0 = float(seq[0])
    eol_norm = float((eol - lo) / (hi - lo + EPS))
    print(f"test {test_cell}  SP={a.sp}  steps={a.steps}  "
          f"q0={q0:.4f}  eol_norm={eol_norm:.4f}", flush=True)
    print("seed      k        V0@50   V0@100  V0@140  "
          "phys@50 phys@100 phys@140  final_phys  final_truth", flush=True)

    rows = []
    for seed in (1, 2, 3):
        pv, truth = v0_rollout(caps, test_cell, W, lo, hi, a.v0_dir, seed,
                               a.sp, a.steps)
        k = learned_k(os.path.join(a.phys_dir, f"P_prior_seed{seed}.pt"))
        pp = phys_level(seq, q0, eol_norm, a.sp, a.steps, k)
        mv, mp = mae_at(pv, truth), mae_at(pp, truth)
        print(f"{seed:2d}  {k:.5f}  "
              f"{mv['50']:.4f}  {mv['100']:.4f}  {mv['140']:.4f}  "
              f"{mp['50']:.4f}  {mp['100']:.4f}  {mp['140']:.4f}  "
              f"{pp[-1]:.4f}     {truth[-1]:.4f}", flush=True)
        rows.append({"seed": seed, "k": k,
                     "v0": mv, "phys": mp,
                     "final_phys": float(pp[-1]),
                     "final_truth": float(truth[-1])})

    agg_v = {h: float(np.mean([r["v0"][str(h)] for r in rows]))
             for h in HORIZONS}
    agg_p = {h: float(np.mean([r["phys"][str(h)] for r in rows]))
             for h in HORIZONS}
    print("\nmean      V0    " + "  ".join(f"{agg_v[h]:.4f}" for h in HORIZONS)
          + "   phys  " + "  ".join(f"{agg_p[h]:.4f}" for h in HORIZONS),
          flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"sp": a.sp, "steps": a.steps, "q0": q0,
                   "eol_norm": eol_norm, "rows": rows,
                   "v0_mean": agg_v, "phys_mean": agg_p}, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
