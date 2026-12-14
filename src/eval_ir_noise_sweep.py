"""IR-channel corruption sweep for the two physics placements.

Arm B adds w_IR . IR_window to the cross-scale query; arm C concatenates the
same IR window to the input.  The combined robustness grid corrupts capacity
and IR at once, where the capacity degradation dominates and hides any
difference on the physics channel.  Here capacity is left clean and only IR is
corrupted, with the severity swept for all three families instead of fixed at
the level inherited from the capacity experiments:

  gauss    sigma in {0, 0.02, 0.05, 0.10, 0.20, 0.40} (normalised units)
  dropout  fraction in {0.1, 0.3, 0.5, 0.7} of 8-cycle segments, hold-last
  impulse  5% of samples displaced by N(0, amp), amp in {0.05, 0.1, 0.2, 0.3}

The mechanism under test: B's query is one linear projection over the whole
window, so zero-mean noise averages down inside it, whereas C injects noise at
every token position.

Checkpoints come from train_query_ir_3arm.py --save-ckpt.

Usage:
  python src/eval_ir_noise_sweep.py --ckpt-dir checkpoints/query_ir \
      --seed-start 1 --seeds 1 --out src/results/ir_noise_sweep.json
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

from gdn_model import build_gdn_model                        # noqa: E402
from eval_query_ir_robust import run                         # noqa: E402
from test_physics_ir_seeds import load_data, DEV              # noqa: E402

ARMS = ("C_concat_ir", "B_query_ir", "D_both", "E_gate")


def _dropout(ir, frac, seed):
    n = len(ir)
    seg = 8
    rng = np.random.RandomState(seed)
    n_drop = int(n * frac / seg)
    starts = rng.choice(np.arange(0, n - seg, seg), n_drop, replace=False)
    out = ir.copy()
    for st in starts:
        out[st:st + seg] = np.nan
    for i in range(1, n):
        if np.isnan(out[i]):
            out[i] = out[i - 1]
    if np.isnan(out[0]):
        first = int(np.argmax(~np.isnan(out)))
        out[:first] = out[first]
    return np.where(np.isnan(out), 0.0, out)


def _impulse(ir, frac, amp, seed):
    n = len(ir)
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, int(n * frac), replace=False)
    out = ir.copy()
    out[idx] += rng.normal(0, amp, size=len(idx))
    return out


def conditions(seed):
    out = [("clean", None)]
    for s in (0.02, 0.05, 0.10, 0.20, 0.40):
        out.append((f"gauss{s:g}",
                    lambda ir, s=s: ir + np.random.RandomState(seed + 7)
                    .normal(0, s, len(ir))))
    for f in (0.1, 0.3, 0.5, 0.7):
        out.append((f"drop{f:g}", lambda ir, f=f: _dropout(ir, f, seed + 7)))
    for a in (0.05, 0.1, 0.2, 0.3):
        out.append((f"imp{a:g}",
                    lambda ir, a=a: _impulse(ir, 0.05, a, seed + 7)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/query_ir")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="src/results/ir_noise_sweep.json")
    a = ap.parse_args()

    caps, feats, _, test_cell, W, sps, eol_ah, \
        lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))

    out = {"test_cell": test_cell, "sp": sp, "per_seed": {}}
    for seed in range(a.seed_start, a.seed_start + a.seeds):
        rec = {}
        for arm in ARMS:
            path = os.path.join(a.ckpt_dir, f"{arm}_seed{seed}.pt")
            if not os.path.exists(path):
                print(f"missing {path}", flush=True)
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model = build_gdn_model(multiscale=True, stage_query=True,
                                    input_dim=ck["input_dim"], window_size=W,
                                    output_len=1, readout="last",
                                    query_ir=ck["query_ir"],
                                gate_ir=ck.get("gate_ir", False))
            model.load_state_dict(ck["state_dict"])
            model.to(DEV)
            model.eval()
            rec[arm] = {}
            for name, fn in conditions(seed):
                mae, r2, ae = run(model, ck, caps, feats, test_cell, sp, W,
                                  lo_c, hi_c, lo_i, hi_i, eol_ah, "clean",
                                  seed, False, False, 0.0, fn)
                rec[arm][name] = {"mae": mae, "r2": r2, "ae": float(ae)}
                print(f"  seed {seed} {arm:12s} {name:8s} "
                      f"MAE {mae:.5f}  R2 {r2:.4f}  AE {ae:.0f}", flush=True)
        out["per_seed"][str(seed)] = rec

    seeds = out["per_seed"]
    summary = {}
    for arm in ARMS:
        rows = [seeds[k][arm] for k in seeds if arm in seeds[k]]
        if not rows:
            continue
        summary[arm] = {}
        for name in rows[0]:
            vals = np.array([r[name]["mae"] for r in rows])
            summary[arm][name] = {"mae_mean": float(vals.mean()),
                                  "mae_std": float(vals.std(ddof=1))
                                  if len(vals) > 1 else None}
    out["summary"] = summary

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
