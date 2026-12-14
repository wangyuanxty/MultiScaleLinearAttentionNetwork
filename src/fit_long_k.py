"""Fit the long-term first-order rate k on training cells only.

Anchor each training cell at 50% of its life, integrate the physical law to
90% of its life, and minimise the absolute error against the observed tail.
The last 10% of every cell is not used; the test cell is not used at all.

The fitted k is then applied to the test cell's observed prefix end to
produce a pure physical level trajectory (no neural correction), which is
the level prior the rollout needs.
"""

from __future__ import annotations

import numpy as np
import torch

import sys
sys.path.insert(0, "src")
from test_physics_ir_seeds import load_data, EPS  # noqa: E402

ANCHOR = 0.5
END = 0.9
STEPS = 800
LR = 0.05


def law(q0, qref, k, eol, n):
    q = torch.as_tensor(qref, dtype=torch.float32)
    out = []
    for _ in range(n):
        u = torch.clamp((q0 - q) / max(q0 - eol, 1e-6), 0.0, 0.999)
        q = q0 - (q0 - q) * torch.exp(k * (1.0 + u * u))
        out.append(q)
    return out


def main() -> None:
    caps, feats, tr, te, W, sps, eol, lo, hi, lo_i, hi_i = load_data()
    lo, hi = float(lo), float(hi)
    eol_norm = (eol - lo) / (hi - lo + EPS)
    seq = {c: (caps[c] - lo) / (hi - lo + EPS) for c in tr}

    data = []
    for c in tr:
        s = seq[c]
        a = int(len(s) * ANCHOR)
        e = int(len(s) * END)
        data.append((float(s[0]), float(s[a]),
                     torch.tensor(s[a + 1:e], dtype=torch.float32)))
    print("training cells:", list(tr))
    print("tail lengths:", [len(t) for _, _, t in data])

    k_log = torch.tensor(-6.0, requires_grad=True)
    opt = torch.optim.Adam([k_log], lr=LR)
    for it in range(STEPS):
        opt.zero_grad()
        k = torch.nn.functional.softplus(k_log)
        loss = 0.0
        cnt = 0
        for q0, qref, tail in data:
            qs = law(q0, qref, k, eol_norm, len(tail))
            for q, t in zip(qs, tail):
                loss = loss + (q - t).abs()
            cnt += len(tail)
        loss = loss / cnt
        loss.backward()
        opt.step()
        if (it + 1) % 200 == 0:
            print(f"  iter {it + 1:4d}  k {float(torch.nn.functional.softplus(k_log)):.6f}  "
                  f"train tail MAE {float(loss):.5f}")

    k = float(torch.nn.functional.softplus(k_log))
    print(f"learned long-term k = {k:.6f}")

    # Apply to the test cell: anchor at its observed prefix end (SP).
    test = (caps[te] - lo) / (hi - lo + EPS)
    q0 = float(test[0])
    first = 500
    last = min(len(test), 640)
    qref = float(test[first - 1])
    pred = law(q0, qref, torch.tensor(k), eol_norm, last - first)
    pred = np.asarray([float(v) for v in pred])
    truth = test[first:last]
    print(f"test cell {te}: prefix end {qref:.4f}, truth {truth[0]:.4f}->{truth[-1]:.4f}")
    for h in (10, 20, 50, 100, 140):
        p, t = pred[:h], truth[:h]
        den = np.sum((t - t.mean()) ** 2)
        print(f"  k={h}: MAE {np.mean(np.abs(p - t)):.4f}  "
              f"R2 {1 - np.sum((t - p) ** 2) / den:+.3f}")


if __name__ == "__main__":
    main()