"""Decompose the NASA rate-head rollout error into law state and residual."""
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

from gdn_model import build_gdn_model                      # noqa: E402
from make_figures import load_series                        # noqa: E402
from train_calce_direct_fade import score                   # noqa: E402
from train_calce_rate_head import RateHeadModel             # noqa: E402
from train_calce_slow_state import EPS, law_step            # noqa: E402

SP, STEPS, WIDTH = 90, 78, 30


@torch.no_grad()
def rollout(model: RateHeadModel, seq: np.ndarray, cap: float, device):
    k = F.softplus(model.k_raw)
    q0 = torch.tensor([float(seq[0])], device=device)
    state = torch.tensor([float(seq[0] - seq[SP - 1])], device=device)
    hist = list(seq[SP - WIDTH:SP])
    rows = []
    for step in range(STEPS):
        window = torch.tensor(np.asarray(hist[-WIDTH:])[:, None],
                              dtype=torch.float32, device=device)[None]
        std = window[:, :, 0].std(1) + EPS
        z, delta = model(window, state, return_delta=True)
        z = z.clamp(-5.0, 5.0)
        rate = k * torch.exp(delta)
        residual = float((std * z).item())
        clipped = abs(residual) > cap
        residual = float(np.clip(residual, -cap, cap))
        law_after = float(law_step(state, rate).item())
        nxt = float((q0 - law_after + residual).item())
        nxt = min(max(nxt, 0.0), float(q0.item()))
        rows.append({"step": step + 1, "pred": nxt, "law": law_after,
                     "state": float(state.item()), "residual": residual,
                     "raw_residual": float((std * z).item()),
                     "delta": float(delta.item()), "rate": float(rate.item()),
                     "std": float(std.item()), "clipped": bool(clipped)})
        hist.append(nxt)
        state = law_step(state, rate)
    return rows, float(k)


def summary(rows, seq, lo, unit, cap):
    pred = np.asarray([r["pred"] for r in rows]) * unit + lo
    truth = np.asarray([seq[SP + i] for i in range(len(rows))]) * unit + lo
    law = np.asarray([r["law"] for r in rows]) * unit + lo
    res = np.asarray([r["residual"] for r in rows]) * unit
    raw = np.asarray([r["raw_residual"] for r in rows]) * unit
    state = np.asarray([r["state"] for r in rows]) * unit
    l_true = (seq[0] - np.asarray([seq[SP + i] for i in range(len(rows))])) * unit
    law_loss = np.asarray([r["law"] for r in rows]) * unit
    delta = np.asarray([r["delta"] for r in rows])
    rate = np.asarray([r["rate"] for r in rows])
    err = pred - truth
    law_err = l_true - law_loss
    delta_req = []
    for i in range(len(rows)):
        a, b = seq[SP + i - 1], seq[SP + i]
        la, lb = max(seq[0] - a, 1e-9), max(seq[0] - b, 1e-9)
        g = lb / la - 1.0
        delta_req.append(np.log(g / np.mean(rate)) if g > 0 else -99.0)
    delta_req = np.asarray(delta_req)
    out = {
        "mse": float(np.mean(err ** 2)),
        "mae": float(np.mean(np.abs(err))),
        "bias_end": float(err[-1]),
        "law_error_end": float(law_err[-1]),
        "law_error_mean": float(np.mean(law_err)),
        "law_error_min": float(np.min(law_err)),
        "law_error_max": float(np.max(law_err)),
        "residual_mean": float(np.mean(res)),
        "residual_std": float(np.std(res)),
        "residual_raw_max": float(np.max(np.abs(raw))),
        "clipped_steps": int(sum(r["clipped"] for r in rows)),
        "delta_mean": float(np.mean(delta)),
        "delta_std": float(np.std(delta)),
        "delta_min": float(np.min(delta)),
        "delta_max": float(np.max(delta)),
        "rate_mean": float(np.mean(rate)),
        "delta_req_mean": float(np.mean(delta_req[delta_req > -50])),
        "delta_req_median": float(np.median(delta_req[delta_req > -50])),
        "corr_delta_req": None,
        "mse_law_only": float(np.mean(law_err ** 2)),
        "mse_oracle_state": float(np.mean(res ** 2)),
        "rising_frac": float(np.mean(np.diff(truth) > 0)),
    }
    l0 = float(seq[0] - seq[SP - 1]) * unit
    lc = l0 * (1.0 + float(np.mean(rate))) ** np.arange(1, len(rows) + 1)
    truth_loss = (seq[0] - np.asarray([seq[SP + i - 1] for i in range(len(rows))])) * unit
    out["mse_const_rate_law"] = float(np.mean((l_true - lc) ** 2))
    out["mse_const_rate_plus_res"] = float(np.mean((l_true - lc + res) ** 2))
    if len(delta) > 2:
        m = delta_req > -50
        if m.sum() > 2:
            out["corr_delta_req"] = float(np.corrcoef(delta[m], delta_req[m])[0, 1])
    return out, {"pred": pred.tolist(), "truth": truth.tolist(),
                 "law": law.tolist(), "residual": res.tolist(),
                 "rate": rate.tolist(), "delta": delta.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--v5", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dk-scale", type=float, default=1.0)
    ap.add_argument("--delta-mode", default="softplus_shift")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.tag is None:
        args.tag = ("nasa_state_rate_sp90_seed{seed}_ep100_v5" if args.v5 else
                    "nasa_rate_head_sp90_seed{seed}_ep100_v4"
                    "_dk1.0_msoftplus_shift_h10_b16_eol1.0")
    tag = args.tag.format(seed=args.seed)
    root = os.path.dirname(HERE)
    sub = "state_rate" if args.v5 else "rate_head"
    ckpt = os.path.join(root, "checkpoints", sub, f"{tag}.pt")
    out_path = args.out or os.path.join(HERE, "results", f"diag_{tag}.json")
    if os.path.exists(out_path):
        raise SystemExit(f"refusing to overwrite {out_path}")
    caps, cells, test, width, sps, threshold = load_series("nasa")
    if width != WIDTH:
        raise SystemExit(f"window {width} != {WIDTH}")
    lo = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    unit = hi - lo + EPS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                           window_size=WIDTH, output_len=1, readout="last").to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    if args.v5:
        from train_state_rate_v5 import StateRateModel
        model = StateRateModel(base, ck.get("dk_scale", 1.5)).to(device)
    else:
        model = RateHeadModel(base, args.dk_scale, args.delta_mode).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    seq = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    rows, k = rollout(model, seq, float(ck["residual_cap"]), device)
    stats, arrays = summary(rows, seq, lo, unit, float(ck["residual_cap"]))
    stats["k"] = k
    stats["seed"] = args.seed
    print(json.dumps(stats, indent=2))
    print("step  truth  pred   state  law    residual delta  law_err")
    truth_ah = np.asarray(caps[test][SP:SP + STEPS], dtype=np.float64)
    for i in list(range(0, len(rows), 5)) + [len(rows) - 1]:
        r = rows[i]
        lt = (seq[0] - seq[SP + i]) * unit
        print(f"{r['step']:4d} {truth_ah[i]:6.3f} "
              f"{r['pred'] * unit + lo:6.3f} "
              f"{r['state'] * unit:6.3f} {r['law'] * unit:6.3f} "
              f"{r['residual'] * unit:8.4f} {r['delta']:6.2f} "
              f"{lt - r['law'] * unit:8.4f}")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "rows": rows, "arrays": arrays}, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()