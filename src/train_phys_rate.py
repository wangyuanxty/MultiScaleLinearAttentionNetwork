"""Rollout extrapolation when capacity is self-propagated and IR stays measured.

The one-step models are trained exactly as in the main protocol (per-window
z-score target, 100 epochs, same windows).  At evaluation the capacity window
is filled with the model's own predictions after a start point; the IR window
remains the true measurement — the capacity sensor is unavailable, the
impedance sensor is not.

Arms
  A_main    capacity only
  C_concat  capacity and IR as a 2-channel input
  P_phys    capacity only + the independent IR path (structural priors,
            bounded multiplicative modulation, no free additive offset)
  P_ctrl    parameter control: the same module fed the capacity window

Writes a per-seed JSON plus rollout freeze/drift diagnostics.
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

from gdn_model import build_gdn_model                          # noqa: E402
from eval_multiseed import true_rul                            # noqa: E402
from train_per_sp import window_std                            # noqa: E402
from test_physics_ir_seeds import load_data, EPS, DEV, IR_IDX  # noqa: E402
from train_query_ir import windows, ztarget                    # noqa: E402

EPOCHS, BATCH, LR = 100, 64, 1e-3

# arm -> (input_dim, phys_rate)
ARMS = {
    "A_main": (1, None),
    "C_concat": (2, None),
    "P_phys": (1, "ir"),
    "P_ctrl": (1, "capacity"),
}


def _forward(m, x, p, input_dim, phys_rate):
    zin = torch.cat([x, p], dim=-1) if input_dim == 2 else x
    return m(zin, phys=p) if phys_rate else m(zin)


def train(seed, X, Y, P, input_dim, phys_rate, tag=""):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=input_dim,
                        window_size=X.shape[1], output_len=1, readout="last",
                        phys_rate=phys_rate).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    Xt, Yt, Pt = (torch.tensor(a).to(DEV) for a in (X, Y, P))
    n = len(Xt)
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(n, device=DEV)
        tot, cnt = 0.0, 0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            x, y, p = Xt[idx], Yt[idx], Pt[idx]
            tgt = ztarget(y, x)[0]
            pred = _forward(m, x, p, input_dim, phys_rate)
            loss = (pred.squeeze(-1) - tgt).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            cnt += len(idx)
        if (ep + 1) % 10 == 0:
            print(f"    {tag} seed {seed:2d} epoch {ep + 1:3d}  "
                  f"loss {tot / cnt:.4f}", flush=True)
    return m


@torch.no_grad()
def rollout(m, caps, feats, test_cell, W, lo_c, hi_c, lo_i, hi_i,
            input_dim, phys_rate, roll_frac):
    """Capacity self-fed, IR true: the capacity sensor is gone, IR is not."""
    m.eval()
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    first = int(len(seq) * roll_frac)
    hist = [float(v) for v in seq[first - W:first]]
    preds, truths = [], []
    for i in range(first, len(seq)):
        win = np.asarray(hist[-W:], dtype=np.float32)
        pwin = ir[i - W:i].astype(np.float32)
        x = torch.tensor(win[None, :, None]).to(DEV)
        p = torch.tensor(pwin[None, :, None]).to(DEV)
        wmean = float(win.mean())
        wstd = float(window_std(win)) + EPS
        z = float(_forward(m, x, p, input_dim, phys_rate).squeeze())
        y = z * wstd + wmean
        preds.append(y)
        truths.append(float(seq[i]))
        hist.append(y)
    return np.asarray(preds), np.asarray(truths), first


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="calce", choices=("calce", "nasa"))
    ap.add_argument("--arms", default="A_main,C_concat,P_phys")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--life-frac", type=float, default=0.9,
                    help="training truncation, same as the one-step protocol")
    ap.add_argument("--roll-frac", type=float, default=0.9,
                    help="fraction of life at which the rollout starts")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out", default=os.path.join(
        HERE, "results", "phys_rollout.json"))
    a = ap.parse_args()
    selected = [s.strip() for s in a.arms.split(",") if s.strip()]
    unknown = [s for s in selected if s not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; choose from {list(ARMS)}")

    if a.dataset == "nasa":
        from nasa_ir import load_data as load_data_nasa
        caps, feats, train_cells, test_cell, W, sps, eol_ah, \
            lo_c, hi_c, lo_i, hi_i = load_data_nasa()
    else:
        caps, feats, train_cells, test_cell, W, sps, eol_ah, \
            lo_c, hi_c, lo_i, hi_i = load_data()
    sp = int(min(sps))
    th = (eol_ah - lo_c) / (hi_c - lo_c + EPS)
    print(f"{a.dataset.upper()}  test cell {test_cell}  W={W}  SP={sp}  "
          f"seeds {a.seed_start}..{a.seeds}  arms {selected}", flush=True)

    Xtr, Ytr, Ptr = windows(caps, feats, train_cells, lo_c, hi_c, lo_i, hi_i,
                            W, life_frac=a.life_frac)
    Xsp, Ysp, Psp = windows(caps, feats, [test_cell], lo_c, hi_c, lo_i, hi_i,
                            W, max_cycle=sp, life_frac=a.life_frac)
    X = np.vstack([Xtr, Xsp])
    Y = np.concatenate([Ytr, Ysp])
    P = np.vstack([Ptr, Psp])
    print(f"train windows {len(X)}  ({len(Xtr)} from train cells, "
          f"{len(Xsp)} before SP)", flush=True)

    out = {}
    for arm in selected:
        input_dim, phys_rate = ARMS[arm]
        rows = {"maes": [], "r2s": [], "aes": [], "freeze": [],
                "pred_std": [], "last10_std": [], "max_step": [],
                "final_pred": [], "final_truth": []}
        for seed in range(a.seed_start, a.seeds + 1):
            m = train(seed, X, Y, P, input_dim, phys_rate, tag=arm)
            if a.save_ckpt:
                os.makedirs(a.save_ckpt, exist_ok=True)
                torch.save({"state_dict": m.state_dict(), "arm": arm,
                            "seed": seed, "input_dim": input_dim,
                            "phys_rate": phys_rate},
                           os.path.join(a.save_ckpt, f"{arm}_seed{seed}.pt"))
            pred, truth, first = rollout(
                m, caps, feats, test_cell, W, lo_c, hi_c, lo_i, hi_i,
                input_dim, phys_rate, a.roll_frac)
            mae = float(np.mean(np.abs(pred - truth)))
            r2 = float(1 - np.sum((truth - pred) ** 2)
                       / np.sum((truth - truth.mean()) ** 2))
            ae = abs(true_rul(truth, th) - true_rul(pred, th))
            last10 = float(np.std(pred[-10:])) if len(pred) >= 10 else float(np.std(pred))
            max_step = float(np.max(np.abs(np.diff(pred)))) if len(pred) > 1 else 0.0
            frozen = bool(last10 < 1e-3 or max_step < 1e-4)
            rows["maes"].append(mae)
            rows["r2s"].append(r2)
            rows["aes"].append(ae)
            rows["freeze"].append(frozen)
            rows["pred_std"].append(float(np.std(pred)))
            rows["last10_std"].append(last10)
            rows["max_step"].append(max_step)
            rows["final_pred"].append(float(pred[-1]))
            rows["final_truth"].append(float(truth[-1]))
            print(f"  {arm:10s} seed {seed:2d}  MAE {mae:.4f}  R2 {r2:.4f}  "
                  f"AE {ae:.0f}  frozen {frozen}  final {pred[-1]:.3f}"
                  f" (truth {truth[-1]:.3f})", flush=True)
        rows.update({
            "seeds": list(range(a.seed_start, a.seeds + 1)),
            "roll_start": first,
            "mae_mean": float(np.mean(rows["maes"])),
            "mae_std": float(np.std(rows["maes"], ddof=1)) if len(rows["maes"]) > 1 else None,
            "r2_mean": float(np.mean(rows["r2s"])),
            "ae_mean": float(np.mean(rows["aes"])),
        })
        out[arm] = rows
        print(f"  {arm}: MAE {rows['mae_mean']:.4f}  R2 {rows['r2_mean']:.4f}  "
              f"AE {rows['ae_mean']:.1f}  frozen {sum(rows['freeze'])}/{len(rows['freeze'])}\n",
              flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"dataset": a.dataset, "sp": sp,
                   "life_frac": a.life_frac, "roll_frac": a.roll_frac,
                   "arms": out}, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()