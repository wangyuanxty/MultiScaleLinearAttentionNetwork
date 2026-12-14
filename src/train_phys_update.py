"""Capacity-space physical update with a multi-scale rate multiplier.

The deployed recurrence is

    s_t = max(0, q0 - D_t)
    r_t = k * s_t
    D_{t+1} = D_t - r_t * exp(b * tanh(head(h_t)))

where D is the capacity trend carried across the rollout, q0 is the cell's
initial measured capacity, k is trained with the network, and h_t is the
multi-scale representation of the capacity window.  The query arm adds the
same physical state s_t to the cross-scale query.

Only capacity history and the cell's own initial capacity are used.  Three
baselines are provided for the same rollout:

  v0     the existing SP500 main model with its z-score decode
  law    the physical law alone (no network multiplier)
  update the law plus the multi-scale multiplier
  query  the same, with s_t added to the cross-scale query

Usage:
  python src/train_phys_update.py --arm update --seed 1 --sp 500 \
      --save-ckpt checkpoints/phys_update/calce \
      --out src/results/calce_update_seed1.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import pickle
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gdn_model import build_gdn_model                          # noqa: E402
from eval_multiseed import true_rul                            # noqa: E402
from test_physics_ir_seeds import load_data, EPS, DEV          # noqa: E402
from train_per_sp import window_std                            # noqa: E402

CACHE = os.path.join("checkpoints", "data_cache", "calce_multivar.pkl")


def calce_data():
    """CALCE arrays, cached because the xlsx parse takes several minutes."""
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    data = load_data()
    with open(CACHE, "wb") as f:
        pickle.dump(data, f)
    return data

EPOCHS, BATCH, LR = 100, 64, 1e-3
LOSS_SCALE = 1000.0        # capacity units per step are ~1e-3
MULT_REG = 10.0            # batch-mean multiplier stays at 1 (pins k)
RATE_W = 5.0               # weight of the smoothed-drop rate target
HORIZONS = (10, 20, 50, 100, 140)


def make_windows(cells, seqs, W, eol_norm, max_cycle=None, life_frac=1.0,
                 h=10):
    """Capacity windows, context, and the smoothed future drop.

    The drop target for a window ending at cycle i-1 is the true average
    capacity loss over the next h cycles, capped at the allowed end so a
    test-cell prefix never uses data after its starting point.
    """
    X, Y, C, D = [], [], [], []
    for c in cells:
        seq = seqs[c]
        q0 = float(seq[0])
        ctx = np.array([q0, eol_norm], dtype=np.float32)
        end = len(seq) if max_cycle is None else min(len(seq), max_cycle)
        end = min(end, int(len(seq) * life_frac))
        for i in range(W, end):
            last = i - 1
            stop = min(last + h, end - 1)
            span = max(stop - last, 1)
            drop = (seq[last] - seq[stop]) / span
            X.append(seq[i - W:i])
            Y.append(seq[i])
            C.append(ctx)
            D.append(drop)
    return (np.stack(X).astype(np.float32)[:, :, None],
            np.array(Y, dtype=np.float32),
            np.stack(C).astype(np.float32),
            np.array(D, dtype=np.float32))


def base_rate(model, q0, d):
    k = F.softplus(model.phys_prior_module.k_log)
    return k * torch.relu(q0 - d)


def build(arm, W):
    m = build_gdn_model(
        multiscale=True, stage_query=True, input_dim=1, window_size=W,
        output_len=1, readout="last", phys_prior=True, phys_eol=False,
        phys_attn=False, phys_mult=True, phys_query=(arm == "query")).to(DEV)
    with torch.no_grad():
        # Start at the rate learned on the training-cell long horizons.
        m.phys_prior_module.k_log.fill_(math.log(math.expm1(0.0019)))
    return m


def train(arm, seed, X, Y, C, D, W, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build(arm, W)
    k_param = m.phys_prior_module.k_log
    other = [p for n, p in m.named_parameters() if p is not k_param]
    opt = torch.optim.Adam([{"params": other, "lr": LR},
                            {"params": [k_param], "lr": LR}])
    Xt = torch.tensor(X).to(DEV)
    Yt = torch.tensor(Y).to(DEV)
    Ct = torch.tensor(C).to(DEV)
    Dt = torch.tensor(D).to(DEV)
    n = len(Xt)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, device=DEV)
        tot, tot_rate, cnt = 0.0, 0.0, 0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            x, y, ctx, drop = Xt[idx], Yt[idx], Ct[idx], Dt[idx]
            x_last = x[:, -1, 0:1]
            q0 = ctx[:, 0:1]
            s_t = torch.relu(q0 - x_last)
            mult = m(x, ctx=ctx, phys_q=s_t if arm == "query" else None,
                     return_mult=True)
            pred_drop = base_rate(m, q0, x_last) * mult     # (B, 1)
            loss = (x_last - pred_drop - y[:, None]).abs().mean() * LOSS_SCALE
            # Relative error against the smoothed true drop.  The batch-mean
            # constraint keeps k identifiable; individual windows may deviate.
            mask = (drop > 1e-8).float()[:, None]
            rel = torch.abs(pred_drop / (drop[:, None] + 1e-6) - 1.0) * mask
            rate = rel.sum() / mask.sum().clamp_min(1.0)
            loss = (loss + RATE_W * rate
                    + MULT_REG * (mult.mean() - 1.0) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            tot_rate += float(rate.detach()) * len(idx)
            cnt += len(idx)
        if (ep + 1) % 10 == 0:
            print(f"    seed {seed:2d} epoch {ep + 1:3d}  "
                  f"loss {tot / cnt:.3f}  rate {tot_rate / cnt:.4f}  "
                  f"k {float(F.softplus(k_param).detach()):.5f}", flush=True)
    return m


def metrics(pred, truth, th, unit):
    mae_n = float(np.mean(np.abs(pred - truth)))
    mse_n = float(np.mean((pred - truth) ** 2))
    ae, status = None, "truth_no_cross"
    ct = true_rul(truth, th)
    if ct < len(truth):
        cp = true_rul(pred, th)
        if cp < len(pred):
            ae, status = abs(ct - cp), "ok"
        else:
            status = "pred_no_cross"
    return {"mae": mae_n, "mse": mse_n,
            "mae_ah": mae_n * unit, "mse_ah2": mse_n * unit * unit,
            "ae": ae, "ae_status": status,
            "ae_per_step": (ae / len(pred) if ae is not None else None)}


def by_horizon(pred, truth, th, unit):
    out = {}
    for k in HORIZONS:
        if k <= len(pred):
            out[str(k)] = metrics(pred[:k], truth[:k], th, unit)
    out[str(len(pred))] = metrics(pred, truth, th, unit)
    return out


@torch.no_grad()
def eval_update(m, arm, seq, q0, first, steps, W, th, unit):
    last = min(len(seq), first + steps)
    hist = [float(v) for v in seq[first - W:first]]
    d = float(seq[first - 1])
    pred = []
    ctx = torch.tensor([[q0, th]], dtype=torch.float32, device=DEV)
    for _ in range(first, last):
        x = torch.tensor(np.asarray(hist[-W:], dtype=np.float32),
                         dtype=torch.float32, device=DEV)[None, :, None]
        q0t = torch.tensor([[q0]], dtype=torch.float32, device=DEV)
        dt = torch.tensor([[d]], dtype=torch.float32, device=DEV)
        s_t = torch.relu(q0t - dt)
        mult = m(x, ctx=ctx, phys_q=s_t if arm == "query" else None,
                 return_mult=True)
        d = float(d - base_rate(m, q0t, dt).item() * mult.item())
        pred.append(d)
        hist.append(d)
    return np.asarray(pred), np.asarray(seq[first:last])


@torch.no_grad()
def eval_v0(seed, seq, first, steps, W, th, unit, ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=1,
                        window_size=W, output_len=1, readout="last").to(DEV)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    last = min(len(seq), first + steps)
    hist = [float(v) for v in seq[first - W:first]]
    pred = []
    for _ in range(first, last):
        win = np.asarray(hist[-W:], dtype=np.float32)
        x = torch.tensor(win[None, :, None], dtype=torch.float32, device=DEV)
        wmean = float(win.mean())
        wstd = float(window_std(win)) + EPS
        z = float(m(x).squeeze())
        y = z * wstd + wmean
        pred.append(y)
        hist.append(y)
    return np.asarray(pred), np.asarray(seq[first:last])


def fit_law_k(cells, seqs, anchor=0.5, end=0.9, steps=800, lr=0.05):
    data = []
    for c in cells:
        s = seqs[c]
        a, e = int(len(s) * anchor), int(len(s) * end)
        data.append((float(s[0]), float(s[a]),
                     torch.tensor(s[a + 1:e], dtype=torch.float32)))
    k_log = torch.tensor(-6.0, requires_grad=True)
    opt = torch.optim.Adam([k_log], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        k = F.softplus(k_log)
        loss, cnt = 0.0, 0
        for q0, q0_ref, tail in data:
            q = torch.as_tensor(q0_ref, dtype=torch.float32)
            for t in range(len(tail)):
                q = q - k * (q0 - q)
                loss = loss + (q - tail[t]).abs()
                cnt += 1
        (loss / cnt).backward()
        opt.step()
    return float(F.softplus(k_log))


def eval_law(seq, q0, first, steps, k):
    last = min(len(seq), first + steps)
    q = float(seq[first - 1])
    pred = []
    for _ in range(first, last):
        q = q - k * (q0 - q)
        pred.append(q)
    return np.asarray(pred), np.asarray(seq[first:last])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=("v0", "law", "update", "query"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sp", type=int, default=500)
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--v0-dir", default=os.path.join(
        "checkpoints", "per_sp", "calce"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    caps, feats, train_cells, test_cell, W, sps, eol, lo, hi, lo_i, hi_i = \
        calce_data()
    lo, hi = float(lo), float(hi)
    seqs = {c: (caps[c] - lo) / (hi - lo + EPS) for c in
            list(train_cells) + [test_cell]}
    eol_norm = float((eol - lo) / (hi - lo + EPS))
    unit = hi - lo
    seq = seqs[test_cell]
    q0 = float(seq[0])
    th = eol_norm

    if a.arm == "v0":
        pred, truth = eval_v0(a.seed, seq, a.sp, a.steps, W, th, unit,
                              os.path.join(a.v0_dir,
                                           f"SP500_seed{a.seed}.pt"))
        res = {"k": None, "pred": pred.tolist(), "truth": truth.tolist(),
               "horizons": by_horizon(pred, truth, th, unit),
               "final_pred": float(pred[-1]), "final_truth": float(truth[-1])}
    elif a.arm == "law":
        k = fit_law_k(train_cells, seqs)
        pred, truth = eval_law(seq, q0, a.sp, a.steps, k)
        res = {"k": k, "pred": pred.tolist(), "truth": truth.tolist(),
               "horizons": by_horizon(pred, truth, th, unit),
               "final_pred": float(pred[-1]), "final_truth": float(truth[-1])}
        print(f"  law k {k:.5f}", flush=True)
    else:
        Xtr, Ytr, Ctr, Dtr = make_windows(list(train_cells), seqs, W,
                                          eol_norm)
        Xsp, Ysp, Csp, Dsp = make_windows([test_cell], seqs, W, eol_norm,
                                          max_cycle=a.sp)
        X = np.concatenate([Xtr, Xsp])
        Y = np.concatenate([Ytr, Ysp])
        C = np.concatenate([Ctr, Csp])
        D = np.concatenate([Dtr, Dsp])
        print(f"  train windows {len(X)}  W={W}  SP={a.sp}", flush=True)
        m = train(a.arm, a.seed, X, Y, C, D, W, a.epochs)
        if a.save_ckpt:
            os.makedirs(a.save_ckpt, exist_ok=True)
            torch.save({"state_dict": m.state_dict(), "arm": a.arm,
                        "seed": a.seed, "sp": a.sp,
                        "k": float(F.softplus(m.phys_prior_module.k_log).detach())},
                       os.path.join(a.save_ckpt, f"{a.arm}_seed{a.seed}.pt"))
        pred, truth = eval_update(m, a.arm, seq, q0, a.sp, a.steps, W, th,
                                  unit)
        res = {"k": float(F.softplus(m.phys_prior_module.k_log).detach()),
               "pred": pred.tolist(), "truth": truth.tolist(),
               "horizons": by_horizon(pred, truth, th, unit),
               "final_pred": float(pred[-1]), "final_truth": float(truth[-1])}

    res.update({"dataset": "calce", "arm": a.arm, "seed": a.seed,
                "sp": a.sp, "steps": a.steps})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    hs = res["horizons"]
    line = "  ".join(f"{k}: MAE {hs[k]['mae_ah']:.5f} "
                     f"MSE {hs[k]['mse_ah2']:.3e} AE {hs[k]['ae']}"
                     for k in sorted(hs, key=int))
    print(f"{a.arm} seed {a.seed}  k {res['k']}\n  {line}\n"
          f"  final {res['final_pred']:.4f} truth {res['final_truth']:.4f}",
          flush=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()