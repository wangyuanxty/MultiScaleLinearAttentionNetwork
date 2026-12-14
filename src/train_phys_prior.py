"""Capacity-only physical prior: first-order autocatalytic fade + rollout test.

Physics (fixed form, one shared rate constant):

    s_t = x0 - x_t                     accumulated normalized capacity loss
    r_t = k * s_t,   k >= 0            irreversible fade, per cycle
    Q_{t+1} = Q_t - r_t + rho_t

x0 and the EOL threshold come from static, beginning-of-life quantities
(initial capacity and rated capacity), carried in a per-cell context vector.
The time-series input is still capacity only.  A small head on the fused
multi-scale representation produces the reversible term rho, gated by the
observed local rise.

Rollout: the capacity window is self-fed from the roll fraction; IR is not
used by the prior.  The irreversible term is added in capacity space, so it
survives the collapse of the z-score window std.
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

# arm -> (input_dim, phys_prior)
ARMS = {
    "A_main": (1, False),
    "C_concat": (2, False),
    "P_prior": (1, True),
}


def windows_ctx(caps, feats, cells, lo_c, hi_c, lo_i, hi_i, W, eol_ah,
                max_cycle=None, life_frac=1.0):
    """Capacity/IR windows plus the per-cell static context [x0, eol_norm]."""
    X, Y, P, C = [], [], [], []
    eol_norm = (eol_ah - lo_c) / (hi_c - lo_c + EPS)
    for c in cells:
        seq = (caps[c] - lo_c) / (hi_c - lo_c + EPS)
        ir = (feats[c][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
        x0 = float((caps[c][0] - lo_c) / (hi_c - lo_c + EPS))
        ctx = np.array([x0, eol_norm], dtype=np.float32)
        end = len(seq) if max_cycle is None else min(len(seq), max_cycle)
        end = min(end, int(len(seq) * life_frac))
        for i in range(W, end):
            X.append(seq[i - W:i, None])
            Y.append(seq[i])
            P.append(ir[i - W:i, None])
            C.append(ctx)
    return (np.stack(X).astype(np.float32), np.array(Y, dtype=np.float32),
            np.stack(P).astype(np.float32), np.stack(C).astype(np.float32))


def _forward(m, x, p, ctx, input_dim, phys_prior):
    if phys_prior:
        return m(x, ctx=ctx)
    zin = torch.cat([x, p], dim=-1) if input_dim == 2 else x
    return m(zin)


def train(seed, X, Y, P, C, input_dim, phys_prior, phys_aux=0.0,
          phys_eol=True, phys_attn=True, long_data=None, phys_long=0.0,
          eol_norm=0.0, tag=""):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=input_dim,
                        window_size=X.shape[1], output_len=1, readout="last",
                        phys_prior=phys_prior, phys_eol=phys_eol,
                        phys_attn=phys_attn).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    Xt, Yt, Pt, Ct = (torch.tensor(a).to(DEV) for a in (X, Y, P, C))
    n = len(Xt)
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(n, device=DEV)
        tot, cnt = 0.0, 0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            x, y, p, c = Xt[idx], Yt[idx], Pt[idx], Ct[idx]
            tgt = ztarget(y, x)[0]
            pred = _forward(m, x, p, c, input_dim, phys_prior)
            loss = (pred.squeeze(-1) - tgt).abs().mean()
            if phys_aux > 0 and m.last_rate is not None:
                # Identify the physical rate from the observed irreversible
                # one-step drop.  Without this the rate and the z head are
                # collinear and the main loss cannot pin k.
                xl = x[:, -1, 0]
                dpos = torch.relu(xl - y)
                wstd = x[:, :, 0].std(dim=1, unbiased=True) + EPS
                loss = loss + phys_aux * (
                    (m.last_rate.squeeze(-1) - dpos).abs() / wstd).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            cnt += len(idx)
        if phys_long > 0 and long_data is not None and m.phys_prior_module is not None:
            # Long-horizon objective on the training cells: anchor at 50% of
            # life, integrate the physical law to 90%, and match the observed
            # tail.  Only k receives a gradient from this term; the one-step
            # main loss continues to train the network.
            k = torch.nn.functional.softplus(m.phys_prior_module.k_log)
            ll, lc = 0.0, 0
            for q0, qref, tail in long_data:
                q = torch.tensor(qref, dtype=torch.float32, device=DEV)
                for t in range(len(tail)):
                    u = torch.clamp((q0 - q) / max(q0 - eol_norm, 1e-6),
                                    0.0, 0.999)
                    q = q0 - (q0 - q) * torch.exp(k * (1.0 + u * u))
                    ll = ll + (q - tail[t]).abs()
                lc += len(tail)
            opt.zero_grad()
            (phys_long * ll / lc).backward()
            opt.step()
        if (ep + 1) % 10 == 0:
            print(f"    {tag} seed {seed:2d} epoch {ep + 1:3d}  "
                  f"loss {tot / cnt:.4f}", flush=True)
    return m


@torch.no_grad()
def rollout(m, caps, feats, ctx, test_cell, W, lo_c, hi_c, lo_i, hi_i,
            input_dim, phys_prior, roll_frac, roll_start=None,
            roll_steps=None):
    """Capacity self-fed; IR is true but only the concat arm consumes it."""
    m.eval()
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    first = (int(roll_start) if roll_start is not None
             else int(len(seq) * roll_frac))
    last = (len(seq) if roll_steps is None
            else min(len(seq), first + int(roll_steps)))
    hist = [float(v) for v in seq[first - W:first]]
    preds, truths = [], []
    c = torch.tensor(ctx[None, :]).to(DEV)
    for i in range(first, last):
        win = np.asarray(hist[-W:], dtype=np.float32)
        pwin = ir[i - W:i].astype(np.float32)
        x = torch.tensor(win[None, :, None]).to(DEV)
        p = torch.tensor(pwin[None, :, None]).to(DEV)
        wmean = float(win.mean())
        wstd = float(window_std(win)) + EPS
        z = float(_forward(m, x, p, c, input_dim, phys_prior).squeeze())
        y = z * wstd + wmean
        preds.append(y)
        truths.append(float(seq[i]))
        hist.append(y)
    return np.asarray(preds), np.asarray(truths), first


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="calce", choices=("calce", "nasa"))
    ap.add_argument("--arms", default="A_main,C_concat,P_prior")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--sp", type=int, default=None,
                    help="start point; defaults to the smallest SP")
    ap.add_argument("--life-frac", type=float, default=0.9)
    ap.add_argument("--roll-frac", type=float, default=0.9)
    ap.add_argument("--roll-sp", action="store_true",
                    help="start the rollout at SP instead of a life fraction")
    ap.add_argument("--roll-steps", type=int, default=100,
                    help="maximum autoregressive horizon from the start")
    ap.add_argument("--phys-aux", type=float, default=0.5,
                    help="weight of the physical-rate supervision")
    ap.add_argument("--phys-long", type=float, default=0.0,
                    help="weight of the long-horizon training-cell objective")
    ap.add_argument("--no-eol", action="store_true",
                    help="disable the EOL acceleration factor")
    ap.add_argument("--no-attn", action="store_true",
                    help="disable the physical query bias in the exchange")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--out", default=os.path.join(
        HERE, "results", "phys_prior.json"))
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
    sp = int(a.sp) if a.sp is not None else int(min(sps))
    phys_eol = not a.no_eol
    phys_attn = not a.no_attn
    eol_norm = float((eol_ah - lo_c) / (hi_c - lo_c + EPS))
    long_data = []
    for c in train_cells:
        s = (caps[c] - lo_c) / (hi_c - lo_c + EPS)
        aa = int(len(s) * 0.5)
        ee = int(len(s) * 0.9)
        long_data.append((float(s[0]), float(s[aa]),
                          torch.tensor(s[aa + 1:ee], dtype=torch.float32,
                                       device=DEV)))
    th = (eol_ah - lo_c) / (hi_c - lo_c + EPS)
    print(f"{a.dataset.upper()}  test cell {test_cell}  W={W}  SP={sp}  "
          f"seeds {a.seed_start}..{a.seeds}  arms {selected}", flush=True)

    Xtr, Ytr, Ptr, Ctr = windows_ctx(
        caps, feats, train_cells, lo_c, hi_c, lo_i, hi_i, W, eol_ah,
        life_frac=a.life_frac)
    Xsp, Ysp, Psp, Csp = windows_ctx(
        caps, feats, [test_cell], lo_c, hi_c, lo_i, hi_i, W, eol_ah,
        max_cycle=sp, life_frac=a.life_frac)
    X = np.vstack([Xtr, Xsp])
    Y = np.concatenate([Ytr, Ysp])
    P = np.vstack([Ptr, Psp])
    C = np.vstack([Ctr, Csp])
    test_ctx = np.array([
        (caps[test_cell][0] - lo_c) / (hi_c - lo_c + EPS),
        (eol_ah - lo_c) / (hi_c - lo_c + EPS)], dtype=np.float32)
    print(f"train windows {len(X)}  ({len(Xtr)} from train cells, "
          f"{len(Xsp)} before SP)  test ctx {test_ctx}", flush=True)
    roll_start = sp if a.roll_sp else None
    print(f"rollout start: {'SP=' + str(sp) if a.roll_sp else str(a.roll_frac) + ' of life'}",
          flush=True)

    HORIZONS = (10, 20, 50, 100)
    out = {}
    for arm in selected:
        input_dim, phys_prior = ARMS[arm]
        per_seed = []
        for seed in range(a.seed_start, a.seeds + 1):
            m = train(seed, X, Y, P, C, input_dim, phys_prior,
                      phys_aux=a.phys_aux, phys_eol=phys_eol,
                      phys_attn=phys_attn, long_data=long_data,
                      phys_long=a.phys_long, eol_norm=eol_norm, tag=arm)
            if a.save_ckpt:
                os.makedirs(a.save_ckpt, exist_ok=True)
                torch.save({"state_dict": m.state_dict(), "arm": arm,
                            "seed": seed, "input_dim": input_dim,
                            "phys_prior": phys_prior,
                            "phys_eol": phys_eol, "phys_attn": phys_attn},
                           os.path.join(a.save_ckpt, f"{arm}_seed{seed}.pt"))
            pred, truth, first = rollout(
                m, caps, feats, test_ctx, test_cell, W, lo_c, hi_c, lo_i,
                hi_i, input_dim, phys_prior, a.roll_frac,
                roll_start=roll_start, roll_steps=a.roll_steps)
            n = len(pred)
            hs = [k for k in HORIZONS if k <= n]
            if n not in hs:
                hs.append(n)
            hres = {}
            for k in hs:
                p, t = pred[:k], truth[:k]
                den = np.sum((t - t.mean()) ** 2)
                hres[str(k)] = {
                    "mae": float(np.mean(np.abs(p - t))),
                    "r2": (float(1 - np.sum((t - p) ** 2) / den)
                           if den > 1e-12 else float("nan")),
                    "ae": abs(true_rul(t, th) - true_rul(p, th)),
                }
            freeze_step = None
            for i in range(10, n + 1):
                w = pred[i - 10:i]
                if np.std(w) < 1e-3 or (len(w) > 1
                                        and np.max(np.abs(np.diff(w))) < 1e-4):
                    freeze_step = i
                    break
            err = np.abs(pred - truth)
            idx = np.where(err > 0.05)[0]
            err_step = int(idx[0]) + 1 if len(idx) else None
            extra = ""
            if phys_prior:
                extra = (f"  k {float(torch.nn.functional.softplus(m.phys_prior_module.k_log).detach()):.5f}")
            line = "  ".join(f"k={k}:{hres[str(k)]['mae']:.4f}" for k in hs)
            print(f"  {arm:9s} seed {seed:2d}  {line}  freeze@{freeze_step}  "
                  f"err@0.05@{err_step}{extra}", flush=True)
            per_seed.append({"seed": seed, "horizons": hres,
                             "freeze_step": freeze_step, "err_step": err_step,
                             "pred": pred.tolist(), "truth": truth.tolist()})
        agg = {}
        for hk in sorted({k for s in per_seed for k in s["horizons"]}, key=int):
            vals = [s["horizons"][hk]["mae"] for s in per_seed
                    if hk in s["horizons"]]
            agg[hk] = float(np.mean(vals))
        rows = {"seeds": list(range(a.seed_start, a.seeds + 1)),
                "roll_start": first,
                "per_seed": per_seed,
                "mae_by_horizon": agg,
                "freeze_seeds": sum(1 for s in per_seed
                                    if s["freeze_step"] is not None)}
        out[arm] = rows
        line = "  ".join(f"k={k}:{v:.4f}" for k, v in agg.items())
        print(f"  {arm}: {line}  freeze {rows['freeze_seeds']}/{len(per_seed)}\n",
              flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"dataset": a.dataset, "sp": sp, "life_frac": a.life_frac,
                   "roll_frac": a.roll_frac,
                   "roll_start_mode": "sp" if a.roll_sp else "frac",
                   "test_ctx": test_ctx.tolist(),
                   "arms": out}, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()