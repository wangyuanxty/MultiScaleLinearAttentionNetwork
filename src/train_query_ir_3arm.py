"""Three-arm comparison: is it the information, or the coupling?

Arm A  main model     : capacity input only, no IR anywhere.
Arm C  concat control : capacity and IR as a 2-channel input, no coupling.
                        This is the equal-information control.
Arm B  query coupling : capacity input only; IR enters the exchange query as
                        q = W_q vec(S_c) + W_ir IR_last.

A vs C asks whether the IR channel carries usable information at all.
C vs B asks whether routing that same information through the query beats
putting it in the input.  Comparing A with B alone confounds the two, because
B differs from A in both information and mechanism.

Target space (per-window z-score of capacity), readout, optimizer budget,
seeds and evaluation are identical across arms; only the arm definition in
ARMS changes.

Writes src/results/query_ir_3arm.json by default.

Usage: python src/train_query_ir_3arm.py [--seeds 10]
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

from gdn_model import build_gdn_model                            # noqa: E402
from eval_multiseed import true_rul                              # noqa: E402
from train_per_sp import window_std                              # noqa: E402
from test_physics_ir_seeds import load_data, EPS, DEV, IR_IDX    # noqa: E402
from train_query_ir import windows, ztarget                       # noqa: E402

EPOCHS, BATCH, LR = 100, 64, 1e-3

# arm -> (input_dim, query_ir, receives_ir)
# arm -> (input_dim, query_ir, gate_ir)
ARMS = {
    "A_main":      (1, False, False),
    "C_concat_ir": (2, False, False),
    "B_query_ir":  (1, True,  False),
    # Both routes carry the same IR information: the channel is concatenated
    # to the input AND projected into the exchange query.  D vs C isolates
    # what the extra query path adds on top of the input path.
    "D_both":      (2, True,  False),
    # E: IR multiplicatively gates the attention output of the exchange; the
    # query itself is untouched.
    "E_gate":      (1, False, True),
    # F: same gate, but the physical form g = sigmoid(a*rel_growth + b) with
    # two parameters instead of a free linear layer over the whole window.
    "F_gate_phys": (1, False, "phys"),
    # G: same two-parameter gate, but the physical input is the growth
    # relative to the window's first sample rather than to its mean.
    "G_gate_phys0": (1, False, "phys0"),
    # H: two-parameter gate driven by the SEI sqrt(t) growth fitted over the
    # whole window, so no interior sample is discarded.
    "H_gate_physrt": (1, False, "physrt"),
    # I: gate driven by four physical descriptors of the whole IR window
    # (level, recent deviation, sqrt-t growth, block contrast).
    "I_gate_physfeat": (1, False, "physfeat"),
    # J: control with no IR at all -- a learnable per-branch residual scale.
    "J_gate_const": (1, False, "const"),
    # B2: query modulation with the IR term started as a small perturbation
    # (lam = softplus(-2.25) ~ 0.1) instead of dominating the query.
    "B2_query_scaled": (1, "scaled", False),
    # K: gate driven by the recovery signature (resistance below its own
    # recent trend), the physical marker of regeneration.
    "K_gate_recov": (1, False, "recov"),
    # L: recovery-conditioned query (signed, one learned direction).
    "L_qrecov": (1, "qrecov", False),
}


def _forward(m, x, p, input_dim, query_ir, gate_ir=False, phys_decay=False):
    """One forward pass for any arm. x is capacity-only (B, W, 1).

    input_dim and the IR placement are independent: D uses both routes at
    once, and E gates the exchange rather than shifting the query."""
    zin = torch.cat([x, p], dim=-1) if input_dim == 2 else x
    return m(zin, phys=p) if (query_ir or gate_ir or phys_decay) else m(zin)


def train(seed, X, Y, P, input_dim, query_ir, gate_ir=False, aux_ir=0.0,
          abs_target=False, lam0=0.1, phys_decay=False, shuffle_ir=False,
          ir_temp=False, tag=""):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build_gdn_model(multiscale=True, stage_query=True, input_dim=input_dim,
                        window_size=X.shape[1], output_len=1, readout="last",
                        query_ir=query_ir, gate_ir=gate_ir,
                        aux_ir=(aux_ir > 0), lam0=lam0,
                        use_physics=phys_decay, ir_temp=ir_temp).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    if shuffle_ir:
        # Control: the training IR windows keep their distribution but lose
        # their correspondence to the capacity window they are paired with.
        rng = np.random.RandomState(seed + 999)
        P = P[rng.permutation(len(P))]
    Xt, Yt, Pt = (torch.tensor(a).to(DEV) for a in (X, Y, P))
    Dt = torch.tensor(P[:, -1, 0] - P[:, 0, 0]).to(DEV)  # IR change over the window
    n = len(Xt)
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(n, device=DEV)
        tot, cnt = 0.0, 0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            x, y, p = Xt[idx], Yt[idx], Pt[idx]
            tgt = y if abs_target else ztarget(y, x)[0]
            pred = _forward(m, x, p, input_dim, query_ir, gate_ir, phys_decay)
            loss = (pred.squeeze(-1) - tgt).abs().mean()
            if aux_ir > 0:
                aux = (m.last_aux.squeeze(-1) - Dt[idx]).abs().mean()
                loss = loss + aux_ir * aux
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
def evaluate(m, caps, feats, test_cell, sp, W, lo_c, hi_c, lo_i, hi_i,
             input_dim, query_ir, gate_ir=False, start=None,
             abs_target=False, phys_decay=False):
    m.eval()
    seq = (caps[test_cell] - lo_c) / (hi_c - lo_c + EPS)
    ir = (feats[test_cell][:, IR_IDX] - lo_i) / (hi_i - lo_i + EPS)
    X, P, wmean, wstd = [], [], [], []
    first = sp if start is None else start
    for i in range(first, len(seq)):
        win = seq[i - W:i]
        X.append(win[:, None])
        P.append(ir[i - W:i, None])
        wmean.append(float(win.mean()))
        wstd.append(window_std(win) + EPS)
    x = torch.tensor(np.stack(X).astype(np.float32)).to(DEV)
    p = torch.tensor(np.stack(P).astype(np.float32)).to(DEV)
    z = _forward(m, x, p, input_dim, query_ir, gate_ir, phys_decay).squeeze(-1).cpu().numpy()
    pred = z if abs_target else z * np.array(wstd) + np.array(wmean)
    truth = seq[first:]
    n = min(len(truth), len(pred))
    truth, pred = truth[:n], pred[:n]
    mae = float(np.mean(np.abs(pred - truth)))
    r2 = float(1 - np.sum((truth - pred) ** 2)
               / np.sum((truth - truth.mean()) ** 2))
    return mae, r2, pred, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma-separated subset of: " + ", ".join(ARMS))
    ap.add_argument("--out", default=os.path.join(
        HERE, "results", "query_ir_3arm.json"))
    ap.add_argument("--save-ckpt", default="",
                    help="directory to write {arm}_seed{seed}.pt into")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="subsample train-cell windows (low-data regime)")
    ap.add_argument("--abs-target", action="store_true",
                    help="train and decode in absolute capacity space")
    ap.add_argument("--aux-ir", type=float, default=0.0,
                    help="weight of the training-only delta-IR auxiliary loss")
    ap.add_argument("--life-frac", type=float, default=1.0,
                    help="train on the first f of each life; evaluate the tail")
    ap.add_argument("--dataset", default="calce", choices=("calce", "nasa"))
    ap.add_argument("--ir-temp", action="store_true",
                    help="learnable softmax temperature in the exchange")
    ap.add_argument("--shuffle-ir", action="store_true",
                    help="permute training IR windows: correspondence control")
    ap.add_argument("--phys-decay", action="store_true",
                    help="IR modulates the recurrent decay inside every layer")
    ap.add_argument("--lam0", type=float, default=0.1,
                    help="initial scale of the IR term in the scaled query")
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

    Xtr, Ytr, Ptr = windows(caps, feats, train_cells, lo_c, hi_c, lo_i, hi_i, W,
                            life_frac=a.life_frac)
    Xsp, Ysp, Psp = windows(caps, feats, [test_cell], lo_c, hi_c, lo_i, hi_i, W,
                            max_cycle=sp, life_frac=a.life_frac)
    if a.train_frac < 1.0:
        rng = np.random.RandomState(a.seed_start + 123)
        keep = rng.choice(len(Xtr), int(len(Xtr) * a.train_frac), replace=False)
        Xtr, Ytr, Ptr = Xtr[keep], Ytr[keep], Ptr[keep]
    eval_start = (int(len(caps[test_cell]) * a.life_frac)
                  if a.life_frac < 1.0 else None)
    X = np.vstack([Xtr, Xsp])
    Y = np.concatenate([Ytr, Ysp])
    P = np.vstack([Ptr, Psp])
    print(f"train windows {len(X)}  ({len(Xtr)} from train cells, "
          f"{len(Xsp)} before SP)", flush=True)

    out = {}
    for arm in selected:
        input_dim, query_ir, gate_ir = ARMS[arm]
        maes, r2s, aes = [], [], []
        for seed in range(a.seed_start, a.seeds + 1):
            m = train(seed, X, Y, P, input_dim, query_ir, gate_ir,
                      a.aux_ir, abs_target=a.abs_target, lam0=a.lam0,
                      phys_decay=a.phys_decay, shuffle_ir=a.shuffle_ir,
                      ir_temp=a.ir_temp, tag=arm)
            if a.save_ckpt:
                os.makedirs(a.save_ckpt, exist_ok=True)
                sd = {k: v for k, v in m.state_dict().items()
                      if not k.startswith("head_delta_ir")}
                torch.save({"state_dict": sd, "arm": arm,
                            "seed": seed, "input_dim": input_dim,
                            "query_ir": query_ir, "gate_ir": gate_ir},
                           os.path.join(a.save_ckpt, f"{arm}_seed{seed}.pt"))
            mae, r2, pred, truth = evaluate(
                m, caps, feats, test_cell, sp, W, lo_c, hi_c, lo_i, hi_i,
                input_dim, query_ir, gate_ir, start=eval_start,
                abs_target=a.abs_target, phys_decay=a.phys_decay)
            maes.append(mae)
            r2s.append(r2)
            aes.append(abs(true_rul(truth, th) - true_rul(pred, th)))
            print(f"  {arm:12s} seed {seed:2d}  MAE {mae:.4f}  "
                  f"R2 {r2:.4f}  AE {aes[-1]:.0f}", flush=True)
        out[arm] = {
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else None,
            "r2_mean": float(np.mean(r2s)),
            "ae_mean": float(np.mean(aes)),
        }
        print(f"  {arm}: MAE {out[arm]['mae_mean']:.4f}  "
              f"R2 {out[arm]['r2_mean']:.4f}  AE {out[arm]['ae_mean']:.1f}\n",
              flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"sp": sp, "seeds": a.seeds, "arms": out}, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
