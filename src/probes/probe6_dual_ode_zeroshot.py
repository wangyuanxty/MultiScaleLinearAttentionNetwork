"""Probe 6 (non-destructive): Zero-shot (train-only) Two-Mechanism Closed-Form Degradation Law
(Concave sqrt(t) SEI + Convex Exponential Knee) across ALL 5 datasets.

Law (a >= 0, k >= 0, c >= 0):
    L(t0 + h) = L0 + a * (sqrt(t0 + h) - sqrt(t0)) + (expm1(k * h) / k) * (k * L0 + c)

Strict ZERO-SHOT protocol: test[:sp] is NEVER used in training, fitting, or scaling!
Compares:
  1. Linear (OLS on test[sp-W:sp])
  2. PosODE_Global (2p: k>0, c>0)
  3. SgnODE_Global (2p: signed k, c>0)
  4. DualODE_Global (3p: a>=0, k>=0, c>=0)
  5. DualODE_MLP4 (0-GDN 4-feat [w[-1], L0, slope, std] MLP ~150p -> (da, dk, dc))
  6. DualODE_GDN_Fused (d=32, L=2, 0% dead code: post-StageQuery h_fused -> BOTH (da,dk,dc) & r_pred)

Uniform evaluation: FULL MAE, H_mid MAE, discrete crossing rate, AND exact bisection analytical AE.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
OUT_DIR = SRC / "probes" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))

from fast_scans import patch_gdn                            # noqa: E402
from gdn_model import build_gdn_model                       # noqa: E402
from make_figures import load_series                        # noqa: E402
from train_calce_direct_fade import first_crossing, score   # noqa: E402

patch_gdn()

EPS = 1e-6
DATASETS = [
    ("calce", 500, 300),
    ("tju", 200, 300),
    ("nasa", 50, 100),
    ("panasonic", 300, 300),
    ("gotion", 450, 300),
]
SEEDS = (1, 2, 3)


def gdn_forward_fused(base: nn.Module, x: torch.Tensor):
    """Exact StageQuery forward pass returning (r_pred, h_fused) with ZERO dead code and ZERO hooks."""
    B, L, _ = x.shape
    outs = [b.init_proj(x) for b in base.branches]
    L_patch = max(h.size(1) for h in outs)
    for layer_idx in range(len(base.branches[0].layers)):
        S_c = None
        new_outs = []
        for i, (b, h) in enumerate(zip(base.branches, outs)):
            if i == 2:
                h_new, S_c = b.apply_layer(h, layer_idx, None, return_state=True)
            else:
                h_new = b.apply_layer(h, layer_idx, None)
            new_outs.append(h_new)
        outs = new_outs
        if layer_idx < len(base.cross_stage):
            aligned = []
            for h in outs:
                if h.size(1) < L_patch:
                    reps = math.ceil(L_patch / h.size(1))
                    h = h.repeat(1, reps, 1)[:, :L_patch, :]
                aligned.append(h)
            S_flat = S_c.reshape(S_c.size(0), -1)
            h_f, h_m = base.cross_stage[layer_idx](
                S_flat, aligned[0], aligned[1], None, None, None
            )
            outs = [h_f, h_m, aligned[2]]
    outs = [b.restore_len(h, L) for b, h in zip(base.branches, outs)]
    h_c = outs[2].mean(dim=1, keepdim=True).expand(-1, L, -1)
    fused = torch.cat([outs[0][:, :L, :], outs[1][:, :L, :], h_c], dim=-1)
    h_pooled = fused[:, -1, :] if base.readout == "last" else fused.mean(dim=1)
    r_pred = base.head_cap(h_pooled).squeeze(-1)
    return r_pred, h_pooled


def dual_loss_traj(t0: torch.Tensor, L0: torch.Tensor, h: torch.Tensor,
                   a: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Two-mechanism closed-form law: SEI sqrt(t) + exponential knee."""
    sei = a * (torch.sqrt((t0 + h).clamp_min(0.0)) - torch.sqrt(t0.clamp_min(0.0)))
    k_safe = k.clamp_min(1e-6)
    kh = (k_safe * h).clamp_max(15.0)
    exp_part = (torch.expm1(kh) / k_safe) * (k_safe * L0 + c)
    return L0 + sei + exp_part


def sgn_loss_traj(L0: torch.Tensor, h: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Signed-k ODE: dL/dt = k*L + c with k in R."""
    small = k.abs() < 1e-6
    k_nz = torch.where(small, torch.ones_like(k), k)
    kh = (k_nz * h).clamp(-15.0, 15.0)
    exp_val = L0 + (torch.expm1(kh) / k_nz) * (k_nz * L0 + c)
    lin_val = L0 + c * h
    return torch.where(small, lin_val, exp_val)


def dual_rul_bisect(t0: float, L0: float, L_eol: float,
                    a: float, k: float, c: float,
                    hi_init: float = 10000.0, iters: int = 36) -> float:
    """Exact unique root h* solving dual_loss_traj(t0, L0, h*) = L_eol."""
    if L_eol <= L0:
        return 0.0

    def f(h: float) -> float:
        sei = a * (math.sqrt(t0 + h) - math.sqrt(t0))
        ks = max(k, 1e-6)
        kh = min(ks * h, 15.0)
        return L0 + sei + (math.expm1(kh) / ks) * (ks * L0 + c) - L_eol

    lo, hi = 0.0, hi_init
    while f(hi) < 0.0 and hi < 1e6:
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sgn_rul_exact(L0: float, L_eol: float, k: float, c: float) -> float | None:
    if L_eol <= L0:
        return 0.0
    dL = L_eol - L0
    if abs(k) < 1e-6:
        return dL / max(c, 1e-8)
    ratio = 1.0 + k * dL / max(k * L0 + c, 1e-8)
    if ratio <= 0.0:
        return None
    return math.log(ratio) / k


def fit_global(mode: str, t0_t: torch.Tensor, L0_t: torch.Tensor, q0_t: torch.Tensor,
               h_t: torch.Tensor, qt_t: torch.Tensor, mk_t: torch.Tensor,
               steps: int = 500) -> dict:
    dev = L0_t.device
    if mode == "pos":
        log_k = nn.Parameter(torch.tensor(math.log(0.002), device=dev))
        log_c = nn.Parameter(torch.tensor(math.log(0.0005), device=dev))
        opt = torch.optim.Adam([log_k, log_c], lr=0.05)
        for _ in range(steps):
            k = torch.exp(log_k.clamp(-13.0, -2.0))
            c = torch.exp(log_c.clamp(-14.0, -2.0))
            pred = q0_t - dual_loss_traj(t0_t, L0_t, h_t, torch.zeros_like(k), k, c)
            loss = ((pred - qt_t).abs() * mk_t).sum() / mk_t.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        return {"a": 0.0, "k": float(torch.exp(log_k.detach().clamp(-13.0, -2.0))),
                "c": float(torch.exp(log_c.detach().clamp(-14.0, -2.0)))}
    if mode == "sgn":
        k_p = nn.Parameter(torch.tensor(0.0005, device=dev))
        log_c = nn.Parameter(torch.tensor(math.log(0.001), device=dev))
        opt = torch.optim.Adam([
            {"params": [k_p], "lr": 0.0003},
            {"params": [log_c], "lr": 0.05},
        ])
        for _ in range(steps):
            k = k_p.clamp(-0.02, 0.02)
            c = torch.exp(log_c.clamp(-14.0, -1.0))
            pred = q0_t - sgn_loss_traj(L0_t, h_t, k, c)
            loss = ((pred - qt_t).abs() * mk_t).sum() / mk_t.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        return {"a": 0.0, "k": float(k_p.detach().clamp(-0.02, 0.02)),
                "c": float(torch.exp(log_c.detach().clamp(-14.0, -1.0)))}
    if mode == "dual":
        log_a = nn.Parameter(torch.tensor(math.log(0.005), device=dev))
        log_k = nn.Parameter(torch.tensor(math.log(0.001), device=dev))
        log_c = nn.Parameter(torch.tensor(math.log(0.0002), device=dev))
        opt = torch.optim.Adam([log_a, log_k, log_c], lr=0.05)
        for _ in range(steps):
            a = torch.exp(log_a.clamp(-14.0, 0.0))
            k = torch.exp(log_k.clamp(-13.0, -2.0))
            c = torch.exp(log_c.clamp(-14.0, -2.0))
            pred = q0_t - dual_loss_traj(t0_t, L0_t, h_t, a, k, c)
            loss = ((pred - qt_t).abs() * mk_t).sum() / mk_t.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        return {
            "a": float(torch.exp(log_a.detach().clamp(-14.0, 0.0))),
            "k": float(torch.exp(log_k.detach().clamp(-13.0, -2.0))),
            "c": float(torch.exp(log_c.detach().clamp(-14.0, -2.0))),
        }
    raise ValueError(mode)


def eval_curve(pred_ah: np.ndarray, truth_ah: np.ndarray, threshold: float,
               sp: int, h_mid: int, rul_hat: float | None) -> dict:
    full = score(pred_ah, truth_ah, threshold, first_cycle=sp + 1)
    hm = min(h_mid, len(truth_ah))
    mid = score(pred_ah[:hm], truth_ah[:hm], threshold, first_cycle=sp + 1)
    true_eol = full["true_eol_cycle"]
    ana_eol = None if rul_hat is None else float(sp + rul_hat)
    ana_ae = None if (ana_eol is None or true_eol is None) else float(abs(ana_eol - true_eol))
    return {
        "full_mae": full["mae_ah"],
        "mid_mae": mid["mae_ah"],
        "disc_cross": full["pred_eol_cycle"] is not None,
        "disc_ae": full["ae"],
        "pred_eol_ana": ana_eol,
        "true_eol": true_eol,
        "ana_ae": ana_ae,
    }


class DualODEMLP4(nn.Module):
    def __init__(self, init_p: dict):
        super().__init__()
        self.log_a = nn.Parameter(torch.tensor(math.log(max(init_p["a"], 1e-6))))
        self.log_k = nn.Parameter(torch.tensor(math.log(max(init_p["k"], 1e-6))))
        self.log_c = nn.Parameter(torch.tensor(math.log(max(init_p["c"], 1e-6))))
        self.net = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f4: torch.Tensor):
        d = self.net(f4)
        a = torch.exp(self.log_a + 0.7 * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + 0.7 * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + 0.7 * torch.tanh(d[:, 2]))
        return a, k, c, d


class DualODEGDNFused(nn.Module):
    """Multi-scale GDN-2 (d=32, L=2) with 0% dead code: h_fused -> (a,k,c) + 1-step residual."""
    def __init__(self, base: nn.Module, init_p: dict, head_in: int):
        super().__init__()
        self.base = base
        self.log_a = nn.Parameter(torch.tensor(math.log(max(init_p["a"], 1e-6))))
        self.log_k = nn.Parameter(torch.tensor(math.log(max(init_p["k"], 1e-6))))
        self.log_c = nn.Parameter(torch.tensor(math.log(max(init_p["c"], 1e-6))))
        self.ode_head = nn.Linear(head_in, 3)
        nn.init.zeros_(self.ode_head.weight)
        nn.init.zeros_(self.ode_head.bias)

    def forward(self, x: torch.Tensor):
        r_pred, h_fused = gdn_forward_fused(self.base, x)
        d = self.ode_head(h_fused)
        a = torch.exp(self.log_a + 0.7 * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + 0.7 * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + 0.7 * torch.tanh(d[:, 2]))
        return r_pred, a, k, c, d


def run_one_ds(ds: str, sp: int, h_mid: int, device: torch.device) -> dict:
    caps, cells, test, width, _sps, threshold = load_series(ds)
    steps = len(caps[test]) - sp
    lo_tr = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    lo = min(lo_tr, threshold - 0.15 * (hi - lo_tr))
    unit = hi - lo + EPS
    th_norm = (threshold - lo) / unit

    # STRICT ZERO-SHOT: ONLY train cells! NEVER touch test[:sp]!
    n_h = 16
    xs, f4s, t0s, q0s, L0s, hs, qts, mks, r_tgts, wstds = [], [], [], [], [], [], [], [], [], []
    t_idx = np.arange(width, dtype=np.float64)
    for cell in cells:
        seq = (np.asarray(caps[cell], dtype=np.float64) - lo) / unit
        q_rm = np.maximum.accumulate(seq)
        for t in range(width - 1, len(seq) - 1):
            max_h = len(seq) - 1 - t
            w = seq[t - width + 1:t + 1]
            q0_v = float(q_rm[t])
            L0_v = max(q0_v - float(seq[t]), 0.0)
            slope = float(np.polyfit(t_idx, w, 1)[0])
            std_v = float(w.std(ddof=1)) + EPS
            h_arr = np.unique(np.round(np.geomspace(1, max(max_h, 1), n_h)).astype(np.int64))
            hp = np.ones(n_h, dtype=np.float32)
            qp = np.zeros(n_h, dtype=np.float32)
            mp = np.zeros(n_h, dtype=np.float32)
            for j, hv in enumerate(h_arr[:n_h]):
                hp[j] = float(hv)
                qp[j] = float(seq[t + hv])
                mp[j] = 1.0
            xs.append(w[:, None])
            f4s.append([float(w[-1]), L0_v, slope, std_v])
            t0s.append(float(t + 1))
            q0s.append(q0_v)
            L0s.append(L0_v)
            hs.append(hp)
            qts.append(qp)
            mks.append(mp)
            r_tgts.append(float(seq[t + 1] - seq[t]))
            wstds.append(std_v)

    x_t = torch.tensor(np.asarray(xs, dtype=np.float32), device=device)
    f4_raw = np.asarray(f4s, dtype=np.float32)
    f_mu, f_sg = f4_raw.mean(0, keepdims=True), f4_raw.std(0, keepdims=True) + 1e-6
    f4_t = torch.tensor(np.clip((f4_raw - f_mu) / f_sg, -5.0, 5.0), device=device)
    t0_t = torch.tensor(np.asarray(t0s, dtype=np.float32), device=device)
    q0_t = torch.tensor(np.asarray(q0s, dtype=np.float32), device=device)
    L0_t = torch.tensor(np.asarray(L0s, dtype=np.float32), device=device)
    h_t = torch.tensor(np.asarray(hs, dtype=np.float32), device=device)
    qt_t = torch.tensor(np.asarray(qts, dtype=np.float32), device=device)
    mk_t = torch.tensor(np.asarray(mks, dtype=np.float32), device=device)
    r_t = torch.tensor(np.asarray(r_tgts, dtype=np.float32), device=device)
    sd_t = torch.tensor(np.asarray(wstds, dtype=np.float32), device=device)

    # Test launch info (NEVER seen during training!)
    seq_te = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    q0_te = float(np.max(seq_te[:sp]))
    L0_te = max(q0_te - float(seq_te[sp - 1]), 0.0)
    L_eol_te = max(q0_te - th_norm, L0_te + 1e-6)
    truth_ah = np.asarray(caps[test][sp:sp + steps], dtype=np.float64)
    w_te_np = seq_te[sp - width:sp]
    slope_te = float(np.polyfit(t_idx, w_te_np, 1)[0])
    std_te = float(w_te_np.std(ddof=1)) + EPS
    f4_te = torch.tensor(np.clip((np.array([[float(w_te_np[-1]), L0_te, slope_te, std_te]], dtype=np.float32) - f_mu) / f_sg, -5.0, 5.0), device=device)
    w_te = torch.tensor(w_te_np[:, None], dtype=torch.float32, device=device)[None]
    h_ev = torch.arange(1, steps + 1, dtype=torch.float32, device=device)[None]

    print(f"\n=== Probe 6 (ZERO-SHOT): {ds.upper()} test={test} SP={sp} W={width} steps={steps} train_wins={len(x_t)} ===", flush=True)

    # 1. Linear
    hist_ah = np.asarray(caps[test][sp - width:sp], dtype=np.float64)
    sl, ic = np.polyfit(np.arange(width, dtype=np.float64), hist_ah, 1)
    pred_lin = sl * np.arange(width, width + steps, dtype=np.float64) + ic
    rul_lin = ((threshold - hist_ah[-1]) / sl) if sl < -1e-9 else None
    out_lin = eval_curve(pred_lin, truth_ah, threshold, sp, h_mid, rul_lin)

    # 2-4. Global ODEs
    res_glob = {}
    inits = {}
    for mode in ("pos", "sgn", "dual"):
        p = fit_global(mode, t0_t[:, None], L0_t[:, None], q0_t[:, None], h_t, qt_t, mk_t)
        inits[mode] = p
        with torch.no_grad():
            if mode == "sgn":
                Lp = sgn_loss_traj(torch.tensor([[L0_te]], device=device), h_ev,
                                   torch.tensor([[p["k"]]], device=device),
                                   torch.tensor([[p["c"]]], device=device)).squeeze(0).cpu().numpy()
                rul = sgn_rul_exact(L0_te, L_eol_te, p["k"], p["c"])
            else:
                Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                    torch.tensor([[L0_te]], device=device), h_ev,
                                    torch.tensor([[p["a"]]], device=device),
                                    torch.tensor([[p["k"]]], device=device),
                                    torch.tensor([[p["c"]]], device=device)).squeeze(0).cpu().numpy()
                rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, p["a"], p["k"], p["c"])
        pred_ah = (q0_te - Lp) * unit + lo
        res_glob[mode] = eval_curve(pred_ah, truth_ah, threshold, sp, h_mid, rul)
        res_glob[mode]["params"] = p

    # 5. DualODE_MLP4 (3 seeds)
    mlp_seeds = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = DualODEMLP4(inits["dual"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(80):
            a_p, k_p, c_p, d_p = model(f4_t)
            Lp = dual_loss_traj(t0_t[:, None], L0_t[:, None], h_t, a_p[:, None], k_p[:, None], c_p[:, None])
            qp = q0_t[:, None] - Lp
            loss = ((qp - qt_t).abs() * mk_t).sum() / mk_t.sum().clamp_min(1.0) * 10.0 + 0.05 * d_p.pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            ai, ki, ci, _ = model(f4_te)
            Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                torch.tensor([[L0_te]], device=device), h_ev,
                                ai[:, None], ki[:, None], ci[:, None]).squeeze(0).cpu().numpy()
            rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, float(ai), float(ki), float(ci))
        mlp_seeds[str(seed)] = eval_curve((q0_te - Lp) * unit + lo, truth_ah, threshold, sp, h_mid, rul)

    # 6. DualODE_GDN_Fused (d=32, L=2, 0% dead code, 3 seeds)
    gdn_seeds = {}
    n = len(x_t)
    bs = 512
    epochs = 35
    for seed in SEEDS:
        t0_wall = time.time()
        torch.manual_seed(seed)
        base = build_gdn_model(
            multiscale=True, stage_query=True, input_dim=1,
            window_size=width, output_len=1, readout="last",
            d_model=32, num_layers=2, num_heads=4, head_dim=8,
        ).to(device)
        model = DualODEGDNFused(base, inits["dual"], head_in=96).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        gen = torch.Generator(device=device).manual_seed(seed)
        model.train()
        for _ in range(epochs):
            for idx in torch.randperm(n, generator=gen, device=device).split(bs):
                r_p, a_p, k_p, c_p, d_p = model(x_t[idx])
                Lp = dual_loss_traj(t0_t[idx, None], L0_t[idx, None], h_t[idx],
                                    a_p[:, None], k_p[:, None], c_p[:, None])
                qp = q0_t[idx, None] - Lp
                ode_l = ((qp - qt_t[idx]).abs() * mk_t[idx]).sum() / mk_t[idx].sum().clamp_min(1.0)
                res_tgt = (r_t[idx] / sd_t[idx]).clamp(-5.0, 5.0)
                res_l = (r_p - res_tgt).abs().mean()
                loss = ode_l * 10.0 + 0.2 * res_l + 0.05 * d_p.pow(2).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            _, ai, ki, ci, _ = model(w_te)
            Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                torch.tensor([[L0_te]], device=device), h_ev,
                                ai[:, None], ki[:, None], ci[:, None]).squeeze(0).cpu().numpy()
            rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, float(ai), float(ki), float(ci))
        ev = eval_curve((q0_te - Lp) * unit + lo, truth_ah, threshold, sp, h_mid, rul)
        ev["sec"] = round(time.time() - t0_wall, 1)
        gdn_seeds[str(seed)] = ev

    def agg(sd: dict):
        aes = [v["ana_ae"] for v in sd.values() if v["ana_ae"] is not None]
        return {
            "full_mae_mean": float(np.mean([v["full_mae"] for v in sd.values()])),
            "full_mae_std": float(np.std([v["full_mae"] for v in sd.values()])),
            "mid_mae_mean": float(np.mean([v["mid_mae"] for v in sd.values()])),
            "ana_ae_mean": float(np.mean(aes)) if aes else None,
            "disc_cross": int(sum(v["disc_cross"] for v in sd.values())),
        }

    mlp_a = agg(mlp_seeds)
    gdn_a = agg(gdn_seeds)
    print(f"  Linear          : FULL={out_lin['full_mae']:.5f} MID={out_lin['mid_mae']:.5f} anaAE={out_lin['ana_ae']}", flush=True)
    for m in ("pos", "sgn", "dual"):
        v = res_glob[m]
        print(f"  {m.upper():6s} Global   : FULL={v['full_mae']:.5f} MID={v['mid_mae']:.5f} anaAE={v['ana_ae']} params={v['params']}", flush=True)
    print(f"  DualODE_MLP4    : FULL={mlp_a['full_mae_mean']:.5f}±{mlp_a['full_mae_std']:.5f} MID={mlp_a['mid_mae_mean']:.5f} anaAE={mlp_a['ana_ae_mean']} cross={mlp_a['disc_cross']}/3", flush=True)
    print(f"  DualODE_GDN_Fusd: FULL={gdn_a['full_mae_mean']:.5f}±{gdn_a['full_mae_std']:.5f} MID={gdn_a['mid_mae_mean']:.5f} anaAE={gdn_a['ana_ae_mean']} cross={gdn_a['disc_cross']}/3", flush=True)
    return {
        "dataset": ds, "sp": sp, "h_mid": h_mid, "steps": steps,
        "linear": out_lin, "global": res_glob,
        "dual_mlp4": {"summary": mlp_a, "seeds": mlp_seeds},
        "dual_gdn_fused": {"summary": gdn_a, "seeds": gdn_seeds},
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Probe 6 (Zero-Shot Dual-Mechanism ODE, 5 datasets) on {device}", flush=True)
    out = {ds: run_one_ds(ds, sp, hm, device) for ds, sp, hm in DATASETS}
    path = OUT_DIR / "probe6_dual_ode_zeroshot.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path}", flush=True)


if __name__ == "__main__":
    main()
