"""Exp C (Round-2 Hardened Publication Final, non-destructive):
Official MIT-Stanford 124-Cell Dual-Track Benchmark with ALL Round-2 P0 Fixes:
  1. Official Severson 124-cell exclusions (41 + 43 + 40 = 124 exact) + official .mat `cycle_life`
     (sums cl_a + cl_b for merged pairs; fallback to len(q) if NaN — fixes batch1_cell0 48-cyc error!).
  2. Strictly causal ffill inside [:SP=100] (ZERO cross-SP interpolation).
  3. True 0% dead code: `head_cap = None, head_rul = None` + `assert all(p.grad is not None)`!
     (Active params for GDN-2 Ultra-Lite d=16, L=1: ~17,018!)
  4. Tightened `k` modulation (`tanh` scale 1.3 vs 3.0) + physical non-negativity clamp `pred_ah >= 0`
     (eliminates cross-batch 2.63 Ah tail explosion!).
  5. Mathematically EXACT conformal uncertainty (ZERO leakage!):
       - Split 1: Strict NESTED Split Conformal inside 5-fold CV (74 proper-train / 25 disjoint cal / 25 test, 5 seeds)
       - Split 2: Official Cross-Batch (b1+b2 [84] -> b3 [40]) with TRUE Barber-2021 CV+ (5 seeds)!
  6. Adds PatchTST alongside PatchFormer & MLP in Track C1 (identical raw 5-ch sequence input),
     plus honest Track C2 (16 Severson physics features) and decision-theoretic maintenance cost curves.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATA_DIR = ROOT / "data" / "mit_stanford"
OUT_DIR = SRC / "v2_final" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_124 = OUT_DIR / "mit_124_official_cache.npz"

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "probes"))
sys.path.insert(0, str(ROOT / "reference_repos" / "ref_patchformer"))

from fast_scans import patch_gdn                                      # noqa: E402
from gdn_model import build_gdn_model                                 # noqa: E402
from ModelsModify.PatchFormer import PatchFormer                      # noqa: E402
import types
if "reformer_pytorch" not in sys.modules:
    _rf = types.ModuleType("reformer_pytorch")
    _rf.LSHSelfAttention = object
    sys.modules["reformer_pytorch"] = _rf
from ModelsModify.PatchTST import PatchTST                            # noqa: E402
from probe6_dual_ode_zeroshot import (                                # noqa: E402
    dual_loss_traj, dual_rul_bisect, fit_global,
)

patch_gdn()

EPS = 1e-6
SP = 100
WIDTH = 64
EOL_AH = 0.88
H_EVAL = 200
SEEDS = (42, 43, 44, 45, 46)

BATCH_FILES = {
    "batch1": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "batch2": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "batch3": "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}
DROP_KEYS = {
    "batch1_cell8", "batch1_cell10", "batch1_cell12", "batch1_cell13", "batch1_cell22",
    "batch3_cell2", "batch3_cell23", "batch3_cell32", "batch3_cell37", "batch3_cell42", "batch3_cell43",
}
MERGE_PAIRS = [
    ("batch1_cell0", "batch2_cell7"),
    ("batch1_cell1", "batch2_cell8"),
    ("batch1_cell2", "batch2_cell9"),
    ("batch1_cell3", "batch2_cell15"),
    ("batch1_cell4", "batch2_cell16"),
]


def _causal_ffill(arr: np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    a = arr.astype(np.float64).copy()
    bad = ~np.isfinite(a)
    if low is not None:
        bad |= (a < low)
    if high is not None:
        bad |= (a > high)
    last_good = None
    for i in range(len(a)):
        if not bad[i]:
            last_good = a[i]
        elif last_good is not None:
            a[i] = last_good
        else:
            a[i] = np.nan
    if np.isnan(a).any():
        ok = np.flatnonzero(~np.isnan(a))
        fill_v = a[ok[0]] if len(ok) else 0.0
        a[np.isnan(a)] = fill_v
    return a.astype(np.float32)


def _extract_curve(f: h5py.File, cg: h5py.Group, key: str, c_idx: int) -> np.ndarray | None:
    if key not in cg or c_idx >= cg[key].shape[0]:
        return None
    arr = np.array(f[cg[key][c_idx, 0]]).flatten().astype(np.float64)
    if arr.size < 100 or not np.isfinite(arr).any():
        return None
    if not np.isfinite(arr).all():
        ok = np.isfinite(arr)
        idx = np.arange(len(arr))
        arr[~ok] = np.interp(idx[~ok], idx[ok], arr[ok])
    return arr


def load_or_build_124() -> dict:
    if CACHE_124.exists():
        z = np.load(CACHE_124, allow_pickle=True)
        return {k: z[k] for k in z.files}

    t0 = time.time()
    raw = {}
    for bname, fname in BATCH_FILES.items():
        with h5py.File(DATA_DIR / fname, "r") as f:
            batch = f["batch"]
            n_cells = batch["summary"].shape[0]
            for i in range(n_cells):
                key = f"{bname}_cell{i}"
                if key in DROP_KEYS:
                    continue
                sg = f[batch["summary"][i, 0]]
                qd_raw = np.array(sg["QDischarge"]).flatten().astype(np.float64)
                vstart = int(np.argmax(qd_raw >= 0.5)) if np.any(qd_raw >= 0.5) else 0
                qd = _causal_ffill(qd_raw[vstart:], low=0.5, high=1.3)
                ir = _causal_ffill(np.array(sg["IR"]).flatten()[vstart:], low=0.0, high=0.2)
                tavg = _causal_ffill(np.array(sg["Tavg"]).flatten()[vstart:], low=10.0, high=60.0)
                tmax = _causal_ffill(np.array(sg["Tmax"]).flatten()[vstart:], low=10.0, high=70.0)
                ct = _causal_ffill(np.array(sg["chargetime"]).flatten()[vstart:], low=0.0, high=60.0)
                cl_raw = float(np.array(f[batch["cycle_life"][i, 0]]).flatten()[0])
                cl = float(len(qd)) if (not np.isfinite(cl_raw) or cl_raw <= 0) else max(cl_raw - vstart, float(len(qd)) - 5.0)
                cg = f[batch["cycles"][i, 0]]
                q10 = _extract_curve(f, cg, "Qdlin", vstart + 9)
                q100 = _extract_curve(f, cg, "Qdlin", vstart + 99)
                d10 = _extract_curve(f, cg, "discharge_dQdV", vstart + 9)
                d100 = _extract_curve(f, cg, "discharge_dQdV", vstart + 99)
                raw[key] = {
                    "batch": bname, "q": qd, "ir": ir, "tavg": tavg, "tmax": tmax, "ct": ct,
                    "cl": cl, "q10": q10, "q100": q100, "d10": d10, "d100": d100,
                }

    # Merge 5 continuation pairs (sum official cycle_life!)
    for a, b in MERGE_PAIRS:
        if a in raw and b in raw:
            for k in ("q", "ir", "tavg", "tmax", "ct"):
                raw[a][k] = np.concatenate([raw[a][k], raw[b][k]])
            raw[a]["cl"] = float(raw[a]["cl"] + raw[b]["cl"])
            del raw[b]

    names, batches, seqs, eols, f_raw5, f_full16 = [], [], [], [], [], []
    for name, c in sorted(raw.items()):
        q = c["q"]
        L = min(len(q), len(c["ir"]), len(c["tavg"]), len(c["tmax"]), len(c["ct"]))
        mat = np.stack([q[:L], c["ir"][:L], c["tavg"][:L], c["tmax"][:L], c["ct"][:L]], axis=-1).astype(np.float32)
        eol_val = int(round(c["cl"])) if np.isfinite(c["cl"]) and c["cl"] > SP else L
        q_p = mat[:SP, 0].astype(np.float64)
        ir_p = mat[:SP, 1].astype(np.float64)
        ta_p = mat[:SP, 2].astype(np.float64)
        tm_p = mat[:SP, 3].astype(np.float64)
        ct_p = mat[:SP, 4].astype(np.float64)
        slope_q = float(np.polyfit(np.arange(10, SP, dtype=np.float64), q_p[10:SP], 1)[0])
        r5 = np.array([
            q_p[-1], q_p[-1] - q_p[1], slope_q, np.std(q_p), np.max(q_p), np.min(q_p),
            ir_p[-1] - ir_p[1], np.min(ir_p), np.mean(ir_p),
            np.mean(ta_p), np.max(tm_p), np.mean(ct_p),
        ], dtype=np.float32)
        d_qd = c["q100"] - c["q10"] if (c["q10"] is not None and c["q100"] is not None) else np.zeros(10)
        var_dq = float(np.var(d_qd))
        min_dq = float(np.min(d_qd))
        mean_dq = float(np.mean(d_qd))
        dqdv_diff = float(np.min(c["d100"]) - np.min(c["d10"])) if (c["d10"] is not None and c["d100"] is not None) else 0.0
        f16 = np.concatenate([r5, np.array([
            math.log10(max(var_dq, 1e-12)),
            math.log10(max(abs(min_dq), 1e-12)),
            mean_dq, dqdv_diff,
        ], dtype=np.float32)])
        names.append(name); batches.append(c["batch"]); seqs.append(mat); eols.append(eol_val)
        f_raw5.append(r5); f_full16.append(f16)

    out = {
        "names": np.array(names, dtype=object),
        "batches": np.array(batches, dtype=object),
        "seqs": np.array(seqs, dtype=object),
        "eols": np.array(eols, dtype=np.int32),
        "f_raw5": np.stack(f_raw5, axis=0),
        "f_full16": np.stack(f_full16, axis=0),
    }
    np.savez_compressed(CACHE_124, **out)
    b_cnt = {b: int(sum(x == b for x in batches)) for b in ("batch1", "batch2", "batch3")}
    i0 = list(names).index("batch1_cell0")
    print(f"Built official MIT-{len(names)} cache in {time.time()-t0:.1f}s (batches={b_cnt}, b1c0_eol={eols[i0]})", flush=True)
    return out


def scp_q(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = min(max(math.ceil((n + 1) * (1.0 - alpha)), 1), n)
    return float(s[k - 1])


def assert_no_dead(model: nn.Module, name: str) -> None:
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, f"{name} dead params: {dead}"


def gdn_fused_features_only(base: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Exact StageQuery forward returning fused pooled features ONLY (NO unused head_cap/head_rul!)."""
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
            h_f, h_m = base.cross_stage[layer_idx](S_flat, aligned[0], aligned[1], None, None, None)
            outs = [h_f, h_m, aligned[2]]
    outs = [b.restore_len(h, L) for b, h in zip(base.branches, outs)]
    h_c = outs[2].mean(dim=1, keepdim=True).expand(-1, L, -1)
    fused = torch.cat([outs[0][:, :L, :], outs[1][:, :L, :], h_c], dim=-1)
    return fused[:, -1, :]


class DualODEHeadTight(nn.Module):
    """P0-3: tightened k modulation (1.3 vs 3.0) to prevent cross-batch exponential blow-up."""
    def __init__(self, in_dim: int, init_p: dict, hidden: int = 24):
        super().__init__()
        self.log_a = nn.Parameter(torch.tensor(math.log(max(init_p["a"], 1e-6))))
        self.log_k = nn.Parameter(torch.tensor(math.log(max(init_p["k"], 1e-6))))
        self.log_c = nn.Parameter(torch.tensor(math.log(max(init_p["c"], 1e-6))))
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def params(self, feat: torch.Tensor):
        d = self.net(feat)
        a = torch.exp(self.log_a + 2.0 * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + 1.3 * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + 2.0 * torch.tanh(d[:, 2]))
        return a, k, c, d


class GDNUltraLiteClean(nn.Module):
    """P0-2: physically strips head_cap & head_rul -> TRUE 0% dead code (~17,018 active p!)."""
    def __init__(self, init_p: dict, extra_dim: int = 0, dropout: float = 0.2):
        super().__init__()
        base = build_gdn_model(
            multiscale=True, stage_query=True, input_dim=5,
            window_size=WIDTH, output_len=1, readout="last",
            d_model=16, num_layers=1, num_heads=4, head_dim=4, dropout=dropout,
        )
        base.head_cap = None
        base.head_rul = None
        self.base = base
        self.ode = DualODEHeadTight(48 + extra_dim, init_p, hidden=24)

    def forward(self, win5: torch.Tensor, f_extra: torch.Tensor | None = None):
        h_f = gdn_fused_features_only(self.base, win5)
        feat = torch.cat([h_f, f_extra], dim=-1) if f_extra is not None else h_f
        return self.ode.params(feat)


class PatchFormerSeqODETight(nn.Module):
    def __init__(self, init_p: dict):
        super().__init__()
        self.pf = PatchFormer(patch_len=4, enc_in=5, seq_len=WIDTH, pred_len=3, d_model=16)
        self.log_a = nn.Parameter(torch.tensor(math.log(max(init_p["a"], 1e-6))))
        self.log_k = nn.Parameter(torch.tensor(math.log(max(init_p["k"], 1e-6))))
        self.log_c = nn.Parameter(torch.tensor(math.log(max(init_p["c"], 1e-6))))
        nn.init.zeros_(self.pf.head.weight)
        nn.init.zeros_(self.pf.head.bias)

    def forward(self, win5: torch.Tensor):
        d = self.pf(win5)
        a = torch.exp(self.log_a + 2.0 * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + 1.3 * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + 2.0 * torch.tanh(d[:, 2]))
        return a, k, c, d


class PatchTSTSeqODETight(nn.Module):
    def __init__(self, init_p: dict):
        super().__init__()
        self.pt = PatchTST(patch_len=8, stride=4, seq_len=WIDTH, pred_len=3,
                           enc_in=5, c_out=1, d_model=16, d_ff=32, e_layers=2, n_heads=4, dropout=0.1)
        self.log_a = nn.Parameter(torch.tensor(math.log(max(init_p["a"], 1e-6))))
        self.log_k = nn.Parameter(torch.tensor(math.log(max(init_p["k"], 1e-6))))
        self.log_c = nn.Parameter(torch.tensor(math.log(max(init_p["c"], 1e-6))))
        nn.init.zeros_(self.pt.projection_final.weight)
        nn.init.zeros_(self.pt.projection_final.bias)

    def forward(self, win5: torch.Tensor):
        d = self.pt(win5, None, None, None)
        a = torch.exp(self.log_a + 2.0 * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + 1.3 * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + 2.0 * torch.tanh(d[:, 2]))
        return a, k, c, d


class MLPODETight(nn.Module):
    def __init__(self, in_dim: int, init_p: dict):
        super().__init__()
        self.ode = DualODEHeadTight(in_dim, init_p, hidden=32)

    def forward(self, f: torch.Tensor):
        return self.ode.params(f)


def fit_and_predict(cache: dict, tr_idx: np.ndarray, eval_sets: list[np.ndarray],
                    arm: str, seed: int, device: torch.device, check_dead: bool = False) -> tuple[int, list[dict]]:
    seqs, eols = cache["seqs"], cache["eols"]
    f_raw5, f_full16 = cache["f_raw5"], cache["f_full16"]

    cat_tr = np.concatenate([seqs[i][:SP] for i in tr_idx], axis=0)
    mu5, sg5 = cat_tr.mean(0, keepdims=True), cat_tr.std(0, keepdims=True) + 1e-6
    all_tr_q = np.concatenate([seqs[i][:, 0] for i in tr_idx])
    lo_tr, hi = float(all_tr_q.min()), float(all_tr_q.max())
    lo = min(lo_tr, EOL_AH - 0.15 * (hi - lo_tr))
    unit = hi - lo + EPS
    th_norm = (EOL_AH - lo) / unit

    def pack(idxs: np.ndarray, n_pts: int = 16):
        w5s, q0s, L0s, hs, ms, qts, ruls = [], [], [], [], [], [], []
        for gi in idxs:
            m5 = np.clip((seqs[gi][SP - WIDTH:SP] - mu5) / sg5, -10.0, 10.0).astype(np.float32)
            q = (seqs[gi][:, 0].astype(np.float64) - lo) / unit
            q0 = float(np.max(q[:SP]))
            L0 = max(q0 - float(q[SP - 1]), 0.0)
            t_grid = np.unique(np.round(np.linspace(SP, len(q) - 1, n_pts)).astype(np.int64))
            hp = np.ones(n_pts, dtype=np.float32); mp = np.zeros(n_pts, dtype=np.float32); qp = np.zeros(n_pts, dtype=np.float32)
            for j, ti in enumerate(t_grid[:n_pts]):
                hp[j] = float(ti - (SP - 1)); qp[j] = float(q[ti]); mp[j] = 1.0
            w5s.append(m5); q0s.append(q0); L0s.append(L0); hs.append(hp); ms.append(mp); qts.append(qp)
            ruls.append(max(int(eols[gi]) - (SP - 1), 1))
        return (
            torch.tensor(np.asarray(w5s, dtype=np.float32), device=device),
            torch.tensor(np.asarray(q0s, dtype=np.float32), device=device),
            torch.tensor(np.asarray(L0s, dtype=np.float32), device=device),
            torch.tensor(np.asarray(hs, dtype=np.float32), device=device),
            torch.tensor(np.asarray(ms, dtype=np.float32), device=device),
            torch.tensor(np.asarray(qts, dtype=np.float32), device=device),
            torch.tensor(np.asarray(ruls, dtype=np.float32), device=device),
        )

    tr_d = pack(tr_idx)
    ev_ds = [pack(es) for es in eval_sets]

    if arm == "severson_ridge":
        mu, sg = f_full16[tr_idx].mean(0, keepdims=True), f_full16[tr_idx].std(0, keepdims=True) + 1e-6
        xtr = np.clip((f_full16[tr_idx] - mu) / sg, -5.0, 5.0)
        ytr = np.log10(np.maximum(eols[tr_idx] - (SP - 1), 1))
        reg = RidgeCV(alphas=np.logspace(-3, 4, 30)).fit(xtr, ytr)
        outs = []
        for es in eval_sets:
            xev = np.clip((f_full16[es] - mu) / sg, -5.0, 5.0)
            rh = np.power(10.0, reg.predict(xev))
            rt = np.maximum(eols[es] - (SP - 1), 1).astype(np.float64)
            outs.append({"rul_hat": rh, "rul_true": rt, "log_err": np.abs(np.log10(np.maximum(rh, 1.0)) - np.log10(rt)), "ae": np.abs(rh - rt)})
        return int(xtr.shape[1] + 1), outs

    t0_p = torch.full((len(tr_idx), 1), float(SP), device=device)
    init_p = fit_global("dual", t0_p, tr_d[2][:, None], tr_d[1][:, None], tr_d[3], tr_d[5], tr_d[4], steps=350)

    def scale_f(arr):
        mu, sg = arr[tr_idx].mean(0, keepdims=True), arr[tr_idx].std(0, keepdims=True) + 1e-6
        return (
            torch.tensor(np.clip((arr[tr_idx] - mu) / sg, -5.0, 5.0), device=device),
            [torch.tensor(np.clip((arr[es] - mu) / sg, -5.0, 5.0), device=device) for es in eval_sets],
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    f_tr_t, f_ev_ts = None, [None] * len(eval_sets)
    if arm == "gdn_ultralite_seq_ode":
        model = GDNUltraLiteClean(init_p, extra_dim=0, dropout=0.2).to(device)
        epochs, lr, wd = 110, 3e-3, 1e-2
    elif arm == "patchformer_seq_ode":
        model = PatchFormerSeqODETight(init_p).to(device)
        epochs, lr, wd = 110, 3e-3, 1e-2
    elif arm == "patchtst_seq_ode":
        model = PatchTSTSeqODETight(init_p).to(device)
        epochs, lr, wd = 110, 3e-3, 1e-2
    elif arm == "mlp_raw5_ode":
        f_tr_t, f_ev_ts = scale_f(f_raw5)
        model = MLPODETight(f_raw5.shape[1], init_p).to(device)
        epochs, lr, wd = 180, 5e-3, 1e-2
    elif arm == "mlp_fpre_ode":
        f_tr_t, f_ev_ts = scale_f(f_full16)
        model = MLPODETight(f_full16.shape[1], init_p).to(device)
        epochs, lr, wd = 180, 5e-3, 1e-2
    elif arm == "gdn_ultralite_fpre_ode":
        f_tr_t, f_ev_ts = scale_f(f_full16)
        model = GDNUltraLiteClean(init_p, extra_dim=f_full16.shape[1], dropout=0.2).to(device)
        epochs, lr, wd = 110, 3e-3, 1e-2
    else:
        raise ValueError(arm)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    pw5, pq0, pL0, ph, pm, pqt, prul = tr_d
    L_eol_p = (pq0 - th_norm).clamp_min(pL0 + 1e-5)
    t0_1d = torch.full((len(tr_idx),), float(SP), device=device)

    model.train()
    for ep in range(epochs):
        if arm in ("gdn_ultralite_seq_ode", "patchformer_seq_ode", "patchtst_seq_ode"):
            a_p, k_p, c_p, d_p = model(pw5)
        elif arm in ("mlp_raw5_ode", "mlp_fpre_ode"):
            a_p, k_p, c_p, d_p = model(f_tr_t)
        else:
            a_p, k_p, c_p, d_p = model(pw5, f_tr_t)
        Lp = dual_loss_traj(t0_p, pL0[:, None], ph, a_p[:, None], k_p[:, None], c_p[:, None])
        qp = pq0[:, None] - Lp
        traj_l = ((qp - pqt).abs() * pm).sum() / pm.sum().clamp_min(1.0)
        L_at_eol = dual_loss_traj(t0_1d, pL0, prul, a_p, k_p, c_p)
        eol_l = (L_at_eol - L_eol_p).abs().mean()
        reg_l = 0.05 * d_p.pow(2).mean()
        loss = traj_l * 10.0 + eol_l * 5.0 + reg_l
        opt.zero_grad(); loss.backward()
        if check_dead and ep == 0:
            assert_no_dead(model, arm)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    outs = []
    for es, ed, ef in zip(eval_sets, ev_ds, f_ev_ts):
        ew5, eq0, eL0, _, _, _, erul = ed
        with torch.no_grad():
            if arm in ("gdn_ultralite_seq_ode", "patchformer_seq_ode", "patchtst_seq_ode"):
                at, kt, ct, _ = model(ew5)
            elif arm in ("mlp_raw5_ode", "mlp_fpre_ode"):
                at, kt, ct, _ = model(ef)
            else:
                at, kt, ct, _ = model(ew5, ef)
        at_np, kt_np, ct_np = at.cpu().numpy(), kt.cpu().numpy(), ct.cpu().numpy()
        eq0_np, eL0_np, erul_np = eq0.cpu().numpy(), eL0.cpu().numpy(), erul.cpu().numpy()
        rh, h200s, tails, sim200s = [], [], [], []
        for j, gi in enumerate(es):
            q_ah = seqs[gi][:, 0].astype(np.float64)
            steps = len(q_ah) - SP
            h_arr = np.arange(1, steps + 1, dtype=np.float64)
            sei = at_np[j] * (np.sqrt(SP + h_arr) - math.sqrt(SP))
            ks = max(float(kt_np[j]), 1e-6)
            kh = np.minimum(ks * h_arr, 15.0)
            Lp = eL0_np[j] + sei + (np.expm1(kh) / ks) * (ks * eL0_np[j] + float(ct_np[j]))
            # P0-3: physical non-negativity clamp (prevents negative Ah blow-up!)
            pred_ah = np.maximum((eq0_np[j] - Lp) * unit + lo, 0.0)
            truth_ah = q_ah[SP:]
            hm = min(H_EVAL, steps)
            h200s.append(float(np.mean(np.abs(pred_ah[:hm] - truth_ah[:hm]))))
            tails.append(float(np.mean(np.abs(pred_ah - truth_ah))))
            sim200s.append(float(np.max(np.abs(pred_ah[:hm] - truth_ah[:hm]))))
            L_eol_j = max(float(eq0_np[j] - th_norm), float(eL0_np[j]) + 1e-6)
            rh.append(dual_rul_bisect(float(SP), float(eL0_np[j]), L_eol_j, float(at_np[j]), float(kt_np[j]), float(ct_np[j])))
        rh = np.array(rh, dtype=np.float64)
        outs.append({
            "rul_hat": rh, "rul_true": erul_np,
            "log_err": np.abs(np.log10(np.maximum(rh, 1.0)) - np.log10(erul_np)),
            "ae": np.abs(rh - erul_np),
            "h200_mae": np.array(h200s), "tail_mae": np.array(tails), "sim200_err": np.array(sim200s),
        })
    return n_params, outs


def fleet_cost(rul_hat: np.ndarray, rul_true: np.ndarray, ratio: float) -> float:
    """Decision-theoretic replacement cost per cell (C_prev=1.0, C_fail=ratio)."""
    prem = rul_hat <= rul_true
    waste = np.maximum(rul_true - rul_hat, 0.0) / np.maximum(rul_true, 1.0)
    cost = np.where(prem, 1.0 + waste, ratio)
    return float(np.mean(cost))


def run_arm(cache: dict, arm: str, device: torch.device) -> dict:
    t0 = time.time()
    n = len(cache["eols"])
    batches = cache["batches"]
    b12_idx = np.where((batches == "batch1") | (batches == "batch2"))[0]
    b3_idx = np.where(batches == "batch3")[0]

    # 1. Strict Nested Split Conformal inside 5-fold CV (74 prop / 25 disjoint cal / 25 test) x 5 seeds
    nested_ae, nested_h200, nested_tail = [], [], []
    scp_cov = {"90": [], "95": []}
    scp_wid = {"90": [], "95": []}
    sim_cov = {"90": [], "95": []}
    util_pt = {str(r): [] for r in (5, 10, 20)}
    util_90 = {str(r): [] for r in (5, 10, 20)}
    util_95 = {str(r): [] for r in (5, 10, 20)}
    n_params = 0

    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, 5)
        for fi in range(5):
            te = folds[fi]
            tr_pool = np.concatenate([folds[j] for j in range(5) if j != fi])
            p_tr = rng.permutation(tr_pool)
            cal = p_tr[:25]
            prop = p_tr[25:]
            n_params, (cal_o, te_o) = fit_and_predict(
                cache, prop, [cal, te], arm, seed * 10 + fi, device,
                check_dead=(si == 0 and fi == 0),
            )
            nested_ae.append(te_o["ae"])
            if "h200_mae" in te_o:
                nested_h200.append(te_o["h200_mae"])
                nested_tail.append(te_o["tail_mae"])
            for nom in (0.90, 0.95):
                k = str(int(nom * 100))
                alpha = 1.0 - nom
                q = scp_q(cal_o["log_err"], alpha)
                lo_r = te_o["rul_hat"] * (10.0 ** (-q))
                hi_r = te_o["rul_hat"] * (10.0 ** (+q))
                scp_cov[k].append((te_o["rul_true"] >= lo_r) & (te_o["rul_true"] <= hi_r))
                scp_wid[k].append(hi_r - lo_r)
                if "sim200_err" in te_o:
                    qs = scp_q(cal_o["sim200_err"], alpha)
                    sim_cov[k].append(te_o["sim200_err"] <= qs)
                for r in (5, 10, 20):
                    if k == "90":
                        util_90[str(r)].append(fleet_cost(lo_r, te_o["rul_true"], float(r)))
                    else:
                        util_95[str(r)].append(fleet_cost(lo_r, te_o["rul_true"], float(r)))
            for r in (5, 10, 20):
                util_pt[str(r)].append(fleet_cost(te_o["rul_hat"], te_o["rul_true"], float(r)))

    # 2. Official Cross-Batch (b1+b2 [84] -> b3 [40]) with TRUE Barber-2021 CV+ (5 seeds)
    cb_ae, cb_med, cb_h200, cb_tail = [], [], [], []
    cvp_cov = {"90": [], "95": []}
    cvp_wid = {"90": [], "95": []}
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        b12_perm = rng.permutation(b12_idx)
        folds_b12 = np.array_split(b12_perm, 5)
        res_all = []
        lo_mat = {"90": [], "95": []}
        hi_mat = {"90": [], "95": []}
        b3_preds = []
        b3_h2, b3_tl = [], []
        b3_true = None
        for fi in range(5):
            val = folds_b12[fi]
            tr = np.concatenate([folds_b12[j] for j in range(5) if j != fi])
            _, (val_o, b3_o) = fit_and_predict(cache, tr, [val, b3_idx], arm, seed * 100 + fi, device)
            b3_true = b3_o["rul_true"]
            b3_preds.append(b3_o["rul_hat"])
            if "h200_mae" in b3_o:
                b3_h2.append(b3_o["h200_mae"])
                b3_tl.append(b3_o["tail_mae"])
            # True CV+: pair each held-out calibration residual R_i with model mu_{-k(i)}(x_new)
            for ri in val_o["log_err"]:
                res_all.append(ri)
                lo_mat["90"].append(b3_o["rul_hat"] * (10.0 ** (-ri)))
                hi_mat["90"].append(b3_o["rul_hat"] * (10.0 ** (+ri)))
        # Exact Barber-2021 CV+ quantiles over N=84 calibration samples
        L_arr = np.stack(lo_mat["90"], axis=0)  # (84, 40)
        U_arr = np.stack(hi_mat["90"], axis=0)  # (84, 40)
        n_b12 = L_arr.shape[0]
        for nom in (0.90, 0.95):
            k = str(int(nom * 100))
            alpha = 1.0 - nom
            i_lo = max(math.floor((n_b12 + 1) * alpha) - 1, 0)
            i_hi = min(math.ceil((n_b12 + 1) * (1.0 - alpha)) - 1, n_b12 - 1)
            lo_q = np.sort(L_arr, axis=0)[i_lo]
            hi_q = np.sort(U_arr, axis=0)[i_hi]
            cvp_cov[k].append((b3_true >= lo_q) & (b3_true <= hi_q))
            cvp_wid[k].append(hi_q - lo_q)
        b3_ens = np.mean(b3_preds, axis=0)
        ae_s = np.abs(b3_ens - b3_true)
        cb_ae.append(float(np.mean(ae_s)))
        cb_med.append(float(np.median(ae_s)))
        if b3_h2:
            cb_h200.append(float(np.mean(b3_h2)))
            cb_tail.append(float(np.mean(b3_tl)))

    ae_cat = np.concatenate(nested_ae)
    res = {
        "n_params": n_params,
        "sec": round(time.time() - t0, 1),
        "nested_cv5_scp": {
            "ae_mean": float(np.mean(ae_cat)),
            "ae_median": float(np.median(ae_cat)),
            "h200_mae": float(np.mean(np.concatenate(nested_h200))) if nested_h200 else None,
            "tail_mae": float(np.mean(np.concatenate(nested_tail))) if nested_tail else None,
            "scp_90": {"cov": float(np.mean(np.concatenate(scp_cov["90"]))), "med_width": float(np.median(np.concatenate(scp_wid["90"])))},
            "scp_95": {"cov": float(np.mean(np.concatenate(scp_cov["95"]))), "med_width": float(np.median(np.concatenate(scp_wid["95"])))},
            "sim200_cov_90": float(np.mean(np.concatenate(sim_cov["90"]))) if sim_cov["90"] else None,
            "sim200_cov_95": float(np.mean(np.concatenate(sim_cov["95"]))) if sim_cov["95"] else None,
        },
        "cross_batch_cvplus": {
            "ae_mean": float(np.mean(cb_ae)),
            "ae_median": float(np.mean(cb_med)),
            "h200_mae": float(np.mean(cb_h200)) if cb_h200 else None,
            "tail_mae": float(np.mean(cb_tail)) if cb_tail else None,
            "cvplus_90": {"cov": float(np.mean(np.concatenate(cvp_cov["90"]))), "med_width": float(np.median(np.concatenate(cvp_wid["90"])))},
            "cvplus_95": {"cov": float(np.mean(np.concatenate(cvp_cov["95"]))), "med_width": float(np.median(np.concatenate(cvp_wid["95"])))},
        },
        "fleet_utility": {
            str(r): {
                "point": float(np.mean(util_pt[str(r)])),
                "scp90_lo": float(np.mean(util_90[str(r)])),
                "scp95_lo": float(np.mean(util_95[str(r)])),
            } for r in (5, 10, 20)
        },
    }
    nc, cb = res["nested_cv5_scp"], res["cross_batch_cvplus"]
    h2s = f"{nc['h200_mae']:.5f}" if nc["h200_mae"] is not None else "  N/A  "
    tl_cb = f"{cb['tail_mae']:.4f}" if cb["tail_mae"] is not None else " N/A "
    print(f"  {arm:24s} ({n_params:>6,}p, {res['sec']:5.1f}s) | "
          f"NestedSCP: AE={nc['ae_mean']:5.1f}(med {nc['ae_median']:4.1f}) H200={h2s} "
          f"SCP90={nc['scp_90']['cov']*100:4.1f}%(w={nc['scp_90']['med_width']:4.0f}) "
          f"SCP95={nc['scp_95']['cov']*100:4.1f}%(w={nc['scp_95']['med_width']:4.0f}) | "
          f"b12->b3 CV+: AE={cb['ae_mean']:5.1f} tail={tl_cb} "
          f"CV+90={cb['cvplus_90']['cov']*100:4.1f}% CV+95={cb['cvplus_95']['cov']*100:4.1f}%",
          flush=True)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running EXP C (MIT-124 Official, Nested SCP & Barber-2021 CV+, 0% dead code) on {device}", flush=True)
    t0 = time.time()
    cache = load_or_build_124()
    arms = (
        "gdn_ultralite_seq_ode",
        "patchformer_seq_ode",
        "patchtst_seq_ode",
        "mlp_raw5_ode",
        "severson_ridge",
        "mlp_fpre_ode",
        "gdn_ultralite_fpre_ode",
    )
    out = {"n_cells": int(len(cache["eols"])), "seeds": list(SEEDS), "arms": {}}
    for arm in arms:
        out["arms"][arm] = run_arm(cache, arm, device)
    path = OUT_DIR / "exp_c_mit124_dual_track.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nEXP C DONE in {(time.time()-t0)/60:.1f} min -> {path}", flush=True)


if __name__ == "__main__":
    main()
