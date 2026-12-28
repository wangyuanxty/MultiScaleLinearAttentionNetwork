"""Exp A (Round-2 Hardened Publication Final, non-destructive):
Strict Zero-Shot (train-only, ZERO test[:sp]) Two-Mechanism Closed-Form Degradation Law
(SEI sqrt(t) + Exponential Knee) across 5 datasets x 3 SPs x 5 seeds.

Round-2 P0 Fixes enforced:
  1. True 0% dead code: `self.base.head_rul = None` + `assert all(p.grad is not None)`.
  2. Mixed horizon sampling (8 geom + 8 lin) + tanh scale 0.5 + 0.15 L2 reg on (da,dk,dc).
  3. Logs exact 1-step persistence baseline alongside DualODE_GDN_Fused r_pred MAE.
  4. Adds Zero-Shot PatchFormer + DualODE (3 seeds) across all 5 datasets & 3 SPs.
  5. Saves CALCE seed-1 DualODE_GDN_Fused checkpoint for Exp D real STM32 deployment.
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
OUT_DIR = SRC / "v2_final" / "results"
CKPT_DIR = SRC / "v2_final" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "probes"))
sys.path.insert(0, str(ROOT / "reference_repos" / "ref_patchformer"))

from fast_scans import patch_gdn                                    # noqa: E402
from gdn_model import build_gdn_model                               # noqa: E402
from make_figures import load_series                                # noqa: E402
from ModelsModify.PatchFormer import PatchFormer                    # noqa: E402
from probe6_dual_ode_zeroshot import (                              # noqa: E402
    dual_loss_traj, dual_rul_bisect, eval_curve, fit_global,
    gdn_forward_fused,
)

patch_gdn()

EPS = 1e-6
SEEDS_GDN = (1, 2, 3, 4, 5)
SEEDS_PF = (1, 2, 3)
EPOCHS_GDN = 40
EPOCHS_PF = 40
EPOCHS_MLP = 80
BS = 512
MOD_SCALE = 0.5
REG_W = 0.15

SPECS = [
    ("calce", (300, 400, 500), 300),
    ("tju", (200, 300, 400), 300),
    ("nasa", (50, 70, 90), 100),
    ("panasonic", (300, 400, 500), 300),
    ("gotion", (450, 600, 750), 300),
]


def assert_no_dead_params(model: nn.Module, name: str) -> None:
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, f"{name} has dead parameters (grad is None): {dead}"


class DualODEMLP4Hard(nn.Module):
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
        a = torch.exp(self.log_a + MOD_SCALE * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + MOD_SCALE * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + MOD_SCALE * torch.tanh(d[:, 2]))
        return a, k, c, d


class DualODEGDNFusedHard(nn.Module):
    """Unified GDN-2-Edge (d=32, L=2) with TRUE 0% dead code (head_rul stripped!)."""
    def __init__(self, base: nn.Module, init_p: dict, head_in: int):
        super().__init__()
        base.head_rul = None  # P0-2: physically remove unused head_rul (12,545 dead params!)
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
        a = torch.exp(self.log_a + MOD_SCALE * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + MOD_SCALE * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + MOD_SCALE * torch.tanh(d[:, 2]))
        return r_pred, a, k, c, d


class DualODEPatchFormer(nn.Module):
    """Zero-shot PatchFormer(patch_len=2, enc_in=1, pred_len=3, d_model=16) -> DualODE."""
    def __init__(self, width: int, init_p: dict):
        super().__init__()
        self.pf = PatchFormer(patch_len=2, enc_in=1, seq_len=width, pred_len=3, d_model=16)
        self.log_a = nn.Parameter(torch.tensor(math.log(max(init_p["a"], 1e-6))))
        self.log_k = nn.Parameter(torch.tensor(math.log(max(init_p["k"], 1e-6))))
        self.log_c = nn.Parameter(torch.tensor(math.log(max(init_p["c"], 1e-6))))
        nn.init.zeros_(self.pf.head.weight)
        nn.init.zeros_(self.pf.head.bias)

    def forward(self, x: torch.Tensor):
        d = self.pf(x)
        a = torch.exp(self.log_a + MOD_SCALE * torch.tanh(d[:, 0]))
        k = torch.exp(self.log_k + MOD_SCALE * torch.tanh(d[:, 1]))
        c = torch.exp(self.log_c + MOD_SCALE * torch.tanh(d[:, 2]))
        return a, k, c, d


def mixed_horizons(max_h: int, n_h: int = 16) -> np.ndarray:
    """P0-4: 8 log-spaced + 8 linearly spaced horizons (fixes GOTION short-bias)."""
    mh = max(max_h, 1)
    g = np.round(np.geomspace(1, mh, 8))
    l = np.round(np.linspace(1, mh, 8))
    return np.unique(np.concatenate([g, l]).astype(np.int64))[:n_h]


def agg_list(items: list[dict]) -> dict:
    aes = [v["ana_ae"] for v in items if v["ana_ae"] is not None]
    daes = [v["disc_ae"] for v in items if v["disc_ae"] is not None]
    return {
        "full_mae_mean": float(np.mean([v["full_mae"] for v in items])),
        "full_mae_std": float(np.std([v["full_mae"] for v in items])),
        "mid_mae_mean": float(np.mean([v["mid_mae"] for v in items])),
        "mid_mae_std": float(np.std([v["mid_mae"] for v in items])),
        "ana_ae_mean": float(np.mean(aes)) if aes else None,
        "ana_ae_std": float(np.std(aes)) if aes else None,
        "disc_cross": int(sum(v["disc_cross"] for v in items)),
        "disc_total": len(items),
        "disc_ae_mean": float(np.mean(daes)) if daes else None,
    }


def run_dataset(ds: str, sps: tuple[int, ...], h_mid: int, device: torch.device) -> dict:
    caps, cells, test, width, _sps_def, threshold = load_series(ds)
    lo_tr = min(float(caps[c].min()) for c in cells)
    hi = max(float(caps[c].max()) for c in cells)
    lo = min(lo_tr, threshold - 0.15 * (hi - lo_tr))
    unit = hi - lo + EPS
    th_norm = (threshold - lo) / unit
    t_idx = np.arange(width, dtype=np.float64)

    n_h = 16
    xs, f4s, t0s, q0s, L0s, hs, qts, mks, r_tgts, wstds = [], [], [], [], [], [], [], [], [], []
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
            h_arr = mixed_horizons(max_h, n_h)
            hp = np.ones(n_h, dtype=np.float32)
            qp = np.zeros(n_h, dtype=np.float32)
            mp = np.zeros(n_h, dtype=np.float32)
            for j, hv in enumerate(h_arr):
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

    inits = {m: fit_global(m, t0_t[:, None], L0_t[:, None], q0_t[:, None], h_t, qt_t, mk_t)
             for m in ("pos", "dual")}

    seq_te = (np.asarray(caps[test], dtype=np.float64) - lo) / unit
    test_ah_full = np.asarray(caps[test], dtype=np.float64)
    sp_pack = {}
    for sp in sps:
        steps = len(seq_te) - sp
        q0_te = float(np.max(seq_te[:sp]))
        L0_te = max(q0_te - float(seq_te[sp - 1]), 0.0)
        L_eol_te = max(q0_te - th_norm, L0_te + 1e-6)
        w_np = seq_te[sp - width:sp]
        sl_te = float(np.polyfit(t_idx, w_np, 1)[0])
        sd_te = float(w_np.std(ddof=1)) + EPS
        f4_te = torch.tensor(np.clip((np.array([[float(w_np[-1]), L0_te, sl_te, sd_te]], dtype=np.float32) - f_mu) / f_sg, -5.0, 5.0), device=device)
        w_te = torch.tensor(w_np[:, None], dtype=torch.float32, device=device)[None]
        h_ev = torch.arange(1, steps + 1, dtype=torch.float32, device=device)[None]
        sp_pack[sp] = (steps, q0_te, L0_te, L_eol_te, w_te, f4_te, h_ev, test_ah_full[sp:sp + steps])

    # All 1-step windows + exact persistence baseline
    w_all_np = np.stack([seq_te[t - width + 1:t + 1, None] for t in range(width - 1, len(seq_te) - 1)], axis=0).astype(np.float32)
    w_all_t = torch.tensor(w_all_np, device=device)
    sd_all = np.array([float(seq_te[t - width + 1:t + 1].std(ddof=1)) + EPS for t in range(width - 1, len(seq_te) - 1)], dtype=np.float64)
    prev_all = test_ah_full[width - 1:-1]
    true_all = test_ah_full[width:]
    persist_1s_mae = float(np.mean(np.abs(true_all - prev_all)))

    print(f"\n=== EXP A: {ds.upper()} test={test} W={width} EOL={threshold} SPs={sps} persist_1s={persist_1s_mae:.5f} ===", flush=True)

    out_lin, out_pos, out_dual = {}, {}, {}
    for sp in sps:
        steps, q0_te, L0_te, L_eol_te, _, _, h_ev, truth_ah = sp_pack[sp]
        hist_ah = test_ah_full[sp - width:sp]
        sl, ic = np.polyfit(np.arange(width, dtype=np.float64), hist_ah, 1)
        pred_lin = sl * np.arange(width, width + steps, dtype=np.float64) + ic
        rul_lin = ((threshold - hist_ah[-1]) / sl) if sl < -1e-9 else None
        out_lin[str(sp)] = eval_curve(pred_lin, truth_ah, threshold, sp, h_mid, rul_lin)
        for m, dst in (("pos", out_pos), ("dual", out_dual)):
            p = inits[m]
            with torch.no_grad():
                Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                    torch.tensor([[L0_te]], device=device), h_ev,
                                    torch.tensor([[p["a"]]], device=device),
                                    torch.tensor([[p["k"]]], device=device),
                                    torch.tensor([[p["c"]]], device=device)).squeeze(0).cpu().numpy()
            rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, p["a"], p["k"], p["c"])
            dst[str(sp)] = eval_curve((q0_te - Lp) * unit + lo, truth_ah, threshold, sp, h_mid, rul)

    # DualODE_MLP4 (5 seeds)
    mlp_per_sp = {str(sp): [] for sp in sps}
    for seed in SEEDS_GDN:
        torch.manual_seed(seed)
        model = DualODEMLP4Hard(inits["dual"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        for ep in range(EPOCHS_MLP):
            a_p, k_p, c_p, d_p = model(f4_t)
            Lp = dual_loss_traj(t0_t[:, None], L0_t[:, None], h_t, a_p[:, None], k_p[:, None], c_p[:, None])
            qp = q0_t[:, None] - Lp
            loss = ((qp - qt_t).abs() * mk_t).sum() / mk_t.sum().clamp_min(1.0) * 10.0 + REG_W * d_p.pow(2).mean()
            opt.zero_grad(); loss.backward()
            if ep == 0 and seed == 1:
                assert_no_dead_params(model, "DualODEMLP4Hard")
            opt.step()
        model.eval()
        with torch.no_grad():
            for sp in sps:
                steps, q0_te, L0_te, L_eol_te, _, f4_te, h_ev, truth_ah = sp_pack[sp]
                ai, ki, ci, _ = model(f4_te)
                Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                    torch.tensor([[L0_te]], device=device), h_ev,
                                    ai[:, None], ki[:, None], ci[:, None]).squeeze(0).cpu().numpy()
                rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, float(ai), float(ki), float(ci))
                ev = eval_curve((q0_te - Lp) * unit + lo, truth_ah, threshold, sp, h_mid, rul)
                ev["seed"] = seed
                mlp_per_sp[str(sp)].append(ev)

    # Zero-shot PatchFormer + DualODE (3 seeds)
    pf_per_sp = {str(sp): [] for sp in sps}
    n_params_pf = 0
    n = len(x_t)
    for seed in SEEDS_PF:
        t0_w = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = DualODEPatchFormer(width, inits["dual"]).to(device)
        n_params_pf = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_PF, eta_min=2e-5)
        gen = torch.Generator(device=device).manual_seed(seed)
        model.train()
        checked = False
        for _ in range(EPOCHS_PF):
            for idx in torch.randperm(n, generator=gen, device=device).split(BS):
                a_p, k_p, c_p, d_p = model(x_t[idx])
                Lp = dual_loss_traj(t0_t[idx, None], L0_t[idx, None], h_t[idx],
                                    a_p[:, None], k_p[:, None], c_p[:, None])
                qp = q0_t[idx, None] - Lp
                ode_l = ((qp - qt_t[idx]).abs() * mk_t[idx]).sum() / mk_t[idx].sum().clamp_min(1.0)
                loss = ode_l * 10.0 + REG_W * d_p.pow(2).mean()
                opt.zero_grad(); loss.backward()
                if not checked and seed == 1:
                    assert_no_dead_params(model, "DualODEPatchFormer")
                    checked = True
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            for sp in sps:
                steps, q0_te, L0_te, L_eol_te, w_te, _, h_ev, truth_ah = sp_pack[sp]
                ai, ki, ci, _ = model(w_te)
                Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                    torch.tensor([[L0_te]], device=device), h_ev,
                                    ai[:, None], ki[:, None], ci[:, None]).squeeze(0).cpu().numpy()
                rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, float(ai), float(ki), float(ci))
                ev = eval_curve((q0_te - Lp) * unit + lo, truth_ah, threshold, sp, h_mid, rul)
                ev["seed"] = seed
                pf_per_sp[str(sp)].append(ev)
        print(f"  [PF+DualODE s{seed} {time.time()-t0_w:.1f}s] SP{sps[0]}={pf_per_sp[str(sps[0])][-1]['full_mae']:.4f}(AE={pf_per_sp[str(sps[0])][-1]['ana_ae']:.1f})", flush=True)

    # DualODE_GDN_Fused (d=32, L=2, TRUE 0% dead code, 5 seeds)
    gdn_per_sp = {str(sp): [] for sp in sps}
    onestep_maes = []
    n_params_gdn = 0
    for seed in SEEDS_GDN:
        t0_w = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        base = build_gdn_model(
            multiscale=True, stage_query=True, input_dim=1,
            window_size=width, output_len=1, readout="last",
            d_model=32, num_layers=2, num_heads=4, head_dim=8,
        ).to(device)
        model = DualODEGDNFusedHard(base, inits["dual"], head_in=96).to(device)
        n_params_gdn = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_GDN, eta_min=2e-5)
        gen = torch.Generator(device=device).manual_seed(seed)
        model.train()
        checked = False
        for _ in range(EPOCHS_GDN):
            for idx in torch.randperm(n, generator=gen, device=device).split(BS):
                r_p, a_p, k_p, c_p, d_p = model(x_t[idx])
                Lp = dual_loss_traj(t0_t[idx, None], L0_t[idx, None], h_t[idx],
                                    a_p[:, None], k_p[:, None], c_p[:, None])
                qp = q0_t[idx, None] - Lp
                ode_l = ((qp - qt_t[idx]).abs() * mk_t[idx]).sum() / mk_t[idx].sum().clamp_min(1.0)
                res_tgt = (r_t[idx] / sd_t[idx]).clamp(-5.0, 5.0)
                res_l = (r_p - res_tgt).abs().mean()
                loss = ode_l * 10.0 + 0.2 * res_l + REG_W * d_p.pow(2).mean()
                opt.zero_grad(); loss.backward()
                if not checked and seed == 1:
                    assert_no_dead_params(model, "DualODEGDNFusedHard")
                    checked = True
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            r_preds = [model(w_all_t[i:i + 256])[0].cpu().numpy() for i in range(0, len(w_all_t), 256)]
            r_all = np.concatenate(r_preds, axis=0)
            pred_1s = prev_all + (r_all * sd_all) * unit
            onestep_mae = float(np.mean(np.abs(pred_1s - true_all)))
            onestep_maes.append(onestep_mae)

            sp_dbg = {}
            for sp in sps:
                steps, q0_te, L0_te, L_eol_te, w_te, _, h_ev, truth_ah = sp_pack[sp]
                rp_sp, ai, ki, ci, _ = model(w_te)
                Lp = dual_loss_traj(torch.tensor([[float(sp)]], device=device),
                                    torch.tensor([[L0_te]], device=device), h_ev,
                                    ai[:, None], ki[:, None], ci[:, None]).squeeze(0).cpu().numpy()
                rul = dual_rul_bisect(float(sp), L0_te, L_eol_te, float(ai), float(ki), float(ci))
                ev = eval_curve((q0_te - Lp) * unit + lo, truth_ah, threshold, sp, h_mid, rul)
                ev["seed"] = seed
                ev["a"] = float(ai); ev["k"] = float(ki); ev["c"] = float(ci)
                ev["rul_hat"] = float(rul)
                gdn_per_sp[str(sp)].append(ev)
                if sp == 500:
                    sp_dbg = {
                        "ref_input": w_te.squeeze().cpu().numpy().tolist(),
                        "ref_r_pred": float(rp_sp.item()),
                        "ref_a": float(ai.item()), "ref_k": float(ki.item()), "ref_c": float(ci.item()),
                        "ref_rul": float(rul), "t0": float(sp), "L0": float(L0_te), "L_eol": float(L_eol_te),
                        "true_eol": float(ev["true_eol"]) if ev["true_eol"] is not None else None,
                    }

        if ds == "calce" and seed == 1:
            ck_path = CKPT_DIR / "calce_dualode_gdn_d32_l2_s1.pt"
            torch.save({
                "state_dict": model.state_dict(),
                "init_dual": inits["dual"],
                "mod_scale": MOD_SCALE,
                "d_model": 32, "num_layers": 2, "num_heads": 4, "head_dim": 8,
                "n_active_params": n_params_gdn,
                "width": width, "lo": lo, "hi": hi, "unit": unit, "threshold": threshold,
                "onestep_mae_ah": onestep_mae,
                "persistence_mae_ah": persist_1s_mae,
                "ref_sp500": sp_dbg,
            }, ck_path)
            print(f"  [saved] {ck_path} ({n_params_gdn:,} active params, 0 dead!)", flush=True)

        sp_str = " | ".join(f"SP{sp}:{gdn_per_sp[str(sp)][-1]['full_mae']:.4f}(AE={gdn_per_sp[str(sp)][-1]['ana_ae']:.1f})" for sp in sps)
        print(f"  seed {seed} ({time.time()-t0_w:.1f}s, {n_params_gdn:,}p, 1s={onestep_mae:.5f}): {sp_str}", flush=True)

    summary = {}
    for sp in sps:
        k_sp = str(sp)
        summary[k_sp] = {
            "linear": out_lin[k_sp],
            "pos_global": out_pos[k_sp],
            "dual_global": out_dual[k_sp],
            "dual_mlp4": agg_list(mlp_per_sp[k_sp]),
            "dual_patchformer": agg_list(pf_per_sp[k_sp]),
            "dual_gdn_fused": agg_list(gdn_per_sp[k_sp]),
        }
        g = summary[k_sp]["dual_gdn_fused"]
        pf = summary[k_sp]["dual_patchformer"]
        m = summary[k_sp]["dual_mlp4"]
        dg = summary[k_sp]["dual_global"]
        ln = summary[k_sp]["linear"]
        fa = lambda v: f"{v:.1f}" if v is not None else "N/A"
        print(f"  >>> {ds.upper()} SP{sp}: GDN={g['full_mae_mean']:.5f}±{g['full_mae_std']:.5f}(AE={fa(g['ana_ae_mean'])}, cross={g['disc_cross']}/5) | "
              f"PF={pf['full_mae_mean']:.5f}(AE={fa(pf['ana_ae_mean'])}) | "
              f"MLP4={m['full_mae_mean']:.5f}(AE={fa(m['ana_ae_mean'])}) | "
              f"Glob={dg['full_mae']:.5f}(AE={fa(dg['ana_ae'])}) | Lin={ln['full_mae']:.5f}(AE={fa(ln['ana_ae'])})", flush=True)

    return {
        "dataset": ds, "test_cell": test, "train_cells": list(cells),
        "width": width, "threshold": threshold, "lo": lo, "hi": hi, "unit": unit,
        "n_active_params_gdn": n_params_gdn, "n_params_pf": n_params_pf,
        "global_inits": inits,
        "persistence_1s_mae": persist_1s_mae,
        "onestep_mae_mean": float(np.mean(onestep_maes)),
        "onestep_mae_std": float(np.std(onestep_maes)),
        "summary_per_sp": summary,
        "raw_mlp4": mlp_per_sp, "raw_pf": pf_per_sp, "raw_gdn": gdn_per_sp,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running EXP A (Round-2 Hardened, TRUE 0% dead code, mixed horizons) on {device}", flush=True)
    t0 = time.time()
    out = {ds: run_dataset(ds, sps, hm, device) for ds, sps, hm in SPECS}
    path = OUT_DIR / "exp_a_zeroshot_dual_ode.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nEXP A DONE in {(time.time()-t0)/60:.1f} min -> {path}", flush=True)


if __name__ == "__main__":
    main()
