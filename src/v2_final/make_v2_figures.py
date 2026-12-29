"""Generate publication vector figures for the upgraded manuscript (Exp A, Exp C, Exp D).

Outputs (direct vector PDFs in paper/ + 300 DPI previews in src/pub_figures/cache/previews/):
  1. paper/fig_rollout.pdf           — 2x2 zero-shot Dual-Mechanism ODE trajectories (CALCE, TJU, PANASONIC, GOTION)
  2. paper/fig_mit124_dual_track.pdf — 1x3 official MIT-124 dual-track Nested SCP + fleet maintenance utility
  3. paper/fig_dep_memctx.pdf        — Split-SRAM memory scaling (single-buffer fp32 state vs PatchFormer & naive attn.)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "pub_figures"))

from make_figures import load_series  # noqa: E402
from style import (  # noqa: E402
    CRIMSON,
    CRIMSON_LIGHT,
    DOUBLE_W,
    INK,
    OCHRE,
    OCHRE_LIGHT,
    SINGLE_W,
    SLATE,
    STEEL,
    TEAL,
    TERRACOTTA,
    apply_pub_style,
    panel_tag,
    save_pub_figure,
)

RES_DIR = ROOT / "src" / "v2_final" / "results"


def dual_ode_curve(t0: float, L0: float, h: np.ndarray, a: float, k: float, c: float) -> np.ndarray:
    """Closed-form Two-Mechanism Degradation Law (SEI sqrt(t) + Exponential Knee)."""
    sei = a * (np.sqrt(t0 + h) - math.sqrt(t0))
    ks = max(k, 1e-6)
    kh = np.minimum(ks * h, 15.0)
    return L0 + sei + (np.expm1(kh) / ks) * (ks * L0 + c)


def make_fig_rollout() -> None:
    apply_pub_style()
    data = json.loads((RES_DIR / "exp_a_zeroshot_dual_ode.json").read_text(encoding="utf-8"))

    panels = [
        ("calce", 300, "a", "CALCE CS2_35 (SP300)"),
        ("tju", 200, "b", "TJU CY25_1 (SP200)"),
        ("panasonic", 300, "c", "PANASONIC Cell03 (SP300)"),
        ("gotion", 450, "d", "GOTION Cell01 (SP450)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_W, 4.05))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.105, wspace=0.18, hspace=0.33)

    for ax, (ds, sp, tag, title) in zip(axes.flat, panels):
        rec = data[ds]
        caps, _tr, te, W, _sps, th = load_series(ds)
        full_ah = np.asarray(caps[te], dtype=np.float64)
        lo, unit = float(rec["lo"]), float(rec["unit"])
        seq_te = (full_ah - lo) / unit
        steps = len(seq_te) - sp
        h_arr = np.arange(1, steps + 1, dtype=np.float64)

        q0 = float(np.max(seq_te[:sp]))
        L0 = max(q0 - float(seq_te[sp - 1]), 0.0)

        # Global DualODE (train-only)
        gp = rec["global_inits"]["dual"]
        Lp_glob = dual_ode_curve(float(sp), L0, h_arr, gp["a"], gp["k"], gp["c"])
        pred_glob = (q0 - Lp_glob) * unit + lo

        # GDN-2-Edge seed 1 (zero-shot train-only)
        g1 = rec["raw_gdn"][str(sp)][0]
        Lp_gdn = dual_ode_curve(float(sp), L0, h_arr, g1["a"], g1["k"], g1["c"])
        pred_gdn = (q0 - Lp_gdn) * unit + lo

        # Parameter-free linear extrapolation of launch window
        hist_ah = full_ah[sp - W : sp]
        sl, ic = np.polyfit(np.arange(W, dtype=np.float64), hist_ah, 1)
        pred_lin = sl * np.arange(W, W + steps, dtype=np.float64) + ic

        pre_len = min(sp, max(85, int(0.22 * steps)))
        x_pre = np.arange(sp - pre_len, sp + 1)
        y_pre = full_ah[sp - pre_len : sp + 1]
        x_roll = np.arange(sp, sp + steps)
        truth = full_ah[sp : sp + steps]

        ax.axvspan(x_pre[0], sp, color="#F1F5F9", alpha=0.9, lw=0, zorder=0)
        ax.plot(x_pre, y_pre, color=SLATE, lw=0.90, alpha=0.72, zorder=2)
        ax.plot(x_roll, truth, color=INK, lw=1.20, zorder=3)
        ax.plot(x_roll, pred_lin, color=SLATE, lw=0.95, ls=(0, (3, 1.8)), zorder=3.5)
        ax.plot(x_roll, pred_glob, color=STEEL, lw=1.05, ls="-.", zorder=4)
        ax.plot(x_roll, pred_gdn, color=OCHRE, lw=1.35, zorder=5)

        ax.axvline(sp, color=SLATE, lw=0.80, ls=":", zorder=2)
        ax.axhline(th, color=CRIMSON, lw=0.80, ls="--", zorder=2)

        y_ref = np.concatenate([y_pre, truth, pred_glob, pred_gdn, [th]])
        ymin, ymax = float(y_ref.min()), float(y_ref.max())
        yr = max(ymax - ymin, 1e-3)
        ax.set_ylim(ymin - 0.14 * yr, ymax + 0.16 * yr)
        tx = len(x_pre) + steps
        ax.set_xlim(x_pre[0] - 0.02 * tx, x_roll[-1] + 0.025 * tx)

        ax.text(x_pre[0] + 0.015 * tx, th + 0.028 * yr, f"EOL {th:g} Ah",
                ha="left", va="bottom", fontsize=5.8, color=CRIMSON,
                bbox=dict(boxstyle="square,pad=0.05", fc="#F1F5F9", ec="none", alpha=0.88))

        sm = rec["summary_per_sp"][str(sp)]["dual_gdn_fused"]
        mae_m = sm["full_mae_mean"]
        ae_m = sm["ana_ae_mean"]
        cross_str = f"{sm['disc_cross']}/{sm['disc_total']} cross"
        if ds == "gotion":
            note = f"MAE {mae_m:.4f} Ah\nanaAE {ae_m:.1f} cyc ({cross_str})"
        else:
            note = f"MAE {mae_m:.4f} Ah\nRUL AE {ae_m:.1f} cyc ({cross_str})"

        ax.text(
            0.97, 0.94, note,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=5.9, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.22", fc=OCHRE_LIGHT, ec=OCHRE, lw=0.45),
        )

        panel_tag(ax, tag, title, fontsize=8.3)
        if tag in ("c", "d"):
            ax.set_xlabel("Cycle")
        if tag in ("a", "c"):
            ax.set_ylabel("Capacity (Ah)")

    handles = [
        Line2D([0], [0], color=INK, lw=1.25, label="Measured"),
        Line2D([0], [0], color=OCHRE, lw=1.35, label="GDN-2-Edge + Dual-ODE (zero-shot)"),
        Line2D([0], [0], color=STEEL, lw=1.05, ls="-.", label="Dual-ODE Global (train-only)"),
        Line2D([0], [0], color=SLATE, lw=0.95, ls=(0, (3, 1.8)), label="Linear fit (launch window)"),
        Line2D([0], [0], color=CRIMSON, lw=0.85, ls="--", label="EOL threshold"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.525, 0.975),
        ncol=5, handlelength=1.8, columnspacing=1.1, fontsize=6.5,
    )
    save_pub_figure(fig, "fig_rollout")


def make_fig_mit124() -> None:
    apply_pub_style()
    data = json.loads((RES_DIR / "exp_c_mit124_dual_track.json").read_text(encoding="utf-8"))
    arms = data["arms"]

    order = [
        # Track C1 (Raw 5-ch BMS stream)
        ("gdn_ultralite_seq_ode", "GDN-2-UltraLite\n(17K p)", "C1", TEAL),
        ("mlp_raw5_ode", "MLP-Raw5\n(0.5K p)", "C1", STEEL),
        ("patchformer_seq_ode", "PatchFormer\n(97K p)", "C1", TERRACOTTA),
        ("patchtst_seq_ode", "PatchTST\n(5.4K p)", "C1", SLATE),
        # Track C2 (16 hand-crafted Severson features)
        ("severson_ridge", "Severson Ridge\n(17 p)", "C2", "#475569"),
        ("mlp_fpre_ode", "MLP-F16\n(0.6K p)", "C2", OCHRE),
        ("gdn_ultralite_fpre_ode", "GDN-2-UL+F16\n(17K p)", "C2", "#0D9488"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.75), gridspec_kw={"width_ratios": [1.22, 1.05, 0.98]})
    fig.subplots_adjust(left=0.118, right=0.985, top=0.815, bottom=0.285, wspace=0.31)

    # Panel (a): Nested 5-Fold RUL Error (mean bar + median diamond)
    ax = axes[0]
    y_pos = np.array([6.2, 5.2, 4.2, 3.2, 1.9, 0.9, -0.1])
    for yp, (key, label, trk, col) in zip(y_pos, order):
        nc = arms[key]["nested_cv5_scp"]
        mean_ae, med_ae = nc["ae_mean"], nc["ae_median"]
        alpha = 0.88 if trk == "C1" else 0.72
        ax.barh(yp, mean_ae, height=0.66, color=col, alpha=alpha, edgecolor="white", lw=0.4, zorder=3)
        ax.plot(med_ae, yp, "D", color="white", mec=INK, mew=0.8, ms=3.4, zorder=4)
        ax.text(mean_ae + 4.5, yp, f"{mean_ae:.0f}", va="center", ha="left", fontsize=5.6, color=INK, fontweight="bold")

    ax.axhline(2.55, color=SLATE, lw=0.75, ls="--", zorder=2)
    ax.text(298, 6.72, "Track C1: Raw 5-ch", ha="right", va="bottom", fontsize=5.4, fontweight="bold", color=TEAL)
    ax.text(298, 2.40, "Track C2: 16 Severson", ha="right", va="top", fontsize=5.4, fontweight="bold", color=SLATE)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([o[1] for o in order], fontsize=5.6)
    ax.set_xlim(0, 305)
    ax.set_ylim(-0.65, 7.15)
    ax.set_xlabel("RUL error (cycles)")
    h_a = [
        Patch(fc=SLATE, alpha=0.8, label="Mean AE"),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=INK, mew=0.8, ms=3.4, label="Median AE"),
    ]
    ax.legend(handles=h_a, loc="lower right", fontsize=5.3, handletextpad=0.4, borderpad=0.2)
    panel_tag(ax, "a", "Nested 5-Fold RUL Error", fontsize=8.0)

    # Panel (b): Strict Nested SCP (90% / 95%) Coverage vs Median Width (clean zero-overlap legend)
    ax = axes[1]
    ax.axhline(90.0, color=SLATE, lw=0.65, ls=":", zorder=1)
    ax.axhline(95.0, color=CRIMSON, lw=0.65, ls="--", zorder=1)

    short_legend = [
        ("gdn_ultralite_seq_ode", "GDN-2-UL", TEAL),
        ("mlp_raw5_ode", "MLP-Raw5", STEEL),
        ("patchformer_seq_ode", "PatchFormer", TERRACOTTA),
        ("patchtst_seq_ode", "PatchTST", SLATE),
        ("severson_ridge", "Ridge", "#475569"),
        ("mlp_fpre_ode", "MLP-F16", OCHRE),
        ("gdn_ultralite_fpre_ode", "GDN-2-UL+F16", "#0D9488"),
    ]
    for key, _lbl, trk, col in order:
        nc = arms[key]["nested_cv5_scp"]
        w90, c90 = nc["scp_90"]["med_width"], nc["scp_90"]["cov"] * 100.0
        w95, c95 = nc["scp_95"]["med_width"], nc["scp_95"]["cov"] * 100.0
        ax.plot([w90, w95], [c90, c95], color=col, lw=1.05, alpha=0.65, zorder=2)
        ax.scatter([w90], [c90], s=24, fc="white", ec=col, lw=1.15, zorder=4)
        ax.scatter([w95], [c95], s=26, fc=col, ec="white", lw=0.45, marker="s", zorder=5)

    # Unambiguous non-overlapping callouts for the three headline anchors only
    ax.annotate("GDN-2-UL", xy=(959, 96.77), xytext=(1010, 97.95),
                fontsize=4.9, fontweight="bold", color=TEAL, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=TEAL, shrinkA=1, shrinkB=2.5))
    ax.annotate("PatchFormer", xy=(1554, 96.45), xytext=(1554, 97.55),
                fontsize=4.8, color=TERRACOTTA, ha="center", va="bottom")
    ax.annotate("Ridge", xy=(348, 91.61), xytext=(348, 90.62),
                fontsize=4.8, color="#475569", ha="center", va="top")

    ax.set_xlim(250, 1700)
    ax.set_ylim(88.6, 98.8)
    ax.set_xlabel("Median interval width (cycles)")
    ax.set_ylabel("Empirical coverage (%)")
    h_b = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=INK, mew=1.0, ms=3.7, label="90%"),
        Line2D([0], [0], marker="s", color="none", mfc=INK, mec="white", mew=0.4, ms=3.9, label="95%"),
    ] + [Line2D([0], [0], color=c, lw=1.6, label=nm) for _, nm, c in short_legend]
    ax.legend(handles=h_b, loc="upper center", bbox_to_anchor=(0.50, -0.255),
              fontsize=4.6, ncol=3, handlelength=1.1, columnspacing=0.65,
              handletextpad=0.32, borderpad=0.15, frameon=False)
    panel_tag(ax, "b", "Nested SCP Coverage vs. Width", fontsize=8.0)

    # Panel (c): Fleet Maintenance Cost Utility across C_fail / C_prev
    ax = axes[2]
    ratios = np.array([5, 10, 20], dtype=float)
    gdn_u = arms["gdn_ultralite_seq_ode"]["fleet_utility"]
    rdg_u = arms["severson_ridge"]["fleet_utility"]

    y_pt = [gdn_u[str(int(r))]["point"] for r in ratios]
    y_90 = [gdn_u[str(int(r))]["scp90_lo"] for r in ratios]
    y_95 = [gdn_u[str(int(r))]["scp95_lo"] for r in ratios]
    y_rd = [rdg_u[str(int(r))]["scp95_lo"] for r in ratios]

    ax.plot(ratios, y_pt, "o-", color=TERRACOTTA, lw=1.35, ms=3.8, label="GDN-2-UL point RUL", zorder=4)
    ax.plot(ratios, y_90, "^-", color=OCHRE, lw=1.20, ms=3.6, label="GDN-2-UL SCP 90%", zorder=4)
    ax.plot(ratios, y_95, "s-", color=TEAL, lw=1.40, ms=3.8, label="GDN-2-UL SCP 95%", zorder=5)
    ax.plot(ratios, y_rd, "d--", color=SLATE, lw=1.05, ms=3.2, label="Ridge SCP 95% (C2)", zorder=3)

    ax.annotate(
        f"{y_pt[-1]/y_95[-1]:.1f}× lower\n({y_pt[-1]:.2f} → {y_95[-1]:.2f})",
        xy=(20, y_95[-1]), xytext=(14.0, 4.1),
        fontsize=5.3, fontweight="bold", color=TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#E6F4F1", ec=TEAL, lw=0.45),
        arrowprops=dict(arrowstyle="->", lw=0.75, color=TEAL, shrinkA=2, shrinkB=4),
    )
    ax.text(20.0, y_pt[-1] + 0.45, f"{y_pt[-1]:.2f}", fontsize=5.2, color=TERRACOTTA, fontweight="bold", ha="center")

    ax.set_xticks([5, 10, 20])
    ax.set_xticklabels(["5:1", "10:1", "20:1"])
    ax.set_xlim(4.0, 21.8)
    ax.set_ylim(0.5, 14.5)
    ax.set_xlabel("Failure / preventive cost ratio")
    ax.set_ylabel("Mean cost per cell ($C_{\\mathrm{prev}}{=}1$)")
    ax.legend(loc="upper left", fontsize=5.2, handlelength=1.6, borderpad=0.2)
    panel_tag(ax, "c", "Fleet Maintenance Cost", fontsize=8.0)

    fig.suptitle(
        "Official MIT-Stanford 124-Cell Benchmark (41+43+40, 5 seeds, zero-leakage calibration)",
        fontsize=8.3, fontweight="bold", color=INK, y=0.965,
    )
    save_pub_figure(fig, "fig_mit124_dual_track")


def make_fig_deploy() -> None:
    apply_pub_style()
    exp_d = json.loads((RES_DIR / "exp_d_stm32_unified.json").read_text(encoding="utf-8"))
    b_base = exp_d["binaries"]["d64_l2_fp32s"]
    b_edge = exp_d["binaries"]["d32_l2_unified_ode"]
    base_ccm_32 = b_base["single_host"]["ccm_heap_peak_arm_bytes"] / 1024.0
    edge_ccm_32 = b_edge["single_host"]["ccm_heap_peak_arm_bytes"] / 1024.0

    ATTN_H = 4
    STATE_BASE_KB = 8.0   # single shared fp32 buffer: 4*16*32*4 B
    STATE_EDGE_KB = 2.0   # single shared fp32 buffer: 4*8*16*4 B
    CCM_KB = 64.0
    TOTAL_SRAM_KB = 192.0

    tokens = np.array([32, 64, 128, 256, 512, 1024], dtype=float)
    L_tail = np.geomspace(14.0, 32.0, 40)
    attn_kb = ATTN_H * tokens ** 2 * 4.0 / 1024.0
    # Streaming CCM pool = single shared fp32 state + 4 * L * d * 4 B
    base_ccm_fn = lambda L: STATE_BASE_KB + L * 64.0 * 16.0 / 1024.0
    edge_ccm_fn = lambda L: STATE_EDGE_KB + L * 32.0 * 16.0 / 1024.0

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.95))
    fig.subplots_adjust(left=0.175, right=0.965, top=0.905, bottom=0.355)

    # Naive materialized softmax attention O(L^2)
    ax.plot(L_tail, ATTN_H * L_tail ** 2 * 4.0 / 1024.0, color=TERRACOTTA, lw=1.25, zorder=2)
    ax.plot(tokens, attn_kb, "o-", color=TERRACOTTA, lw=1.25, ms=3.2, zorder=4)

    # Streaming CCM heap (single shared fp32 state + 4*L*d*4 B)
    ax.plot(L_tail, base_ccm_fn(L_tail), color=STEEL, lw=1.20, zorder=2)
    ax.plot(tokens, base_ccm_fn(tokens), "s-", color=STEEL, lw=1.20, ms=3.0, zorder=4)
    ax.plot(L_tail, edge_ccm_fn(L_tail), color=TEAL, lw=1.30, zorder=2)
    ax.plot(tokens, edge_ccm_fn(tokens), "^-", color=TEAL, lw=1.30, ms=3.2, zorder=5)

    # Fixed O(1) shared fp32 state buffers
    L_all = np.array([14.0, 1280.0])
    ax.plot(L_all, [STATE_BASE_KB, STATE_BASE_KB], "--", color=STEEL, lw=1.05, alpha=0.85, zorder=2)
    ax.plot(L_all, [STATE_EDGE_KB, STATE_EDGE_KB], ":", color=TEAL, lw=1.20, alpha=0.95, zorder=2)

    # Measured PatchFormer(16) single attention-score tensor [1, 8, 32, 32] = 32.0 KB (JSON-backed!)
    pf_single_kb = exp_d["patchformer_mem_ref"]["enc1_p2_w64"]["max_single_tensor_bytes"] / 1024.0
    ax.plot([32.0], [pf_single_kb], "D", ms=4.8, mfc="#F5F3FF", mec="#7E22CE", mew=1.15, zorder=6)
    ax.annotate(
        f"PF(16) score tensor (H=8)\n[1,8,32,32] = {pf_single_kb:.0f} KB",
        xy=(32.0, pf_single_kb), xytext=(15.5, 420.0),
        fontsize=4.65, color="#6B21A8", fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F5F3FF", ec="#7E22CE", lw=0.45),
        arrowprops=dict(arrowstyle="->", lw=0.65, color="#7E22CE", shrinkA=1, shrinkB=3.5,
                        connectionstyle="arc3,rad=-0.22"),
    )

    # Hardware limits
    ax.axhspan(TOTAL_SRAM_KB, 32768.0, color=CRIMSON_LIGHT, alpha=0.36, lw=0, zorder=0)
    ax.axhline(TOTAL_SRAM_KB, color=CRIMSON, lw=0.80, ls=":", zorder=2)
    ax.axhline(CCM_KB, color=OCHRE, lw=0.75, ls="-.", zorder=2)

    ax.text(1240.0, TOTAL_SRAM_KB * 0.85, "Total SRAM: 192 KB",
            fontsize=4.85, color=CRIMSON, fontweight="bold", ha="right", va="top")
    ax.text(1240.0, CCM_KB * 0.86, "CCM bank: 64 KB",
            fontsize=4.85, color=OCHRE, fontweight="bold", ha="right", va="top")

    # Highlight measured L=32 points from Exp D JSON
    ax.plot([32.0], [base_ccm_32], "s", ms=4.8, mfc="white", mec=STEEL, mew=1.15, zorder=6)
    ax.plot([32.0], [edge_ccm_32], "^", ms=5.0, mfc="white", mec=TEAL, mew=1.15, zorder=6)
    ax.annotate(
        f"L=32: {edge_ccm_32:.1f} KB (Edge)\n{base_ccm_32:.1f} KB (Base)",
        xy=(32.0, edge_ccm_32), xytext=(46.0, 4.1),
        fontsize=4.8, color=INK, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.45),
        arrowprops=dict(arrowstyle="->", lw=0.65, color=TEAL, shrinkA=1, shrinkB=3.0,
                        connectionstyle="arc3,rad=-0.15"),
    )

    ax.text(560.0, 14000.0, "16 MB at L=1024",
            fontsize=5.2, color=TERRACOTTA, fontweight="bold", ha="right", va="top")
    ax.text(1200.0, base_ccm_fn(1024.0) * 1.18, "1.03 MB",
            fontsize=4.9, color=STEEL, fontweight="bold", ha="right", va="bottom")
    ax.text(1200.0, edge_ccm_fn(1024.0) * 0.82, "514 KB",
            fontsize=4.9, color=TEAL, fontweight="bold", ha="right", va="top")
    ax.text(1240.0, STATE_BASE_KB * 1.18, "Base state: 8 KB O(1)",
            fontsize=4.7, color=STEEL, ha="right", va="bottom")
    ax.text(1240.0, STATE_EDGE_KB * 1.22, "Edge state: 2 KB O(1)",
            fontsize=4.7, color=TEAL, ha="right", va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlim(14.0, 1380.0)
    ax.set_ylim(1.2, 32768.0)

    ax.set_xticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512", "1024"])
    ax.xaxis.set_minor_formatter(NullFormatter())

    yticks = [2.0, 8.0, 32.0, 64.0, 192.0, 1024.0, 4096.0, 16384.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v / 1024.0:g} MB" if v >= 1024.0 else f"{v:g} KB" for v in yticks])
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel("Context length $L$ (tokens)")
    ax.set_ylabel("Memory (KB / MB)")
    ax.set_title("Single-Buffer fp32 State vs. Buffer Scaling", loc="left", fontsize=8.2, color=INK, pad=5.0)

    handles = [
        Line2D([0], [0], color=TERRACOTTA, lw=1.25, marker="o", ms=3.0, label="Softmax attn. ($H{=}4$, $4HL^2$)"),
        Line2D([0], [0], color=STEEL, lw=1.20, marker="s", ms=2.9, label="Base CCM ($8{+}L$ KB)"),
        Line2D([0], [0], color=TEAL, lw=1.30, marker="^", ms=3.1, label="Edge CCM ($2{+}0.5L$ KB)"),
        Line2D([0], [0], color=STEEL, lw=1.05, ls="--", label="Base state: 8 KB ($O(1)$)"),
        Line2D([0], [0], color=TEAL, lw=1.20, ls=":", label="Edge state: 2 KB ($O(1)$)"),
        Line2D([0], [0], marker="D", color="none", mfc="#F5F3FF", mec="#7E22CE", mew=1.0, ms=3.8, label="PF(16) tensor ($H{=}8$, 32 KB)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.24),
              ncol=2, fontsize=5.1, columnspacing=0.8, handlelength=1.7)

    save_pub_figure(fig, "fig_dep_memctx")


def main() -> None:
    make_fig_rollout()
    make_fig_mit124()
    make_fig_deploy()


if __name__ == "__main__":
    main()
