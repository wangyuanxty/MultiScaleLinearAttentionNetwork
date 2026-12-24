"""Figure 8: State vs. buffer memory scaling (honest O(1) state vs O(L) C scratch vs O(L^2) naive attn)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from style import (
    CRIMSON, CRIMSON_LIGHT, INK, SINGLE_W, SLATE, STEEL, TEAL, TERRACOTTA,
    apply_pub_style, save_pub_figure,
)

ATTN_H = 4
STATE_FP32_KB = 48.0   # 6 layers * 4 * 16 * 32 * 4 B
STATE_Q16_KB = 24.0    # 6 layers * 4 * 16 * 32 * 2 B (deployed int16 state)
SRAM_KB = 192.0        # STM32F407ZGT6 total SRAM

TOKENS = np.array([32, 64, 128, 256, 512, 1024], dtype=float)
ATTN_KB = ATTN_H * TOKENS ** 2 * 4.0 / 1024.0
# Current C stream activation buffers: h[0..2] + tmp (4*L*64) + ms_cross k/v (L*(32+64)) = 352*L fp32 floats = 1.375*L KB
SCRATCH_KB = (352.0 * 4.0 / 1024.0) * TOKENS


def _kb_fmt(v: float) -> str:
    return f"{v / 1024.0:g} MB" if v >= 1024.0 else f"{v:g} KB"


def main() -> None:
    apply_pub_style()
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.65))
    fig.subplots_adjust(left=0.175, right=0.965, top=0.905, bottom=0.33)

    L_tail = np.geomspace(12.5, 32.0, 48)
    ax.plot(L_tail, ATTN_H * L_tail ** 2 * 4.0 / 1024.0, color=TERRACOTTA, lw=1.25, zorder=2)
    ax.plot(L_tail, (352.0 * 4.0 / 1024.0) * L_tail, color=STEEL, lw=1.25, zorder=2)
    ax.plot(L_tail, np.full_like(L_tail, STATE_FP32_KB), "--", color=TEAL, lw=1.20, zorder=2)
    ax.plot(L_tail, np.full_like(L_tail, STATE_Q16_KB), ":", color=TEAL, lw=1.35, zorder=2)

    ax.plot(TOKENS, ATTN_KB, "o-", color=TERRACOTTA, lw=1.25, ms=3.4, zorder=4)
    ax.plot(TOKENS, SCRATCH_KB, "s-", color=STEEL, lw=1.25, ms=3.2, zorder=4)
    ax.plot(TOKENS, np.full_like(TOKENS, STATE_FP32_KB), "^--", color=TEAL, lw=1.20, ms=3.4, zorder=5)
    ax.plot(TOKENS, np.full_like(TOKENS, STATE_Q16_KB), "v:", color=TEAL, lw=1.35, ms=3.4, zorder=5)

    # Shaded SRAM violation zone (> 192 KB)
    ax.axhspan(SRAM_KB, 32768.0, color=CRIMSON_LIGHT, alpha=0.40, lw=0, zorder=0)
    ax.axhline(SRAM_KB, color=CRIMSON, lw=0.75, ls=":", zorder=2)
    ax.text(1220.0, SRAM_KB * 0.86, "STM32F407 SRAM (192 KB)",
            fontsize=5.8, color=CRIMSON, fontweight="bold", ha="right", va="top")

    # Highlight deployed L=32 point
    ax.plot([32.0], [ATTN_KB[0]], "o", ms=5.0, mfc="white", mec=TERRACOTTA, mew=1.25, zorder=6)
    ax.plot([32.0], [SCRATCH_KB[0]], "s", ms=5.0, mfc="white", mec=STEEL, mew=1.25, zorder=6)
    ax.plot([32.0], [STATE_Q16_KB], "v", ms=5.0, mfc="white", mec=TEAL, mew=1.25, zorder=6)

    ax.annotate(
        "L=32: 24 KB int16 state\n+ 44 KB scratch (< 192 KB)",
        xy=(32.0, SCRATCH_KB[0]), xytext=(14.5, 1200.0),
        fontsize=5.8, color=INK, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.5),
        arrowprops=dict(arrowstyle="->", lw=0.7, color=SLATE, shrinkA=1, shrinkB=2.5),
    )

    ax.text(1220.0, STATE_FP32_KB * 1.14, "fp32 state: 48 KB (O(1))",
            fontsize=5.8, color=TEAL, fontweight="bold", ha="right", va="bottom")
    ax.text(1220.0, STATE_Q16_KB * 0.72, "int16 state: 24 KB (O(1))",
            fontsize=5.8, color=TEAL, fontweight="bold", ha="right", va="top")
    ax.text(560.0, 14500.0, "16 MB at L=1024",
            fontsize=5.8, color=TERRACOTTA, fontweight="bold", ha="right", va="top")
    ax.text(1200.0, SCRATCH_KB[-1] * 1.25, "1.38 MB",
            fontsize=5.6, color=STEEL, fontweight="bold", ha="right", va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlim(12.5, 1380.0)
    ax.set_ylim(2.0, 32768.0)

    ax.set_xticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512", "1024"])
    ax.xaxis.set_minor_formatter(NullFormatter())

    yticks = [4.0, 16.0, 48.0, 192.0, 1024.0, 4096.0, 16384.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels([_kb_fmt(v) for v in yticks])
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel("Context length $L$ (tokens)")
    ax.set_ylabel("Memory (KB / MB)")
    ax.set_title("State vs. Buffer Memory Scaling", loc="left", fontsize=8.4, color=INK, pad=5.0)

    handles = [
        Line2D([0], [0], color=TERRACOTTA, lw=1.25, marker="o", ms=3.2, label="Naive attn. scores ($HL^2{\\times}4$ B)"),
        Line2D([0], [0], color=STEEL, lw=1.25, marker="s", ms=3.0, label="Ours: C stream scratch ($O(L)$)"),
        Line2D([0], [0], color=TEAL, lw=1.20, ls="--", marker="^", ms=3.2, label="Ours: state fp32 (48 KB)"),
        Line2D([0], [0], color=TEAL, lw=1.35, ls=":", marker="v", ms=3.2, label="Ours: state int16 (24 KB)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.25),
              ncol=2, fontsize=5.8, columnspacing=0.9, handlelength=1.8)

    save_pub_figure(fig, "fig_dep_memctx")


if __name__ == "__main__":
    main()
