"""Figure 8: Split-SRAM memory scaling (O(1) state vs O(L) unchunked C RAM vs O(L^2) naive attn)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from style import (
    CRIMSON, CRIMSON_LIGHT, INK, OCHRE, SINGLE_W, SLATE, STEEL, TEAL, TERRACOTTA,
    apply_pub_style, save_pub_figure,
)

ATTN_H = 4
STATE_FP32_KB = 48.0   # 6 layers * 4 * 16 * 32 * 4 B
STATE_Q16_KB = 24.0    # 6 layers * 4 * 16 * 32 * 2 B (deployed int16 state)
CCM_KB = 64.0          # STM32F407ZGT6 CCM RAM (pool allocator bank)
MAIN_SRAM_KB = 128.0   # STM32F407ZGT6 main SRAM (static + stack)

TOKENS = np.array([32, 64, 128, 256, 512, 1024], dtype=float)
ATTN_KB = ATTN_H * TOKENS ** 2 * 4.0 / 1024.0
# Total unchunked C working memory: 24 KB int16 state + 1.375*L KB scratch + ~20 KB stack/overhead
SCRATCH_TOTAL_KB = 44.0 + 1.375 * TOKENS


def _kb_fmt(v: float) -> str:
    return f"{v / 1024.0:g} MB" if v >= 1024.0 else f"{v:g} KB"


def main() -> None:
    apply_pub_style()
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.72))
    fig.subplots_adjust(left=0.175, right=0.965, top=0.905, bottom=0.335)

    L_tail = np.geomspace(12.5, 32.0, 48)
    ax.plot(L_tail, ATTN_H * L_tail ** 2 * 4.0 / 1024.0, color=TERRACOTTA, lw=1.25, zorder=2)
    ax.plot(L_tail, 44.0 + 1.375 * L_tail, color=STEEL, lw=1.25, zorder=2)
    ax.plot(L_tail, np.full_like(L_tail, STATE_FP32_KB), "--", color=TEAL, lw=1.20, zorder=2)
    ax.plot(L_tail, np.full_like(L_tail, STATE_Q16_KB), ":", color=TEAL, lw=1.35, zorder=2)

    ax.plot(TOKENS, ATTN_KB, "o-", color=TERRACOTTA, lw=1.25, ms=3.4, zorder=4)
    ax.plot(TOKENS, SCRATCH_TOTAL_KB, "s-", color=STEEL, lw=1.25, ms=3.2, zorder=4)
    ax.plot(TOKENS, np.full_like(TOKENS, STATE_FP32_KB), "^--", color=TEAL, lw=1.20, ms=3.4, zorder=5)
    ax.plot(TOKENS, np.full_like(TOKENS, STATE_Q16_KB), "v:", color=TEAL, lw=1.35, ms=3.4, zorder=5)

    # Split-SRAM limits: 64 KB CCM (pool) and 128 KB main SRAM (violation zone > 128 KB)
    ax.axhspan(MAIN_SRAM_KB, 32768.0, color=CRIMSON_LIGHT, alpha=0.40, lw=0, zorder=0)
    ax.axhline(MAIN_SRAM_KB, color=CRIMSON, lw=0.80, ls=":", zorder=2)
    ax.axhline(CCM_KB, color=OCHRE, lw=0.75, ls="-.", zorder=2)

    ax.text(1220.0, MAIN_SRAM_KB * 1.12, "Main SRAM limit (128 KB)",
            fontsize=5.5, color=CRIMSON, fontweight="bold", ha="right", va="bottom")
    ax.text(1220.0, CCM_KB * 1.12, "CCM RAM bank (64 KB)",
            fontsize=5.5, color=OCHRE, fontweight="bold", ha="right", va="bottom")

    # Highlight deployed L=32 point
    ax.plot([32.0], [ATTN_KB[0]], "o", ms=5.0, mfc="white", mec=TERRACOTTA, mew=1.25, zorder=6)
    ax.plot([32.0], [SCRATCH_TOTAL_KB[0]], "s", ms=5.0, mfc="white", mec=STEEL, mew=1.25, zorder=6)
    ax.plot([32.0], [STATE_Q16_KB], "v", ms=5.0, mfc="white", mec=TEAL, mew=1.25, zorder=6)

    ax.annotate(
        "L=32: 56.1 KB in CCM\n(~90 KB total SRAM)",
        xy=(32.0, SCRATCH_TOTAL_KB[0]), xytext=(14.0, 950.0),
        fontsize=5.6, color=INK, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.5),
        arrowprops=dict(arrowstyle="->", lw=0.7, color=SLATE, shrinkA=1, shrinkB=2.5),
    )

    ax.text(840.0, 35.0, "fp32 state: 48 KB (O(1))",
            fontsize=5.3, color=TEAL, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))
    ax.text(1220.0, STATE_Q16_KB * 0.70, "int16 state: 24 KB (O(1))",
            fontsize=5.3, color=TEAL, fontweight="bold", ha="right", va="top")
    ax.text(560.0, 14500.0, "16 MB at L=1024",
            fontsize=5.6, color=TERRACOTTA, fontweight="bold", ha="right", va="top")
    ax.text(1200.0, SCRATCH_TOTAL_KB[-1] * 1.24, "1.42 MB",
            fontsize=5.5, color=STEEL, fontweight="bold", ha="right", va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlim(12.5, 1380.0)
    ax.set_ylim(4.0, 32768.0)

    ax.set_xticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512", "1024"])
    ax.xaxis.set_minor_formatter(NullFormatter())

    yticks = [4.0, 16.0, 48.0, 128.0, 1024.0, 4096.0, 16384.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels([_kb_fmt(v) for v in yticks])
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel("Context length $L$ (tokens)")
    ax.set_ylabel("Memory (KB / MB)")
    ax.set_title("Split-SRAM State vs. Buffer Scaling", loc="left", fontsize=8.4, color=INK, pad=5.0)

    handles = [
        Line2D([0], [0], color=TERRACOTTA, lw=1.25, marker="o", ms=3.2, label="Naive attn. ($HL^2{\\times}4$ B)"),
        Line2D([0], [0], color=STEEL, lw=1.25, marker="s", ms=3.0, label="Unchunked C RAM ($44{+}1.375L$)"),
        Line2D([0], [0], color=TEAL, lw=1.20, ls="--", marker="^", ms=3.2, label="State fp32: 48 KB ($O(1)$)"),
        Line2D([0], [0], color=TEAL, lw=1.35, ls=":", marker="v", ms=3.2, label="State int16: 24 KB ($O(1)$)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.25),
              ncol=2, fontsize=5.6, columnspacing=0.9, handlelength=1.8)

    save_pub_figure(fig, "fig_dep_memctx")


if __name__ == "__main__":
    main()
