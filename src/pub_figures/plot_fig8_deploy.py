"""Figure 8(b): Working memory vs. context length (single-column 4:3 matching board photo)."""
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
MODEL_D = 64
STATE_MULTI_KB = 48.0
ATTN_LAYERS = 6  # 48 KB / 8 KB per layer
SRAM_KB = 192.0  # STM32F407ZGT6 total SRAM

TOKENS = np.array([32, 64, 128, 256, 512, 1024], dtype=float)
ATTN_KB = ATTN_H * TOKENS ** 2 * 4.0 / 1024.0
KV_KB = ATTN_LAYERS * 2.0 * TOKENS * MODEL_D * 4.0 / 1024.0


def _kb_fmt(v: float) -> str:
    return f"{v / 1024.0:g} MB" if v >= 1024.0 else f"{v:g} KB"


def main() -> None:
    apply_pub_style()
    # Exact 4:3 ratio matching cortexm4_front.jpg (1800 x 1350)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.595))
    fig.subplots_adjust(left=0.175, right=0.965, top=0.905, bottom=0.315)

    L_tail = np.geomspace(12.5, 32.0, 48)
    ax.plot(L_tail, ATTN_H * L_tail ** 2 * 4.0 / 1024.0, color=TERRACOTTA, lw=1.25, zorder=2)
    ax.plot(L_tail, ATTN_LAYERS * 2.0 * L_tail * MODEL_D * 4.0 / 1024.0, color=STEEL, lw=1.25, zorder=2)
    ax.plot(L_tail, np.full_like(L_tail, STATE_MULTI_KB), "--", color=TEAL, lw=1.35, zorder=2)

    ax.plot(TOKENS, ATTN_KB, "o-", color=TERRACOTTA, lw=1.25, ms=3.4, zorder=4)
    ax.plot(TOKENS, KV_KB, "s-", color=STEEL, lw=1.25, ms=3.2, zorder=4)
    ax.plot(TOKENS, np.full_like(TOKENS, STATE_MULTI_KB), "^--", color=TEAL, lw=1.35, ms=3.8, zorder=5)

    # Shaded SRAM violation zone (> 192 KB)
    ax.axhspan(SRAM_KB, 32768.0, color=CRIMSON_LIGHT, alpha=0.40, lw=0, zorder=0)
    ax.axhline(SRAM_KB, color=CRIMSON, lw=0.75, ls=":", zorder=2)
    ax.text(1220.0, SRAM_KB * 1.14, "STM32F407 SRAM (192 KB)",
            fontsize=5.9, color=CRIMSON, fontweight="bold", ha="right", va="bottom")

    # Hollow highlight markers at deployed 32-token point
    for yv, col, mk in ((ATTN_KB[0], TERRACOTTA, "o"), (KV_KB[0], STEEL, "s")):
        ax.plot([32.0], [yv], mk, ms=5.0, mfc="white", mec=col, mew=1.25, zorder=6)

    ax.annotate(
        f"L=32: KV = {KV_KB[0]:.0f} KB (2× state)",
        xy=(32.0, KV_KB[0]), xytext=(18.0, 1450.0),
        fontsize=6.1, color=INK, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.5),
        arrowprops=dict(arrowstyle="->", lw=0.7, color=SLATE, shrinkA=1, shrinkB=2.5),
    )

    ax.text(1220.0, STATE_MULTI_KB * 0.62, "48 KB, flat in $L$ (O(1))",
            fontsize=6.4, color=TEAL, fontweight="bold", ha="right", va="top")
    ax.text(580.0, 14500.0, "16 MB at L=1024\n(341× state)",
            fontsize=5.9, color=TERRACOTTA, fontweight="bold", ha="right", va="top")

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
    ax.set_ylabel("Working memory (fp32)")
    ax.set_title("Working Memory vs. Context Length", loc="left", fontsize=8.4, color=INK, pad=5.0)

    handles = [
        Line2D([0], [0], color=TERRACOTTA, lw=1.25, marker="o", ms=3.3, label="Attn. scores ($HL^2{\\times}4$ B)"),
        Line2D([0], [0], color=STEEL, lw=1.25, marker="s", ms=3.1, label="KV cache ($12Ld_{\\mathrm{model}}{\\times}4$ B)"),
        Line2D([0], [0], color=TEAL, lw=1.35, ls="--", marker="^", ms=3.6, label="Ours (6-layer fixed state)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.26),
              ncol=2, fontsize=6.2, columnspacing=1.0, handlelength=1.8)

    save_pub_figure(fig, "fig_dep_memctx")


if __name__ == "__main__":
    main()
