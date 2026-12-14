"""Figure 1: state that does not grow, and the pipeline built on it.

Composition follows temp/ai/ai_fig1_v3.png: two bordered panels with grey
sidebar labels, bold headers, grids standing on a baseline, oversized stage
glyphs, and a footer strip.  The AI draft settled what it should look like;
this file makes it reproducible.

Hero (top): the attention score matrix is drawn with a FIXED cell size and four
times as many cells per side at W = 256, so its area is visibly 16x and the
ratio lives in the drawing.  The GDN-2 state is the same block at both lengths.
Both grids are bottom-aligned, so growth reads as growth.

Numbers are exact: attention H*L^2*4 bytes per layer (64 KB at L=64, 1 MB at
L=256, H=4); the state H*Dk*Dv*4 = 4*16*32*4 = 8 KB per layer at any length.

No alpha anywhere: alpha forces matplotlib's PDF backend to emit an /ExtGState,
and viewers that mishandle transparency drop filled artists wholesale (see
make_figures_deploy.py).  Every fill here is an opaque hex.

Writes temp/matplotlib/mpl_fig1_v1.{pdf,png}.  Nothing in paper/ is touched.

Usage: python src/make_fig_overview.py
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PDF = os.path.join(ROOT, "temp", "matplotlib", "mpl_fig1_v1.pdf")
OUT_PNG = os.path.join(ROOT, "temp", "matplotlib", "mpl_fig1_v1.png")

FIG_W, FIG_H = 7.2, 4.7

NAVY = "#14263B"
AMBER = "#B8722E"
GREY = "#767676"
LGREY = "#DEDCD6"
INK = "#1A1A1A"
CARD = "#FCFBF8"
SIDEBAR = "#EFEDE7"
BORDER = "#D5D2CA"

plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": None,
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
})

# ---- layout -------------------------------------------------------------
CELL = 0.0085                  # one grid cell, identical for both windows
N_SMALL, N_LARGE = 8, 32       # W=64 -> 8/side, W=256 -> 32/side (area 16x)
GRID_BASE = 0.672              # both grids stand on this baseline
COL_L, COL_R = 0.215, 0.600    # left edge of each window column
BAND_Y = 0.158
GLYPH_Y, GLYPH_H = 0.196, 0.055
LABEL_Y = 0.262

H_DIM, DK, DV = 4, 16, 32      # 4*16*32*4 bytes = 8 KB per layer


def card(ax, x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.006",
                                facecolor=CARD, edgecolor=BORDER, linewidth=0.8))


def spaced(text):
    """Approximate letterspacing: thin spaces between letters."""
    return " ".join(text)


def sidebar(ax, x, y, w, h, lines):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=SIDEBAR, edgecolor="none"))
    ax.plot([x, x], [y, y + h], color=NAVY, linewidth=1.2)
    ax.text(x + w / 2, y + h / 2,
            chr(10).join(spaced(l) for l in lines.split(chr(10))),
            ha="center", va="center", fontsize=6.3, fontweight="bold",
            color=NAVY, linespacing=1.7)


def tri_grid(ax, x, y_base, n, color):
    for row in range(n):
        for col in range(row + 1):
            ax.add_patch(Rectangle(
                (x + col * CELL, y_base + (n - 1 - row) * CELL),
                CELL, CELL, facecolor=color, edgecolor=GREY, linewidth=0.35))


def state_block(ax, x, y_base, side, color):
    cw, ch = side / 4, side / H_DIM
    for r in range(H_DIM):
        for c in range(4):
            ax.add_patch(Rectangle((x + c * cw, y_base + r * ch), cw, ch,
                                   facecolor=color, edgecolor="white",
                                   linewidth=0.8))


# --------------------------------------------------------------- stage glyphs
def glyph_datasets(ax, cx):
    for i, w in enumerate((0.052, 0.042, 0.032)):
        ax.add_patch(Rectangle((cx - w / 2, GLYPH_Y + (2 - i) * 0.017),
                               w, 0.012, facecolor=NAVY, edgecolor="none"))


def glyph_window(ax, cx):
    w, h = 0.062, 0.038
    for sx in (-w / 2, w / 2):
        ax.plot([cx + sx, cx + sx], [GLYPH_Y, GLYPH_Y + h], color=NAVY,
                linewidth=1.4, solid_capstyle="butt")
    ax.plot([cx - w / 2, cx + w / 2], [GLYPH_Y + h / 2, GLYPH_Y + h / 2],
            color=GREY, linewidth=1.0)


def glyph_scales(ax, cx):
    for i, (w, h) in enumerate(((0.017, 0.014), (0.022, 0.020), (0.028, 0.028))):
        ax.add_patch(Rectangle((cx - 0.034 + i * 0.030, GLYPH_Y), w, h,
                               facecolor="white", edgecolor=NAVY, linewidth=1.1))


def glyph_quantiles(ax, cx):
    for dy in (0.006, 0.022, 0.038):
        ax.plot([cx + 0.006, cx + 0.046], [GLYPH_Y + dy, GLYPH_Y + dy],
                color=NAVY, linewidth=1.2)
    ax.plot([cx - 0.008], [GLYPH_Y + 0.022], marker="o", markersize=4.5,
            color=AMBER, zorder=4)


def glyph_chip(ax, cx):
    ax.add_patch(Rectangle((cx - 0.021, GLYPH_Y + 0.008), 0.042, 0.034,
                           facecolor="white", edgecolor=NAVY, linewidth=1.2))
    for i in range(3):
        x = cx - 0.014 + i * 0.014
        ax.plot([x, x], [GLYPH_Y + 0.042, GLYPH_Y + 0.052], color=NAVY, linewidth=1.0)
        ax.plot([x, x], [GLYPH_Y, GLYPH_Y + 0.008], color=NAVY, linewidth=1.0)


def main() -> int:
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ============================================================ panel: hero
    card(ax, 0.025, 0.372, 0.950, 0.606)
    sidebar(ax, 0.030, 0.664, 0.115, 0.309, "QUADRATIC\nATTENTION")
    sidebar(ax, 0.030, 0.378, 0.115, 0.278, "FIXED\nRECURRENT\nSTATE\n(this work)")

    # window labels
    ax.text(COL_L, 0.970, "W = 64", fontsize=7.4, fontweight="bold",
            color=INK, ha="left", va="top")
    ax.text(COL_R, 0.970, "W = 256", fontsize=7.4, fontweight="bold",
            color=INK, ha="left", va="top")

    # row A: quadratic attention
    tri_grid(ax, COL_L, GRID_BASE, N_SMALL, LGREY)
    tri_grid(ax, COL_R, GRID_BASE, N_LARGE, LGREY)
    ax.plot([0.205, 0.945], [GRID_BASE - 0.004, GRID_BASE - 0.004],
            color=GREY, linewidth=0.6)
    ax.text(COL_L, GRID_BASE - 0.020, "$4HL^{2} = 64$ KB", fontsize=7.0,
            color=INK, ha="left", va="top")
    ax.text(COL_R, GRID_BASE - 0.020, "1 MB", fontsize=7.0, color=INK,
            ha="left", va="top")

    ax.add_patch(FancyArrowPatch((COL_L + 0.090, GRID_BASE + 0.062),
                                 (COL_R - 0.014, GRID_BASE + 0.190),
                                 arrowstyle="-|>", mutation_scale=11,
                                 color=AMBER, linewidth=1.4,
                                 connectionstyle="arc3,rad=0.24",
                                 shrinkA=0, shrinkB=0))
    ax.text(COL_L + 0.250, GRID_BASE + 0.215,
            "$16\\times$ the area at the\nsame cell size", fontsize=7.0,
            fontweight="bold", color=AMBER, ha="center", va="bottom",
            linespacing=1.3)

    # divider between the two rows
    ax.plot([0.155, 0.945], [0.653, 0.653], color=BORDER, linewidth=0.6)

    # row B: fixed recurrent state
    state_block(ax, COL_L, 0.470, 0.062, NAVY)
    state_block(ax, COL_R, 0.470, 0.062, NAVY)
    ax.text((COL_L + 0.062 + COL_R) / 2, 0.500,
            "same size at every\nwindow length", fontsize=7.0,
            fontweight="bold", color=NAVY, ha="center", va="center",
            linespacing=1.35)
    for x in (COL_L, COL_R):
        ax.text(x, 0.448, "$HD_kD_v = 8$ KB", fontsize=7.0, color=INK,
                ha="left", va="top")

    # ======================================================== panel: pipeline
    card(ax, 0.025, 0.098, 0.950, 0.258)
    sidebar(ax, 0.030, 0.103, 0.115, 0.248, "PIPELINE\n(system\noverview)")

    stages = [
        (0.235, glyph_datasets, "6 public\ndatasets"),
        (0.410, glyph_window, "window $W{=}$64\nper (SP, seed)"),
        (0.585, glyph_scales, "patch 2/4/8\n+ exchange\n+ rate head"),
        (0.760, glyph_quantiles, "P2.5/P50/P97.5\nconformal, 1 pass"),
        (0.925, glyph_chip, "INT8 504 KB\nC on Cortex-M3"),
    ]
    ax.add_patch(FancyArrowPatch((stages[0][0] - 0.020, BAND_Y),
                                 (stages[-1][0] + 0.018, BAND_Y),
                                 arrowstyle="-|>", mutation_scale=11,
                                 color=NAVY, linewidth=1.3,
                                 shrinkA=0, shrinkB=0))
    for x, draw_glyph, label in stages:
        ax.plot([x], [BAND_Y], marker="o", markersize=5.0, color=NAVY, zorder=3)
        draw_glyph(ax, x)
        ax.text(x, LABEL_Y, label, ha="center", va="bottom", fontsize=6.9,
                fontweight="bold", color=INK, linespacing=1.35)

    # ==========================================================% footer strip
    ax.plot([0.025, 0.975], [0.070, 0.070], color=BORDER, linewidth=0.9)
    ax.text(0.500, 0.042,
            "6 datasets   ·   3 starting points per dataset   ·   "
            "10 seeds per cell   ·   per-SP retraining   ·   MAE / RMSE / R$^2$ / AE",
            fontsize=6.6, fontweight="bold", color=GREY, ha="center", va="center")

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print("wrote", OUT_PDF)
    print("wrote", OUT_PNG)
    return 0


if __name__ == "__main__":
    sys.exit(main())