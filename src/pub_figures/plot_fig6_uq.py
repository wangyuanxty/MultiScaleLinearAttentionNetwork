"""Figure 6: CQR-calibrated P2.5-P97.5 interval on CALCE CS2_35 (single-column width)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from style import (
    CACHE_DIR, CRIMSON, INK, SINGLE_W, SLATE, TEAL, TEAL_MID,
    apply_pub_style, save_pub_figure,
)


def _first_cross(x: np.ndarray, y: np.ndarray, thr: float, min_cycle: int = 400) -> float:
    mask = x >= min_cycle
    xm, ym = x[mask], y[mask]
    idx = int(np.argmax(ym < thr))
    if idx == 0:
        return float(xm[0])
    y0, y1 = float(ym[idx - 1]), float(ym[idx])
    frac = (y0 - thr) / max(y0 - y1, 1e-9)
    return float(xm[idx - 1]) + frac * float(xm[idx] - xm[idx - 1])


def main() -> None:
    apply_pub_style()
    d = np.load(CACHE_DIR / "fig6_uq.npz")
    x = d["x"]
    lo = d["lo"]
    mid = d["mid"]
    hi = d["hi"]
    true = d["true"]
    eol = float(d["eol"])

    t_p25 = _first_cross(x, lo, eol)
    t_true = _first_cross(x, true, eol)
    t_p975 = _first_cross(x, hi, eol)

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_W, 2.65))
    fig.subplots_adjust(left=0.155, right=0.965, top=0.895, bottom=0.16)

    ax.fill_between(x, lo, hi, color=TEAL_MID, alpha=0.40, lw=0, zorder=2)
    ax.plot(x, lo, color=TEAL, lw=0.45, alpha=0.55, zorder=3)
    ax.plot(x, hi, color=TEAL, lw=0.45, alpha=0.55, zorder=3)
    ax.plot(x, mid, color=TEAL, lw=1.05, zorder=4)
    ax.plot(x, true, color=INK, lw=1.05, zorder=5)
    ax.axhline(eol, color=CRIMSON, lw=0.85, ls=":", zorder=2)
    ax.text(x[0] + 15, eol + 0.015, f"EOL {eol:.2f} Ah", fontsize=6.4, color=CRIMSON, va="bottom")

    ax.set_xlim(x[0] - 12, x[-1] + 15)
    ax.set_ylim(0.28, 1.18)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Capacity (Ah)")
    ax.set_title("CALCE CS2_35: Single-Pass CQR Interval", loc="left", fontsize=8.4, color=INK, pad=5.0)

    # Dashed zoom region rectangle around EOL crossing
    zx0, zx1 = int(t_p25) - 24, int(t_p975) + 26
    zy0, zy1 = eol - 0.11, eol + 0.11
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                           fill=False, edgecolor=SLATE, lw=0.70, ls="--", zorder=6))

    # Zoom inset placed in clean lower-left whitespace well below EOL 0.77 Ah line
    axins = inset_axes(ax, width="40%", height="34%", loc="lower left",
                       bbox_to_anchor=(0.095, 0.095, 1.0, 1.0), bbox_transform=ax.transAxes, borderpad=0)
    mask = (x >= zx0) & (x <= zx1)
    axins.fill_between(x[mask], lo[mask], hi[mask], color=TEAL_MID, alpha=0.45, lw=0)
    axins.plot(x[mask], mid[mask], color=TEAL, lw=0.95)
    axins.plot(x[mask], true[mask], color=INK, lw=1.00)
    axins.axhline(eol, color=CRIMSON, lw=0.75, ls=":")
    axins.axvline(t_p25, color=TEAL, lw=0.65, ls="--")
    axins.axvline(t_p975, color=TEAL, lw=0.65, ls="--")
    axins.plot([t_p25, t_p975], [eol, eol], "o", ms=2.8, color=TEAL, zorder=7)
    axins.set_xlim(zx0, zx1)
    axins.set_ylim(zy0, zy1)
    axins.set_xticks([620, 640, 660])
    axins.set_yticks([0.70, 0.77, 0.84])
    axins.tick_params(labelsize=5.4, length=1.8, pad=1.2)
    axins.set_title(f"EOL window: {t_p25:.0f}–{t_p975:.0f}", fontsize=6.0, pad=2.0, color=INK)
    for sp_name in ("top", "right", "left", "bottom"):
        axins.spines[sp_name].set_visible(True)
        axins.spines[sp_name].set_color("#94A3B8")
        axins.spines[sp_name].set_linewidth(0.55)
    axins.grid(True, linewidth=0.3)

    handles = [
        Line2D([0], [0], color=INK, lw=1.05, label="Measured"),
        Line2D([0], [0], color=TEAL, lw=1.05, label="P50 median"),
        Patch(facecolor=TEAL_MID, alpha=0.55, edgecolor=TEAL, lw=0.4, label="95% CQR band (seed 42)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.2, handlelength=1.4, labelspacing=0.25)

    save_pub_figure(fig, "fig_uq_band")


if __name__ == "__main__":
    main()
