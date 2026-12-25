"""Figure 5: Unified 2x2 PANASONIC regeneration tracking and coarse-branch stage separability."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

from style import (
    CACHE_DIR, CRIMSON, DOUBLE_W, INK, OCHRE, REGEN_FILL, SLATE, STEEL,
    TEAL, TERRACOTTA, apply_pub_style, panel_tag, save_pub_figure,
)

TEAL_CMAP = LinearSegmentedColormap.from_list("pub_teal", ["#F8FAFC", "#99F6E4", "#0F766E"])
STAGE_COLORS = [STEEL, OCHRE, TERRACOTTA]
STAGE_NAMES = ["Early", "Mid", "Late"]


def main() -> None:
    apply_pub_style()
    d = np.load(CACHE_DIR / "fig5_regen_stages.npz")
    seg_t = d["seg_t_ah"]
    seg_p = d["seg_p_ah"]
    W = int(d["W"])
    eol = float(d["eol"])
    segs = d["segs"]
    a, b = int(d["best"][0]), int(d["best"][1])
    rise_ah = float(d["rise_ah"])
    Xp = d["Xp"]
    terc = d["terc"]
    pca_var = d["pca_var"]
    gx, gy, gz = d["grid_x"], d["grid_y"], d["grid_z"]
    cm = d["cm"]
    acc = float(d["acc"])

    z0 = max(0, a - 25)
    z1 = min(len(seg_t), b + 25)
    x_full = np.arange(len(seg_t)) + W

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_W, 5.05))
    fig.subplots_adjust(left=0.088, right=0.955, top=0.935, bottom=0.088, wspace=0.28, hspace=0.35)

    # ----------------------------------------------------------
    # (a) Top-Left: Full PANASONIC test cell + regeneration bands
    # ----------------------------------------------------------
    ax0 = axes[0, 0]
    for s0, s1 in segs:
        ax0.axvspan(s0 + W, s1 + W, color=REGEN_FILL, alpha=0.16, lw=0, zorder=1)
    ax0.plot(x_full, seg_t, color=INK, lw=1.10, label="Measured", zorder=3)
    ax0.plot(x_full, seg_p, color=TEAL, lw=0.95, alpha=0.90, label="Predicted (Ours)", zorder=4)
    ax0.axhline(eol, color=CRIMSON, lw=0.80, ls=":", zorder=2)
    ax0.text(x_full[0] + 10, eol + 0.018, f"EOL {eol:.2f} Ah", fontsize=6.2, color=CRIMSON, va="bottom")

    # Zoom highlight box around strongest regeneration zone
    y_zmin = float(min(seg_t[z0:z1].min(), seg_p[z0:z1].min())) - 0.03
    y_zmax = float(max(seg_t[z0:z1].max(), seg_p[z0:z1].max())) + 0.03
    rect = Rectangle((z0 + W, y_zmin), z1 - z0, y_zmax - y_zmin,
                     fill=False, edgecolor=SLATE, lw=0.80, ls="--", zorder=5)
    ax0.add_patch(rect)
    ax0.annotate(
        "Zoom", xy=(z1 + W, (y_zmin + y_zmax) * 0.5),
        xytext=(z1 + W + 45, y_zmax + 0.05),
        fontsize=6.3, color=SLATE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.7, color=SLATE, shrinkA=1, shrinkB=2),
    )
    ax0.set_xlim(x_full[0] - 10, x_full[-1] + 10)
    ax0.set_xlabel("Cycle")
    ax0.set_ylabel("Capacity (Ah)")
    panel_tag(ax0, "a", "PANASONIC test cell (regeneration bands)")
    handles_a = [
        Line2D([0], [0], color=INK, lw=1.10, label="Measured"),
        Line2D([0], [0], color=TEAL, lw=0.95, label="Predicted"),
        Patch(facecolor=REGEN_FILL, alpha=0.22, label="Regeneration"),
    ]
    ax0.legend(handles=handles_a, loc="lower left", fontsize=6.4, handlelength=1.4, ncol=1)

    # ----------------------------------------------------------
    # (a, zoom) Top-Right: Strongest regeneration zone zoom
    # ----------------------------------------------------------
    ax1 = axes[0, 1]
    ax1.axvspan(a + W, b + W, color=REGEN_FILL, alpha=0.18, lw=0, zorder=1)
    ax1.plot(x_full[z0:z1], seg_t[z0:z1], color=INK, lw=1.25, marker="o", ms=2.6,
             markerfacecolor="white", markeredgewidth=0.8, label="Measured", zorder=3)
    ax1.plot(x_full[z0:z1], seg_p[z0:z1], color=TEAL, lw=1.05, marker="s", ms=2.2,
             label="Predicted (Ours)", zorder=4)
    ax1.text(
        0.97, 0.94, f"+{rise_ah:.3f} Ah recovery\n(minimal overshoot)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.5, color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#E6F4F1", ec=TEAL, lw=0.45),
    )
    ax1.set_xlabel("Cycle")
    ax1.set_ylabel("Capacity (Ah)")
    ax1.set_title(r"$\mathbf{(a,\;zoom)}$  Strongest regeneration zone", loc="left", fontsize=8.5, color=INK, pad=5.0)
    ax1.legend(loc="lower left", fontsize=6.4, handlelength=1.5)

    # ----------------------------------------------------------
    # (b) Bottom-Left: Coarse-branch PCA + decision regions
    # ----------------------------------------------------------
    ax2 = axes[1, 0]
    from matplotlib.colors import ListedColormap
    bg_cmap = ListedColormap(["#E8F0F8", "#FEF3C7", "#FDECE6"])
    ax2.contourf(gx, gy, gz, levels=[-0.5, 0.5, 1.5, 2.5], cmap=bg_cmap, alpha=0.55, zorder=0)
    ax2.contour(gx, gy, gz, levels=[0.5, 1.5], colors="#94A3B8", linewidths=0.55, linestyles="--", zorder=1)

    for st_idx, (col, nm) in enumerate(zip(STAGE_COLORS, STAGE_NAMES)):
        mask = terc == st_idx
        ax2.scatter(
            Xp[mask, 0], Xp[mask, 1], s=7.0, color=col, alpha=0.82,
            edgecolors="white", linewidths=0.25, label=nm, zorder=3,
        )
    ax2.set_xlim(gx[0], gx[-1])
    ax2.set_ylim(gy[0], gy[-1])
    ax2.set_xlabel(f"PC1 ({pca_var[0] * 100:.1f}% var.)")
    ax2.set_ylabel(f"PC2 ({pca_var[1] * 100:.1f}% var.)")
    panel_tag(ax2, "b", "Coarse-branch PCA by life tercile")
    ax2.legend(loc="upper right", fontsize=6.5, markerscale=1.4, handletextpad=0.3, borderpad=0.2)

    # ----------------------------------------------------------
    # (c) Bottom-Right: Confusion matrix (93.2% linear separability)
    # ----------------------------------------------------------
    ax3 = axes[1, 1]
    ax3.grid(False)
    ax3.spines["top"].set_visible(True)
    ax3.spines["right"].set_visible(True)
    for sp_name in ("top", "right", "left", "bottom"):
        ax3.spines[sp_name].set_color("#CBD5E1")
        ax3.spines[sp_name].set_linewidth(0.7)

    im = ax3.imshow(cm, cmap=TEAL_CMAP, vmin=0.0, vmax=1.0, aspect="equal")
    ax3.set_xticks([0, 1, 2])
    ax3.set_yticks([0, 1, 2])
    ax3.set_xticklabels(STAGE_NAMES, fontsize=7.5)
    ax3.set_yticklabels(STAGE_NAMES, fontsize=7.5)
    ax3.set_xlabel("Predicted stage")
    ax3.set_ylabel("True stage")

    # White gridlines separating cells cleanly
    ax3.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax3.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax3.tick_params(which="minor", bottom=False, left=False)

    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            ax3.text(
                j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=8.2, fontweight="bold" if i == j else "normal",
                color="white" if val >= 0.55 else INK,
            )

    divider = make_axes_locatable(ax3)
    cax = divider.append_axes("right", size="5.5%", pad=0.08)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_edgecolor("#CBD5E1")
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=6.6, length=2.2)
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    panel_tag(ax3, "c", f"Linear classifier (acc = {acc * 100:.1f}%)")

    save_pub_figure(fig, "fig_regen_stages")


if __name__ == "__main__":
    main()
