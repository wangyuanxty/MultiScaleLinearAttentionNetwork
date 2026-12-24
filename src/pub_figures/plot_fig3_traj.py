"""Figure 3: Capacity prediction on one test cell per dataset (2x3 publication layout)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style import (
    CACHE_DIR, CRIMSON, DOUBLE_W, FOREST, INK, SLATE, TEAL,
    apply_pub_style, panel_tag, save_pub_figure,
)

PANELS = [
    ("calce",     "a", "CALCE (CS2_35 · LCO)"),
    ("nasa",      "b", "NASA (B0005 · LCO)"),
    ("panasonic", "c", "PANASONIC (NCA)"),
    ("tju",       "d", "TJU (CY25_1 · NCM+NCA)"),
    ("gotion",    "e", "GOTION (Cell01 · LFP)"),
    ("mit",       "f", "MIT/Stanford (LFP)"),
]


def main() -> None:
    apply_pub_style()
    d = np.load(CACHE_DIR / "fig3_traj.npz", allow_pickle=True)

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_W, 4.15))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.855, bottom=0.105, wspace=0.22, hspace=0.38)

    for idx, (ds, tag, title) in enumerate(PANELS):
        ax = axes[idx // 3, idx % 3]
        full = d[f"{ds}_full"]
        pred = d[f"{ds}_pred"]
        W = int(d[f"{ds}_W"])
        sps = [int(s) for s in d[f"{ds}_sps"]]
        eol = float(d[f"{ds}_eol"])

        x_full = np.arange(len(full))
        x_pred = np.arange(W, W + len(pred))

        ax.plot(x_full, full, color=INK, lw=1.15, zorder=3)
        ax.plot(x_pred, pred, color=TEAL, lw=0.95, alpha=0.92, zorder=4)
        ax.axhline(eol, color=CRIMSON, lw=0.85, ls=":", zorder=2)

        y_all = np.concatenate([full, pred, [eol]])
        ymin, ymax = float(y_all.min()), float(y_all.max())
        yr = max(ymax - ymin, 1e-3)
        ax.set_ylim(ymin - 0.08 * yr, ymax + 0.24 * yr)
        ax.set_xlim(-0.02 * len(full), 1.02 * len(full))

        tight_sp = (sps[1] - sps[0]) / max(len(full), 1) < 0.14 if len(sps) > 1 else False
        for i_sp, sp in enumerate(sps):
            ax.axvline(sp, color=FOREST, lw=0.72, ls="--", alpha=0.82, zorder=1)
            lbl = f"SP{sp}" if i_sp == 0 else f"{sp}"
            y_pos = ymax + (0.115 * yr if (tight_sp and i_sp % 2 == 1) else 0.215 * yr)
            ax.text(
                sp, y_pos, lbl,
                ha="center", va="top", fontsize=5.5, color=FOREST,
                bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.94),
                zorder=5,
            )

        # Place EOL label at left edge just above threshold (always empty early-life corner)
        ax.text(
            0.02 * len(full), eol + 0.025 * yr, f"EOL {eol:g} Ah",
            ha="left", va="bottom", fontsize=6.2, color=CRIMSON,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75),
        )

        panel_tag(ax, tag, title)
        if idx % 3 == 0:
            ax.set_ylabel("Capacity (Ah)")
        if idx // 3 == 1:
            ax.set_xlabel("Cycle")

    handles = [
        Line2D([0], [0], color=INK, lw=1.25, label="Measured"),
        Line2D([0], [0], color=TEAL, lw=1.10, label="Predicted (Ours)"),
        Line2D([0], [0], color=FOREST, lw=0.85, ls="--", label="Starting points (SP)"),
        Line2D([0], [0], color=CRIMSON, lw=0.95, ls=":", label="EOL threshold"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.975),
        ncol=4, handlelength=2.0, columnspacing=1.8, fontsize=7.5,
    )
    save_pub_figure(fig, "fig_traj")


if __name__ == "__main__":
    main()
