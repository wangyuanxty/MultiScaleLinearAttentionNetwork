"""Figure 7: Long-horizon autoregressive rollouts at earliest SP (CALCE, TJU, GOTION)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style import (
    CACHE_DIR, CRIMSON, DOUBLE_W, INK, OCHRE, SLATE,
    apply_pub_style, panel_tag, save_pub_figure,
)

PANELS = [
    ("calce",  "a", "CALCE (SP300)"),
    ("tju",    "b", "TJU (SP200)"),
    ("gotion", "c", "GOTION (SP450)"),
]


def main() -> None:
    apply_pub_style()
    d = np.load(CACHE_DIR / "fig7_rollout.npz")

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.55))
    fig.subplots_adjust(left=0.078, right=0.985, top=0.785, bottom=0.175, wspace=0.23)

    for idx, (ds, tag, title) in enumerate(PANELS):
        ax = axes[idx]
        full = d[f"{ds}_full"]
        truth = d[f"{ds}_truth"]
        base_p = d[f"{ds}_base"]
        state_p = d[f"{ds}_state"]
        sp = int(d[f"{ds}_sp"])
        eol = float(d[f"{ds}_eol"])
        bmean = float(d[f"{ds}_bmean"])
        smean = float(d[f"{ds}_smean"])
        ratio = bmean / max(smean, 1e-8)

        pre_len = min(sp, max(95, int(0.24 * len(truth))))
        x_pre = np.arange(sp - pre_len, sp + 1)
        y_pre = full[sp - pre_len : sp + 1]
        x_roll = np.arange(sp + 1, sp + len(truth) + 1)

        ax.axvspan(x_pre[0], sp, color="#F1F5F9", alpha=0.85, lw=0, zorder=0)
        ax.plot(x_pre, y_pre, color=SLATE, lw=0.95, alpha=0.65, zorder=2)
        ax.plot(x_roll, truth, color=INK, lw=1.20, zorder=3)
        ax.plot(x_roll, base_p, color=SLATE, lw=1.05, ls=(0, (4, 1.8)), zorder=4)
        ax.plot(x_roll, state_p, color=OCHRE, lw=1.25, zorder=5)

        ax.axvline(sp, color=SLATE, lw=0.80, ls=":", zorder=2)
        ax.axhline(eol, color=CRIMSON, lw=0.80, ls="--", zorder=2)

        y_all = np.concatenate([y_pre, truth, base_p, state_p, [eol]])
        ymin, ymax = float(y_all.min()), float(y_all.max())
        yr = max(ymax - ymin, 1e-3)
        ax.set_ylim(ymin - 0.08 * yr, ymax + 0.16 * yr)
        total_x = len(x_pre) + len(x_roll)
        ax.set_xlim(x_pre[0] - 0.02 * total_x, x_roll[-1] + 0.03 * total_x)

        ax.text(sp - 0.015 * total_x, ymax + 0.125 * yr, "Observed",
                ha="right", va="top", fontsize=5.7, color=SLATE)
        ax.text(sp + 0.02 * total_x, ymax + 0.125 * yr, "Launch",
                ha="left", va="top", fontsize=5.7, color=INK, fontweight="bold")
        # Place EOL label inside left Observed whitespace above threshold
        ax.text(x_pre[0] + 0.015 * total_x, eol + 0.025 * yr, f"EOL {eol:g} Ah",
                ha="left", va="bottom", fontsize=5.8, color=CRIMSON,
                bbox=dict(boxstyle="square,pad=0.05", fc="#F1F5F9", ec="none", alpha=0.85))

        ax.text(
            0.97, 0.94, f"{ratio:.1f}× lower MAE",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.3, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF3C7", ec=OCHRE, lw=0.45),
        )

        panel_tag(ax, tag, title)
        ax.set_xlabel("Cycle")
        if idx == 0:
            ax.set_ylabel("Capacity (Ah)")

    handles = [
        Line2D([0], [0], color=INK, lw=1.25, label="Measured"),
        Line2D([0], [0], color=SLATE, lw=1.05, ls=(0, (4, 1.8)), label="Base model (no state)"),
        Line2D([0], [0], color=OCHRE, lw=1.25, label="Degradation state (Ours)"),
        Line2D([0], [0], color=CRIMSON, lw=0.85, ls="--", label="EOL threshold"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.97),
        ncol=4, handlelength=2.0, columnspacing=1.5, fontsize=7.3,
    )
    save_pub_figure(fig, "fig_rollout")


if __name__ == "__main__":
    main()
