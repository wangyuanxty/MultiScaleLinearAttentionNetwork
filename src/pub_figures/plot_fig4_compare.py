"""Figure 4: Per-SP mean trajectory MAE comparison across all 6 datasets (2x3 sorted horizontal bars)."""
from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from style import (
    CACHE_DIR, DOUBLE_W, INK, SILVER, STEEL, TEAL,
    apply_pub_style, panel_tag, save_pub_figure,
)

PANELS = [
    ("NASA",      "a", "NASA (SP 50/70/90)"),
    ("TJU",       "b", "TJU (SP 200/300/400)"),
    ("CALCE",     "c", "CALCE (SP 300/400/500)"),
    ("PANASONIC", "d", "PANASONIC (SP 300/400/500)"),
    ("MIT",       "e", "MIT (SP 200/300/400)"),
    ("GOTION",    "f", "GOTION (SP 450/600/750)"),
]


def main() -> None:
    apply_pub_style()
    data = json.loads((CACHE_DIR / "fig4_compare.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_W, 4.45))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.865, bottom=0.095, wspace=0.40, hspace=0.35)

    for idx, (ds, tag, title) in enumerate(PANELS):
        ax = axes[idx // 3, idx % 3]
        md = data[ds]
        # Sort ascending MAE so best method is at the top of horizontal bar plot
        items = sorted(md.items(), key=lambda kv: kv[1])
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        y = np.arange(len(names))[::-1]

        colors = []
        for n in names:
            if n == "Ours":
                colors.append(TEAL)
            elif n in ("PatchFormer", "RUL-Mamba"):
                colors.append(STEEL)
            else:
                colors.append(SILVER)

        bar_h = 0.66 if len(names) >= 8 else 0.46
        ax.barh(y, vals, height=bar_h, color=colors, edgecolor="none", zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="x", which="major")
        ax.grid(axis="y", visible=False)

        vmin, vmax = min(vals), max(vals)
        x_lo = vmin * 0.62
        x_hi = vmax * 3.8
        ax.set_xlim(x_lo, x_hi)

        # Direct value labels cleanly to the right of each bar
        for yi, name, val in zip(y, names, vals):
            is_ours = (name == "Ours")
            ax.text(
                val * 1.12, yi, f"{val:.4f}",
                va="center", ha="left",
                fontsize=6.0 if len(names) >= 8 else 6.5,
                fontweight="bold" if is_ours else "normal",
                color=TEAL if is_ours else INK,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6.4 if len(names) >= 8 else 7.0)
        for tick_lbl, name in zip(ax.get_yticklabels(), names):
            if name == "Ours":
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color(TEAL)
            elif name in ("PatchFormer", "RUL-Mamba"):
                tick_lbl.set_color(STEEL)

        # Subtle top rank callout in top-right empty whitespace (above longest bottom bars)
        rank = names.index("Ours") + 1
        ax.text(
            0.97, 0.94, f"Ours: #{rank}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.3, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.2", fc="#E6F4F1", ec=TEAL, lw=0.45),
        )

        # Keep small panel (MIT has 3 bars) vertically balanced rather than stretched
        if len(names) <= 3:
            ax.set_ylim(-0.7, 2.7)
        else:
            ax.set_ylim(-0.6, len(names) - 0.4)

        panel_tag(ax, tag, title)
        if idx // 3 == 1:
            ax.set_xlabel("Mean per-SP MAE (Ah, log scale)")

    handles = [
        Patch(facecolor=TEAL, label="Ours (Multi-Scale GDN-2)"),
        Patch(facecolor=STEEL, label="Battery baselines (PatchFormer / RUL-Mamba)"),
        Patch(facecolor=SILVER, label="Generic time-series baselines"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.975),
        ncol=3, handlelength=1.4, columnspacing=1.5, fontsize=7.4,
    )
    save_pub_figure(fig, "fig_compare")


if __name__ == "__main__":
    main()
