"""fig_dep_flash, multi-scale only: fp32 against INT8.

The paper reports the multi-scale model as the deployment target, so the
single-branch rows are gone, and INT4 is gone with them: it halves the
weights again at an 8% MAE cost, which buys nothing once the INT8 build
already fits a 1 MB part.

Writes paper/fig_dep_flash_v2.pdf/.png, leaving the old figure untouched.

Usage: python src/make_fig_dep_flash_v2.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

from make_figures_deploy_1col import (  # noqa: E402
    COL_WIDTH, COLORS, EDGE, W_MULTI, _kb_fmt,
)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper")


def main() -> None:
    rows = [("multi-scale fp32", W_MULTI["fp32"]),
            ("multi-scale INT8", W_MULTI["int8"])]
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.0))

    y = [0, 1]
    vals = [r[1] for r in rows]
    x_min = 52.0
    ax.set_xscale("log", base=2)
    ax.barh(y, [v - x_min for v in vals], left=x_min, color=COLORS[0],
            height=0.55, edgecolor=EDGE, linewidth=0.5)
    for yy, v in zip(y, vals):
        ax.text(v * 1.08, yy, _kb_fmt(v), va="center", ha="left", fontsize=6.5)

    for tier in (128.0, 256.0, 512.0, 1024.0, 2048.0):
        ax.axvline(tier, color="0.35", ls="--", lw=0.8, zorder=0)

    ax.set_xlim(x_min, 4200.0)
    ticks = [128, 256, 512, 1024, 2048]
    ax.set_xticks(ticks)
    ax.set_xticklabels([_kb_fmt(v) for v in ticks], fontsize=6.0)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    ax.set_ylim(-0.7, 1.3)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("weight footprint (KB)")

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_dep_flash_v2.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote paper/fig_dep_flash_v2.pdf/.png")


if __name__ == "__main__":
    main()
