"""Figure for the long-horizon rollout: measured, base, degradation state.

Every seed is drawn for both models: ten thin base curves and ten thin
state curves per panel, against the measured series.  The spread is the
point of the figure, so no seed is singled out.

The base rollouts are recomputed here (self-fed, one window per step);
the state rollouts are read from the per-seed JSON files.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from make_figures import FIG, CKPT, load_series          # noqa: E402
from eval_base_spmin_5seed import rollout as base_rollout  # noqa: E402

plt.rcParams.update({
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
})

STATE = "#954B13"
BASE = "#8A94A6"
INK = "#202C3C"
DATASETS = (("calce", "CALCE"), ("tju", "TJU"), ("gotion", "GOTION"))
SEEDS = tuple(range(1, 11))


def load_state(ds: str, sp: int, steps: int):
    """Per-seed state rollouts from the saved JSONs."""
    preds = {}
    for seed in SEEDS:
        path = os.path.join(HERE, "results",
                            f"{ds}_floor_sp{sp}_seed{seed}_ep100_v7c_t4_e2.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        r = d["models"]["floor"]
        preds[seed] = np.asarray(r["pred_ah"], dtype=float)[:steps]
    return preds


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, (ds, label) in zip(axes, DATASETS):
        caps, cells, test, width, sps, thr = load_series(ds)
        sp = min(sps)
        steps = len(caps[test]) - sp
        truth = np.asarray(caps[test][sp:sp + steps], dtype=float)
        cyc = np.arange(sp + 1, sp + steps + 1)

        # base: self-fed rollout per seed
        base = {}
        for seed in SEEDS:
            ck = torch.load(os.path.join(CKPT, "per_sp", ds,
                                         f"SP{sp}_seed{seed}.pt"),
                            map_location="cpu", weights_only=False)
            base[seed] = base_rollout(ck, caps, test, sp, steps)
        state = load_state(ds, sp, steps)

        for seed, p in base.items():
            ax.plot(cyc, p, color=BASE, lw=0.6, ls=(0, (4, 1.6)), alpha=0.5)
        for seed, p in state.items():
            ax.plot(cyc, p[:len(cyc)], color=STATE, lw=0.6, alpha=0.5)
        ax.plot(cyc, truth, color=INK, lw=1.15)
        ax.axvline(sp, color="#9AA4B2", lw=0.7, ls=":")
        ax.axhline(thr, color="#9AA4B2", lw=0.7, ls="--")
        lo = min(truth.min(),
                 min(p.min() for p in base.values()),
                 min(p[:len(cyc)].min() for p in state.values()))
        span = truth.max() - truth.min()
        ax.set_ylim(lo - 0.05 * span, truth.max() + 0.08 * span)
        ax.set_title(label + f" (SP{sp})")
        ax.set_xlabel("Cycle")
    axes[0].set_ylabel("Capacity (Ah)")
    handles = [plt.Line2D([], [], color=INK, lw=1.2),
               plt.Line2D([], [], color=BASE, lw=0.9, ls=(0, (4, 1.6))),
               plt.Line2D([], [], color=STATE, lw=0.9)]
    fig.legend(handles, ["measured", "base (10 seeds)", "degradation state (10 seeds)"],
               loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=6.8)
    fig.tight_layout(w_pad=1.0, rect=[0, 0, 1, 0.92])
    out = os.path.join(FIG, "fig_rollout.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()