"""Figure for the long-horizon rollout: measured, base, degradation state."""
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


def load_dsm(ds: str, sp: int, steps: int):
    rows = []
    for seed in range(1, 11):
        path = os.path.join(HERE, "results",
                            f"{ds}_floor_sp{sp}_seed{seed}_ep100_v7c_t4_e2.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        r = d["models"]["floor"]
        mae = r["horizons"][str(steps)]["mae_ah"]
        rows.append((seed, mae, np.asarray(r["pred_ah"], dtype=float)))
    mean = float(np.mean([r[1] for r in rows]))
    seed, mae, pred = min(rows, key=lambda r: abs(r[1] - mean))
    return seed, mae, pred, mean


def main() -> None:
    base_meta = json.load(open(os.path.join(HERE, "results",
                                            "base_spmin_5seed.json"),
                               encoding="utf-8"))
    base_extra = json.load(open(os.path.join(HERE, "results",
                                             "base_spmin_6_10.json"),
                                encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), sharex=False)
    for ax, (ds, label) in zip(axes, DATASETS):
        caps, cells, test, width, sps, thr = load_series(ds)
        sp = min(sps)
        steps = len(caps[test]) - sp
        truth = np.asarray(caps[test][sp:sp + steps], dtype=float)
        cyc = np.arange(sp + 1, sp + steps + 1)

        b = base_meta[ds]
        rows_b = b["rows"] + base_extra[ds]["rows"]
        bmean = sum(r["mae"] for r in rows_b) / len(rows_b)
        brow = min(rows_b, key=lambda r: abs(r["mae"] - bmean))
        ck = torch.load(os.path.join(CKPT, "per_sp", ds,
                                     f"SP{sp}_seed{brow['seed']}.pt"),
                        map_location="cpu", weights_only=False)
        base_pred = base_rollout(ck, caps, test, sp, steps)

        sseed, smae, state_pred, smean = load_dsm(ds, sp, steps)

        ax.plot(cyc, truth, color=INK, lw=1.15, label="measured")
        ax.plot(cyc, base_pred, color=BASE, lw=1.0, ls=(0, (4, 1.6)),
                label="base")
        ax.plot(cyc, state_pred, color=STATE, lw=1.15,
                label="degradation state")
        ax.axvline(sp, color="#9AA4B2", lw=0.7, ls=":")
        ax.axhline(thr, color="#9AA4B2", lw=0.7, ls="--")
        ax.set_title(label + f" (SP{sp})")
        ax.set_xlabel("Cycle")
        ax.set_ylim(min(truth.min(), base_pred.min(), state_pred.min()) - 0.03
                    * (truth.max() - truth.min()),
                    truth.max() + 0.06 * (truth.max() - truth.min()))
    axes[0].set_ylabel("Capacity (Ah)")
    handles = [plt.Line2D([], [], color=INK, lw=1.15),
               plt.Line2D([], [], color=BASE, lw=1.0, ls=(0, (4, 1.6))),
               plt.Line2D([], [], color=STATE, lw=1.15)]
    fig.legend(handles, ["measured", "base", "degradation state"],
               loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.015))
    fig.tight_layout(w_pad=1.0, rect=[0, 0, 1, 0.92])
    out = os.path.join(FIG, "fig_rollout.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()