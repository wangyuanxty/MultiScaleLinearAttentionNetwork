"""Run all publication Matplotlib figure scripts (Figures 3-8)."""
from __future__ import annotations

import plot_fig3_traj
import plot_fig4_compare
import plot_fig5_regen_stages
import plot_fig6_uq
import plot_fig7_rollout
import plot_fig8_deploy


def main() -> None:
    for mod in (
        plot_fig3_traj,
        plot_fig4_compare,
        plot_fig5_regen_stages,
        plot_fig6_uq,
        plot_fig7_rollout,
        plot_fig8_deploy,
    ):
        print(f"Running {mod.__name__}...")
        mod.main()
    print("All Matplotlib publication figures generated successfully.")


if __name__ == "__main__":
    main()
