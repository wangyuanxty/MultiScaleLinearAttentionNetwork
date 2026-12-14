"""Shared publication visual system for Measurement / IEEE / Nature-grade figures."""
from __future__ import annotations

import pathlib
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
PREVIEW_DIR = pathlib.Path(
    r"C:\Users\evari\.gemini\antigravity\brain\da22a052-ffd8-4bea-aa13-e5886191fd5e\scratch\fig_previews"
)
CACHE_DIR = pathlib.Path(__file__).resolve().parent / "cache"

# Double-column and single-column print widths for elsarticle 5p,twocolumn
DOUBLE_W = 7.20  # 183 mm
SINGLE_W = 3.46  # 88 mm

# Editorial colorblind-safe palette (synced identically with TikZ \definecolor)
TEAL = "#0F766E"         # Ours / Fixed-state / CQR band
TEAL_LIGHT = "#E6F4F1"
TEAL_MID = "#5EEAD4"

TERRACOTTA = "#C85A32"   # O(L^2) attention / Late stage / Challenge accent
TERRACOTTA_LIGHT = "#FDECE6"

STEEL = "#2B5C8F"        # PatchFormer & RUL-Mamba / KV cache / Mid branch / Early stage
STEEL_LIGHT = "#E8F0F8"

OCHRE = "#C4831D"        # Degradation-state rollout / Coarse branch / Stage query / Mid stage
OCHRE_LIGHT = "#FEF3C7"

CRIMSON = "#B91C1C"      # EOL threshold / SRAM ceiling
CRIMSON_LIGHT = "#FEE2E2"

FOREST = "#15803D"       # Starting point (SP) dashed markers
REGEN_FILL = "#10B981"   # Regeneration segment band

INK = "#1E293B"          # Measured curves, primary text
SLATE = "#64748B"        # Base-model dashed rollout, secondary labels
SILVER = "#B8C2CC"       # Generic baselines
SPINE = "#334155"
GRID = "#E2E8F0"


def apply_pub_style() -> None:
    """Apply clean sans-serif top-journal matplotlib typography and axes styling."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.0,
        "axes.labelsize": 8.0,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.70,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.9,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": None,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def panel_tag(ax: plt.Axes, tag: str, title: str, *, fontsize: float = 8.5) -> None:
    """Place left-aligned bold panel tag (a) + title in Nature/Measurement style."""
    ax.set_title(
        f"$\\mathbf{{({tag})}}$  {title}",
        loc="left",
        fontsize=fontsize,
        color=INK,
        pad=5.0,
    )


def save_pub_figure(fig: plt.Figure, stem: str) -> pathlib.Path:
    """Save crisp vector PDF into paper/ and 300 DPI preview PNG into scratch/fig_previews/."""
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PAPER_DIR / f"{stem}.pdf"
    png_path = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"[saved] {pdf_path.name} ({pdf_path.stat().st_size} B) & preview PNG")
    return pdf_path
