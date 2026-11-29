"""
Module: utils.ieee_plot_style
Centralized Matplotlib styling helper matching IEEE Internet of Things Journal aesthetics.
"""
from pathlib import Path
from cycler import cycler
import matplotlib as mpl
import matplotlib.pyplot as plt

SINGLE_COL_W: float = 3.5   # IEEE single-column width (inches)
DOUBLE_COL_W: float = 7.16  # IEEE double-column width (inches)

IEEE_COLORS: list[str] = [
    "#1f77b4",  # Academic Blue
    "#2ca02c",  # Emerald Green
    "#d95f02",  # Rust Orange
    "#7570b3",  # Muted Purple
    "#e7298a",  # Magenta
    "#666666",  # Slate Gray
]


def apply_ieee_style() -> None:
    """Applies IEEE publication typography, palette, gridlines, and PDF/PNG settings."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.prop_cycle": cycler(color=IEEE_COLORS),
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.5,
            "grid.color": "#888888",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cccccc",
            "legend.fancybox": False,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_ieee_fig(fig: mpl.figure.Figure, path_stem: str | Path) -> tuple[Path, Path]:
    """
    Saves a Matplotlib figure as both vector .pdf (for IEEEtran LaTeX) and
    300 DPI .png (for previews/presentations).
    """
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    return pdf_path, png_path
