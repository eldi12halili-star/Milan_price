"""One visual style for every static chart (matplotlib, for the README/report) and every
interactive chart (Plotly, for notebooks and the dashboard).

Colors: a validated colorblind-safe categorical order (blue, orange, aqua) and a single-hue
blue ramp for magnitude. Text never takes a series color.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [BLUE, ORANGE, AQUA]
GRAY = "#9c9c9c"          # context / "other"
HIGHLIGHT_BG = "#fde3d3"  # Games-period shading (light orange)
TEXT, TEXT_2 = "#191919", "#666666"
GRID = "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CREDIT = "Source: Inside Airbnb (CC BY 4.0), Milan"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def credit(fig, extra: str = ""):
    """Data credit in the bottom-left corner of every saved figure."""
    h = fig.get_size_inches()[1]
    fig.text(0.01, -0.55 / h, CREDIT + (f" · {extra}" if extra else ""), fontsize=8, color=TEXT_2, ha="left")


def save(fig, name: str):
    from .config import FIGURES
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", facecolor="white")


# --- Plotly ---------------------------------------------------------------
PLOTLY_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=TEXT),
    colorway=SERIES,
    margin=dict(l=10, r=10, t=60, b=40),
    hoverlabel=dict(bgcolor="white", font_size=12),
)
PLOTLY_BLUE_SCALE = [[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)]
