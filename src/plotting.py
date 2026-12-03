"""Shared chart style and figure saving."""

from pathlib import Path

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#8a8f98"
INK = "#1f2a37"

FIGURE_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


def set_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (9, 4.5),
        "figure.dpi": 100,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })


def save_fig(fig, name: str) -> None:
    """Save a figure to reports/figures/<name>.png for use in the README."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
