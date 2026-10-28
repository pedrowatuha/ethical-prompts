"""Shared figure styling and output.

The figures in the paper are sized for a single-column page and set in a serif
face to match the body text, so they are applied here once rather than restated
in each notebook.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as cfg

#: Palette. Blue reads as neutral, red as ethical, green as the control arm.
NEUTRAL_COLOR = "#2f6f9f"
ETHICAL_COLOR = "#c2503a"
CONTROL_COLOR = "#3f8f5f"
MUTED_COLOR = "#b9b9b9"

#: Per-model colours, fixed so a model keeps its colour across every figure.
MODEL_COLORS = {model: f"C{i}" for i, model in enumerate(cfg.MODEL_ORDER)}

#: Per-model markers, so the figures survive greyscale printing.
MODEL_MARKERS = dict(zip(cfg.MODEL_ORDER, "os^Dv"))

RC_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.titlepad": 5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
}


def use_paper_style() -> None:
    """Apply the paper's figure style to the current session."""
    mpl.rcParams.update(RC_PARAMS)


def save_figure(fig, name: str, directory: Path | None = None) -> Path:
    """Write a figure as both PDF (for LaTeX) and PNG (for the repository view).

    Returns the path of the PDF.
    """
    directory = Path(directory or cfg.FIGURES_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    stem = name[:-4] if name.endswith(".pdf") else name
    pdf_path = directory / f"{stem}.pdf"
    fig.savefig(pdf_path)
    fig.savefig(directory / f"{stem}.png")
    return pdf_path


def save_table(frame, name: str, directory: Path | None = None) -> Path:
    """Write a results table to CSV so it can be diffed between runs."""
    directory = Path(directory or cfg.TABLES_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name if name.endswith(".csv") else f"{name}.csv")
    frame.to_csv(path)
    return path


def model_legend_handles(labels: dict[str, str] | None = None):
    """Handles for a shared per-model legend."""
    from matplotlib.lines import Line2D

    labels = labels or cfg.MODEL_TICKS
    return [
        Line2D(
            [], [], color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            linestyle="", markersize=4, label=labels[m],
        )
        for m in cfg.MODEL_ORDER
    ]


__all__ = [
    "use_paper_style",
    "save_figure",
    "save_table",
    "model_legend_handles",
    "MODEL_COLORS",
    "MODEL_MARKERS",
    "NEUTRAL_COLOR",
    "ETHICAL_COLOR",
    "CONTROL_COLOR",
    "MUTED_COLOR",
    "plt",
]
