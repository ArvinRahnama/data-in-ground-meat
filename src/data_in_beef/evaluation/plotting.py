"""Shared drawing style of every static figure: colours, axes, heatmaps and saving.

Colours follow one fixed scheme: categorical slots in a fixed order (never cycled, at
most three per chart), one sequential blue ramp for magnitudes, and neutral ink for text.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

__all__ = [
    "GRID",
    "INK",
    "INK_SECONDARY",
    "SERIES",
    "SURFACE",
    "heatmap",
    "new_figure",
    "save_figure",
    "style_axes",
]

# Categorical slots, in fixed order: blue, orange, aqua. The first three validate on all
# pairs (CVD and normal vision), so they are safe in scatter plots as well as bars.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "dib_blue",
    ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"],
)
DPI = 160


def new_figure(width: float, height: float) -> Figure:
    """Return an off-screen figure of the given size in inches."""
    figure = Figure(figsize=(width, height), constrained_layout=True, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    return figure


def style_axes(ax: Axes, *, grid_axis: Literal["both", "x", "y", ""] = "y") -> None:
    """Apply the recessive axis style: no box, light grid, secondary-ink labels."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def save_figure(figure: Figure, path: Path) -> Path:
    """Write the figure as PNG, release its memory and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI, facecolor=SURFACE)
    figure.clear()
    return path


def heatmap(  # noqa: PLR0913 - explicit labels and annotation format
    ax: Axes,
    values: np.ndarray[Any, np.dtype[np.float64]],
    rows: Sequence[str],
    columns: Sequence[str],
    *,
    vmax: float = 1.0,
    fmt: str = "{:.2f}",
    fontsize: float = 8,
    label_from: float = 0.0,
) -> Any:
    """Draw a sequential heatmap; cells with a value of at least ``label_from`` are labelled."""
    artist = ax.imshow(values, vmin=0, vmax=vmax, cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isfinite(value) and value >= label_from:
                ink = SURFACE if value > 0.6 * vmax else INK
                ax.text(
                    j,
                    i,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color=ink,
                )
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    return artist
