"""Fixed wavelength windows and publication-ready occlusion curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray


def occlusion_windows(wavelengths: NDArray[np.float64]) -> list[tuple[int, int, float]]:
    """Return eight-band windows at stride four, with their mean wavelengths."""
    return [
        (start, start + 8, float(wavelengths[start : start + 8].mean()))
        for start in range(0, len(wavelengths) - 7, 4)
    ]


def plot_importance(table: pd.DataFrame, destination: Path) -> None:
    """Plot fold-mean changes and fold SD, marking the reference wavelengths."""
    figure = Figure(figsize=(11, 6), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    grouped = table.groupby("wavelength_nm")
    for ax, metric, label in zip(
        axes,
        ("delta_ba", "delta_rmse"),
        ("Loss of balanced accuracy", "Increase in RMSE (% w/w)"),
        strict=True,
    ):
        mean, sd = grouped[metric].mean(), grouped[metric].std()
        ax.plot(mean.index, mean.values)
        ax.fill_between(mean.index, mean - sd, mean + sd, alpha=0.2)
        ax.axhline(0, color="gray", linewidth=0.5)
        for band in (1019, 1154, 1248, 1378, 1450):
            ax.axvline(band, linestyle=":", color="gray", linewidth=0.7)
        ax.set_ylabel(label)
    axes[0].set_title("Eight-band occlusion · P1 repeat 0 · mean ± fold SD")
    axes[1].set_xlabel("Wavelength (nm)")
    figure.savefig(destination, dpi=180)
    figure.clear()
