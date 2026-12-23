"""Confusion matrices of the level-class model: 19 cells, and levels per protein (T4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.domain import ALL_CELLS, LEVELS
from data_in_beef.evaluation.metrics import (
    PROTEIN_LABELS,
    confusion,
    level_classes,
    predicted_cells,
    true_cells,
)
from data_in_beef.evaluation.plotting import (
    INK,
    INK_SECONDARY,
    heatmap,
    new_figure,
    save_figure,
)

__all__ = ["cell_confusion", "level_confusion"]


def _row_shares(matrix: NDArray[np.int64]) -> NDArray[np.float64]:
    """Return each row divided by its sum; rows without patties are NaN."""
    counts = matrix.astype(np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.full_like(counts, np.nan), where=totals > 0)


def cell_confusion(table: pd.DataFrame, title: str, path: Path) -> Path:
    """Draw the row-normalised 19 x 19 confusion matrix of protein type and level class."""
    values = _row_shares(confusion(true_cells(table), predicted_cells(table), ALL_CELLS))
    figure = new_figure(9.4, 8.2)
    ax = figure.subplots()
    names = [cell.replace("-", " ") + "%" for cell in ALL_CELLS]
    artist = heatmap(ax, values, names, names, fmt="{:.0%}", fontsize=6.5, label_from=0.05)
    ax.tick_params(axis="x", labelrotation=60)
    # Separate the control and the three proteins: 1, then six levels each.
    for edge in (0.5, 6.5, 12.5):
        ax.axhline(edge, color=INK_SECONDARY, linewidth=0.9)
        ax.axvline(edge, color=INK_SECONDARY, linewidth=0.9)
    ax.set(xlabel="Predicted type and level", ylabel="True type and level", title=title)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    figure.colorbar(artist, ax=ax, shrink=0.8, label="Share of the true class (labels from 5%)")
    return save_figure(figure, path)


def level_confusion(table: pd.DataFrame, title: str, path: Path) -> Path:
    """Draw one 6 x 6 level confusion matrix per protein.

    The level is read from the output of the true protein, so the panels show how well the
    level is recognised whatever type was predicted.
    """
    labels = [str(level) for level in LEVELS]
    figure = new_figure(10.6, 4.0)
    axes = figure.subplots(1, len(PROTEIN_LABELS), sharey=True)
    artist: Any = None
    for ax, protein in zip(axes, PROTEIN_LABELS, strict=True):
        part = table[table["true_type"] == protein]
        predicted = level_classes(part[f"lvl_{protein}"])
        true = part["true_level"].astype(int)
        values = _row_shares(confusion(true, predicted, labels))
        percent = [f"{label}%" for label in labels]
        artist = heatmap(ax, values, percent, percent, fmt="{:.0%}", label_from=0.005)
        accuracy = float((predicted == true.to_numpy()).mean()) if len(part) else float("nan")
        ax.set(xlabel="Predicted level", title=f"{protein} · {accuracy:.0%} exact")
        ax.title.set_color(INK)
        ax.xaxis.label.set_color(INK_SECONDARY)
    axes[0].set_ylabel("True level", color=INK_SECONDARY)
    figure.colorbar(artist, ax=list(axes), shrink=0.85, label="Share of the true level")
    figure.suptitle(title, color=INK, fontsize=11)
    return save_figure(figure, path)
