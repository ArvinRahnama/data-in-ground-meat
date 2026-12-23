"""Loss and validation diagrams drawn from a run's ``training_log.csv`` (05 section 10).

Fits stop early at different epochs. A median is therefore drawn only while at least half
of the fits are still training; later epochs would describe the slowest fits only.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from data_in_beef.evaluation.plotting import (
    INK,
    INK_SECONDARY,
    SERIES,
    new_figure,
    save_figure,
    style_axes,
)

__all__ = ["learning_curve_figures"]

_FIT_KEYS = ("protocol", "repeat", "fold", "member")
_MAX_FITS_IN_GRID = 25
_TRAINING = "training (per pixel, augmented)"
_VALIDATION = "inner validation (per patty)"
_LOSS_PANELS = (
    ("Total loss", "train_loss", "val_loss"),
    ("Protein-type loss", "train_type_loss", "val_type_loss"),
    ("Level loss", "train_level_loss", "val_level_loss"),
)
_ACCURACIES = (
    ("val_type_accuracy", "protein type (4 classes)"),
    ("val_level_accuracy", "level class (6 classes, true protein known)"),
    ("val_cell_accuracy", "type and level together (19 classes)"),
)


def _fits(log: pd.DataFrame) -> list[tuple[Hashable, pd.DataFrame]]:
    """Return one (key, rows) pair per fitted model, in log order."""
    keys = [k for k in _FIT_KEYS if k in log and log[k].notna().all()]
    if not keys:
        return [("all", log)]
    return [(key, part.sort_values("epoch")) for key, part in log.groupby(keys, sort=True)]


def _available(log: pd.DataFrame, *columns: str) -> bool:
    return all(c in log.columns and log[c].notna().any() for c in columns)


def _median(log: pd.DataFrame, column: str, n_fits: int) -> pd.Series:
    """Return the per-epoch median over fits while at least half of them are training."""
    grouped = log.dropna(subset=[column]).groupby("epoch")[column]
    return grouped.median()[grouped.count() * 2 >= n_fits]


def _draw(ax: Axes, log: pd.DataFrame, column: str, color: str, label: str) -> None:
    """Draw every fit as a faint line and the median over fits as a strong line."""
    fits = _fits(log)
    if len(fits) > 1:
        for _, part in fits:
            ax.plot(part["epoch"], part[column], color=color, alpha=0.15, linewidth=0.7)
    median = _median(log, column, len(fits))
    ax.plot(median.index, median.to_numpy(), color=color, linewidth=2, label=label)


def _limits(log: pd.DataFrame, *columns: str) -> tuple[float, float]:
    """Return y limits that ignore the largest 1 % of values, such as first-epoch spikes."""
    values = np.concatenate([log[c].dropna().to_numpy(dtype=np.float64) for c in columns])
    top = float(np.percentile(values, 99))
    return 0.0, top * 1.08 if top > 0 else 1.0


def _loss_figure(log: pd.DataFrame, name: str, path: Path) -> Path:
    """Draw training and validation loss: total, protein type and level."""
    panels = [p for p in _LOSS_PANELS if _available(log, p[1], p[2])]
    figure = new_figure(3.9 * len(panels) + 0.6, 4.0)
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    for ax, (title, train, validation) in zip(axes, panels, strict=True):
        style_axes(ax, grid_axis="both")
        _draw(ax, log, train, SERIES[0], _TRAINING)
        _draw(ax, log, validation, SERIES[1], _VALIDATION)
        ax.set(xlabel="Epoch", title=title, ylim=_limits(log, train, validation))
    axes[0].set_ylabel("Loss")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=8, frameon=False)
    n_fits = len(_fits(log))
    note = f" (median of {n_fits} fits, each fit faint)" if n_fits > 1 else ""
    figure.suptitle(f"{name}\nTraining and validation loss{note}", color=INK, fontsize=11)
    return save_figure(figure, path)


def _accuracy_figure(log: pd.DataFrame, name: str, path: Path) -> Path:
    """Draw inner-validation accuracy per epoch for type, level class and cell."""
    figure = new_figure(6.6, 4.4)
    ax = figure.subplots()
    style_axes(ax, grid_axis="both")
    for (column, label), color in zip(_ACCURACIES, SERIES, strict=True):
        if _available(log, column):
            _draw(ax, log, column, color, label)
    n_fits = len(_fits(log))
    note = f" (median of {n_fits} fits)" if n_fits > 1 else ""
    ax.set(
        xlabel="Epoch",
        ylabel="Accuracy on inner-validation patties",
        ylim=(0, 1.02),
        title=f"{name}\nValidation accuracy{note}",
    )
    figure.legend(loc="outside lower center", ncols=1, fontsize=8, frameon=False)
    return save_figure(figure, path)


def _fit_title(key: Hashable) -> str:
    if isinstance(key, tuple) and len(key) == 3:  # noqa: PLR2004 - protocol, repeat, fold
        return f"repeat {key[1]} · fold {key[2]}"
    return str(key)


def _grid_figure(log: pd.DataFrame, name: str, path: Path) -> Path:
    """Draw one small loss panel per fit, with the restored (best) epoch marked."""
    fits = _fits(log)
    columns = min(5, len(fits))
    rows = math.ceil(len(fits) / columns)
    figure = new_figure(2.3 * columns + 0.6, 1.8 * rows + 1.1)
    axes = figure.subplots(rows, columns, squeeze=False, sharex=True, sharey=True).ravel()
    for ax, (key, part) in zip(axes, fits, strict=False):
        style_axes(ax, grid_axis="both")
        ax.plot(part["epoch"], part["train_loss"], color=SERIES[0], linewidth=1.4, label=_TRAINING)
        ax.plot(part["epoch"], part["val_loss"], color=SERIES[1], linewidth=1.4, label=_VALIDATION)
        best = int(part["epoch"].iloc[int(part["val_loss"].argmin())])
        ax.axvline(
            best,
            color=INK_SECONDARY,
            linestyle=":",
            linewidth=1,
            label="best epoch (weights restored)",
        )
        ax.set_title(f"{_fit_title(key)} · best {best}", fontsize=8, color=INK)
        ax.set_ylim(*_limits(log, "train_loss", "val_loss"))
    for ax in axes[len(fits) :]:
        ax.set_visible(False)
    figure.supxlabel("Epoch", fontsize=9, color=INK_SECONDARY)
    figure.supylabel("Total loss", fontsize=9, color=INK_SECONDARY)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=3, fontsize=8, frameon=False)
    figure.suptitle(f"{name} · loss of every fit", color=INK, fontsize=11, x=0.01, ha="left")
    return save_figure(figure, path)


def _total_only(log: pd.DataFrame, name: str, path: Path) -> Path:
    """Draw the total loss of logs written before the loss parts were recorded."""
    figure = new_figure(6.0, 3.6)
    ax = figure.subplots()
    style_axes(ax, grid_axis="both")
    _draw(ax, log, "train_loss", SERIES[0], _TRAINING)
    if _available(log, "val_loss"):
        _draw(ax, log, "val_loss", SERIES[1], _VALIDATION)
    ax.set(xlabel="Epoch", ylabel="Loss", title=f"{name}\nLearning curves")
    ax.legend(fontsize=8, frameon=False)
    return save_figure(figure, path)


def learning_curve_figures(log: pd.DataFrame, name: str, destination: Path) -> list[Path]:
    """Write the loss and validation diagrams that a training log supports.

    Logs with loss parts give ``loss.png`` (total, type and level loss), ``validation.png``
    (accuracy per epoch) and, for at most 25 fits, ``loss_per_fit.png``. Older logs hold the
    total loss only and give ``training.png``.

    Parameters
    ----------
    log : DataFrame
        ``training_log.csv``: one row per epoch and fit, with at least ``epoch`` and
        ``train_loss``.
    name : str
        Run label used in the titles.
    destination : Path
        Folder of the PNG files.
    """
    if not _available(log, "train_type_loss", "val_type_loss"):
        return [_total_only(log, name, destination / "training.png")]
    written = [_loss_figure(log, name, destination / "loss.png")]
    if any(_available(log, column) for column, _ in _ACCURACIES):
        written.append(_accuracy_figure(log, name, destination / "validation.png"))
    if len(_fits(log)) <= _MAX_FITS_IN_GRID:
        written.append(_grid_figure(log, name, destination / "loss_per_fit.png"))
    return written
