"""Static PNG figures for completed runs and for cross-model comparisons.

Every figure is built from saved run files (``predictions.csv``, ``metrics.json``,
``training_log.csv``), never from live models, so it can be regenerated at any time.
Colours follow one fixed scheme: categorical slots in a fixed order (never cycled, at
most three per chart), one sequential blue ramp for magnitudes, and neutral ink for text.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from data_in_beef.evaluation.metrics import (
    COMPLIANCE_LABELS,
    PROTEIN_LABELS,
    TYPE_LABELS,
    compute_metrics,
    confusion,
)

__all__ = [
    "SERIES",
    "comparison_figures",
    "metrics_table",
    "run_figures",
]

# Categorical slots, in fixed order: blue, orange, aqua. The first three validate on all
# pairs (CVD and normal vision), so they are safe in scatter plots as well as bars.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_GRID = "#e4e3df"
_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "dib_blue",
    ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"],
)
_DPI = 160
_PROTOCOL_NAMES = {
    "p1": "P1 · 5×5 CV",
    "p2": "P2 · 70:30 split",
    "p3": "P3 · leave one day out",
}


def _figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height), constrained_layout=True, facecolor=_SURFACE)
    FigureCanvasAgg(figure)
    return figure


def _style(ax: Axes, *, grid_axis: Literal["both", "x", "y", ""] = "y") -> None:
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(_INK_SECONDARY)
    ax.yaxis.label.set_color(_INK_SECONDARY)
    ax.title.set_color(_INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=_GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=_DPI, facecolor=_SURFACE)
    figure.clear()
    return path


def _heatmap(  # noqa: PLR0913 - explicit labels and annotation format
    ax: Axes,
    values: np.ndarray[Any, np.dtype[np.float64]],
    rows: Sequence[str],
    columns: Sequence[str],
    *,
    vmax: float = 1.0,
    fmt: str = "{:.2f}",
) -> Any:
    artist = ax.imshow(values, vmin=0, vmax=vmax, cmap=_SEQUENTIAL, aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isfinite(value):
                ink = _SURFACE if value > 0.6 * vmax else _INK
                ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=8, color=ink)
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=_INK_SECONDARY, labelsize=8, length=0)
    return artist


def _confusion(
    table: pd.DataFrame, task: str, labels: Sequence[str], title: str, path: Path
) -> Path:
    matrix = confusion(table[f"true_{task}"], table[f"pred_{task}"], labels).astype(float)
    totals = matrix.sum(axis=1, keepdims=True)
    values = np.divide(matrix, totals, out=np.full_like(matrix, np.nan), where=totals > 0)
    figure = _figure(4.6, 3.8)
    ax = figure.subplots()
    artist = _heatmap(ax, values, labels, labels)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    ax.title.set_color(_INK)
    ax.xaxis.label.set_color(_INK_SECONDARY)
    ax.yaxis.label.set_color(_INK_SECONDARY)
    figure.colorbar(artist, ax=ax, shrink=0.85, label="Share of true class")
    return _save(figure, path)


def _level_scatter(table: pd.DataFrame, title: str, path: Path) -> Path:
    figure = _figure(5.2, 4.4)
    ax = figure.subplots()
    _style(ax, grid_axis="both")
    rng = np.random.default_rng(0)
    for color, label in zip(SERIES, PROTEIN_LABELS, strict=True):
        part = table[table.true_type == label]
        jitter = rng.uniform(-0.12, 0.12, len(part))
        ax.scatter(
            part.true_level + jitter,
            part.pred_level,
            s=14,
            alpha=0.45,
            color=color,
            edgecolors=_SURFACE,
            linewidths=0.4,
            label=label,
        )
    ax.plot([0, 6], [0, 6], color=_INK_SECONDARY, linestyle=":", linewidth=1)
    ax.set(
        xlabel="Formulated level (% w/w, jittered)",
        ylabel="Predicted level (% w/w)",
        xlim=(0.4, 6.6),
        ylim=(-0.3, 6.6),
        title=title,
    )
    ax.legend(title="True protein", fontsize=8, title_fontsize=8, frameon=False)
    return _save(figure, path)


def _cell_accuracy(table: pd.DataFrame, title: str, path: Path) -> Path:
    correct = (table.true_type == table.pred_type) & (
        table.true_compliance == table.pred_compliance
    )
    values = np.full((len(PROTEIN_LABELS), 6), np.nan)
    for i, protein in enumerate(PROTEIN_LABELS):
        for level in range(1, 7):
            mask = (table.true_type == protein) & (table.true_level.round() == level)
            if mask.any():
                values[i, level - 1] = float(correct[mask].mean())
    figure = _figure(5.6, 2.6)
    ax = figure.subplots()
    artist = _heatmap(ax, values, PROTEIN_LABELS, [f"{lv}%" for lv in range(1, 7)])
    ax.set(xlabel="Formulated level", title=title)
    ax.title.set_color(_INK)
    ax.xaxis.label.set_color(_INK_SECONDARY)
    figure.colorbar(artist, ax=ax, shrink=0.9, label="Type and compliance correct")
    return _save(figure, path)


def _per_day(table: pd.DataFrame, title: str, path: Path) -> Path:
    days = sorted(table.day.unique())
    scores = [compute_metrics(table[table.day == d])["t1_balanced_accuracy"] for d in days]
    present = [
        "+".join(c for c in TYPE_LABELS if c in set(table.loc[table.day == d, "true_type"]))
        for d in days
    ]
    figure = _figure(6.4, 3.6)
    ax = figure.subplots()
    _style(ax)
    ax.bar(range(len(days)), scores, width=0.6, color=SERIES[0])
    for x, score in enumerate(scores):
        ax.text(x, score + 0.02, f"{score:.2f}", ha="center", fontsize=8, color=_INK_SECONDARY)
    ax.set_xticks(range(len(days)), [f"{d}\n{c}" for d, c in zip(days, present, strict=True)])
    ax.set(
        ylim=(0, 1.08),
        xlabel="Held-out day and the classes it contains",
        ylabel="T1 recall averaged over classes present",
        title=title,
    )
    return _save(figure, path)


def _training_curves(log: pd.DataFrame, title: str, path: Path) -> Path:
    figure = _figure(6.0, 3.6)
    ax = figure.subplots()
    _style(ax, grid_axis="both")
    keys = [k for k in ("protocol", "repeat", "fold") if k in log]
    groups = list(log.groupby(keys)) if keys else [("all", log)]
    for _, part in groups:
        ax.plot(part.epoch, part.train_loss, color=SERIES[0], alpha=0.18, linewidth=0.8)
        if "val_loss" in part:
            ax.plot(part.epoch, part.val_loss, color=SERIES[1], alpha=0.18, linewidth=0.8)
    for column, color, label in (
        ("train_loss", SERIES[0], "training (median over fits)"),
        ("val_loss", SERIES[1], "inner validation (median over fits)"),
    ):
        if column in log:
            median = log.groupby("epoch")[column].median()
            ax.plot(median.index, median.to_numpy(), color=color, linewidth=2, label=label)
    ax.set(xlabel="Epoch", ylabel="Loss", title=title)
    ax.legend(fontsize=8, frameon=False)
    return _save(figure, path)


def run_figures(run: Path, destination: Path, *, label: str | None = None) -> list[Path]:
    """Write every figure supported by one completed run's saved files.

    Multitask prediction runs get type and compliance confusion matrices, a level scatter
    and a per-cell accuracy map; P3 runs add per-day accuracy; trained runs add their
    learning curves. Unsupported files are skipped, so any run directory is accepted.
    """
    name = label or run.name
    written: list[Path] = []
    predictions = run / "predictions.csv"
    if predictions.is_file():
        table = pd.read_csv(predictions, dtype={"code": str})
        multitask = "task" not in table.columns
        if "task" not in table.columns or set(table.task) == {"type"}:
            written.append(
                _confusion(
                    table,
                    "type",
                    TYPE_LABELS,
                    f"{name}\nProtein type (T1)",
                    destination / "confusion_type.png",
                )
            )
        if multitask:
            written.append(
                _confusion(
                    table,
                    "compliance",
                    COMPLIANCE_LABELS,
                    f"{name}\nCompliance (T3)",
                    destination / "confusion_compliance.png",
                )
            )
            written.append(
                _level_scatter(table, f"{name}\nInclusion level (T2)", destination / "levels.png")
            )
            written.append(
                _cell_accuracy(table, f"{name}\nAccuracy per cell", destination / "cells.png")
            )
        if set(table.protocol) == {"p3"} and "day" in table and "task" not in table.columns:
            written.append(
                _per_day(table, f"{name}\nHeld-out acquisition days", destination / "per_day.png")
            )
    log = run / "training_log.csv"
    if log.is_file():
        frame = pd.read_csv(log)
        if {"epoch", "train_loss"} <= set(frame.columns) and not frame.empty:
            written.append(
                _training_curves(frame, f"{name}\nLearning curves", destination / "training.png")
            )
    return written


def _grouped_bars(  # noqa: PLR0913 - explicit series description
    rows: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
    *,
    ylim: tuple[float, float] | None = None,
    chance: float | None = None,
) -> Path:
    models = list(dict.fromkeys(rows.model))
    protocols = [p for p in ("p1", "p2", "p3") if p in set(rows.protocol)]
    width = 0.8 / max(len(protocols), 1)
    figure = _figure(max(7.0, 0.62 * len(models) + 2.5), 4.2)
    ax = figure.subplots()
    _style(ax)
    for offset, (protocol, color) in enumerate(zip(protocols, SERIES, strict=False)):
        part = rows[rows.protocol == protocol].set_index("model").reindex(models)
        x = np.arange(len(models)) + (offset - (len(protocols) - 1) / 2) * width
        ax.bar(
            x,
            part[f"{metric}_mean"].to_numpy(dtype=float),
            width=width * 0.92,
            color=color,
            yerr=part[f"{metric}_sd"].to_numpy(dtype=float),
            error_kw={"elinewidth": 0.8, "ecolor": _INK_SECONDARY, "capsize": 1.5},
            label=_PROTOCOL_NAMES[protocol],
        )
    if chance is not None:
        ax.axhline(chance, color=_INK_SECONDARY, linestyle="--", linewidth=0.8)
        ax.text(len(models) - 0.5, chance + 0.015, "chance", ha="right", fontsize=7)
    ax.set_xticks(range(len(models)), models, rotation=35, ha="right")
    ax.set(ylabel=ylabel, title=title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(
        fontsize=8,
        frameon=False,
        ncols=len(protocols),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
    )
    return _save(figure, path)


def _detection_by_level(
    means: Mapping[str, Mapping[str, float]], path: Path, models: Sequence[str]
) -> Path:
    figure = _figure(6.0, 3.8)
    ax = figure.subplots()
    _style(ax, grid_axis="both")
    for model, color in zip(models, SERIES, strict=False):
        values = [means[model].get(f"t0_sensitivity_{level}", np.nan) for level in range(1, 7)]
        ax.plot(
            range(1, 7), values, marker="o", markersize=5, linewidth=2, color=color, label=model
        )
    ax.set(
        xlabel="Formulated level (% w/w)",
        ylabel="Detection sensitivity (T0)",
        ylim=(0, 1.05),
        title="P1 · detection of added protein by level",
    )
    ax.legend(fontsize=8, frameon=False)
    return _save(figure, path)


def _sensitivity(summary: pd.DataFrame, path: Path) -> Path:
    column = "validation_loss_mean" if "validation_loss_mean" in summary else "mean"
    spread = "validation_loss_std" if "validation_loss_std" in summary else "std"
    ordered = summary.reset_index(drop=True)
    figure = _figure(6.4, 0.28 * len(ordered) + 1.4)
    ax = figure.subplots()
    _style(ax, grid_axis="x")
    y = np.arange(len(ordered))[::-1]
    colors = [SERIES[1] if s == "default" else SERIES[0] for s in ordered.setting]
    ax.barh(
        y,
        ordered[column],
        xerr=ordered[spread],
        color=colors,
        height=0.6,
        error_kw={"elinewidth": 0.8, "ecolor": _INK_SECONDARY, "capsize": 1.5},
    )
    ax.set_yticks(y, ordered.setting)
    ax.set(
        xlabel="Inner-validation loss (lower is better; λ rows not comparable)",
        title="S1 · one-at-a-time sensitivity, P1 repeat 0",
    )
    return _save(figure, path)


def _ablations(table: pd.DataFrame, path: Path) -> Path:
    rows = table.dropna(subset=["t1_balanced_accuracy"])
    figure = _figure(6.4, 3.6)
    ax = figure.subplots()
    _style(ax)
    colors = [SERIES[1] if a == "primary" else SERIES[0] for a in rows.ablation]
    ax.bar(range(len(rows)), rows.t1_balanced_accuracy, color=colors, width=0.6)
    for x, value in enumerate(rows.t1_balanced_accuracy):
        ax.text(x, value + 0.015, f"{value:.2f}", ha="center", fontsize=8, color=_INK_SECONDARY)
    ax.set_xticks(range(len(rows)), rows.ablation, rotation=30, ha="right")
    ax.set(ylim=(0, 1.08), ylabel="T1 balanced accuracy (P1)", title="PSNet ablations · HSI P1")
    return _save(figure, path)


def comparison_figures(
    metrics: pd.DataFrame,
    destination: Path,
    *,
    ablations: pd.DataFrame | None = None,
    sensitivity: pd.DataFrame | None = None,
) -> list[Path]:
    """Write cross-model comparison figures from a long metrics table.

    ``metrics`` has one row per (model, protocol) with ``<metric>_mean`` and
    ``<metric>_sd`` columns, as written by :func:`metrics_table`.
    """
    written = [
        _grouped_bars(
            metrics,
            "t1_balanced_accuracy",
            "T1 balanced accuracy",
            "Protein type (T1) by model and protocol",
            destination / "t1_balanced_accuracy.png",
            ylim=(0, 1.05),
            chance=0.25,
        ),
        _grouped_bars(
            metrics,
            "t3_macro_f1",
            "T3 macro-F1",
            "Compliance (T3: C, ≤3%, >3%) by model and protocol",
            destination / "t3_macro_f1.png",
            ylim=(0, 1.05),
        ),
        _grouped_bars(
            metrics,
            "t2_rmse",
            "T2 RMSE (% w/w, lower is better)",
            "Inclusion level (T2) error by model and protocol",
            destination / "t2_rmse.png",
        ),
    ]
    p1 = metrics[metrics.protocol == "p1"].set_index("model")
    means: dict[str, dict[str, float]] = {}
    for model, row in p1.iterrows():
        means[str(model)] = {
            str(k).removesuffix("_mean"): float(v)
            for k, v in row.items()
            if str(k).endswith("_mean") and pd.notna(v)
        }
    chosen = [m for m in ("psnet_hsi", "b1_hsi", "psnet_micronir") if m in means]
    if chosen:
        written.append(_detection_by_level(means, destination / "detection_by_level.png", chosen))
    if ablations is not None and not ablations.empty:
        written.append(_ablations(ablations, destination / "ablations.png"))
    if sensitivity is not None and not sensitivity.empty:
        written.append(_sensitivity(sensitivity, destination / "sensitivity_s1.png"))
    return written


def metrics_table(runs: Mapping[str, Mapping[str, Path]], metrics: Sequence[str]) -> pd.DataFrame:
    """Collect per-repeat means and SDs of ``metrics`` from saved ``metrics.json`` files."""
    rows = []
    for model, protocols in runs.items():
        for protocol, path in protocols.items():
            if not (Path(path) / "metrics.json").is_file():
                continue
            summary = json.loads((Path(path) / "metrics.json").read_text(encoding="utf-8"))
            block = summary.get(protocol, {})
            row: dict[str, Any] = {"model": model, "protocol": protocol, "run": str(path)}
            for metric in metrics:
                row[f"{metric}_mean"] = block.get("mean", {}).get(metric, np.nan)
                row[f"{metric}_sd"] = block.get("sd", {}).get(metric, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)
