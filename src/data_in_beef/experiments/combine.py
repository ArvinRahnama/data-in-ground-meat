"""Combined model: protein type of one run, level class of another (ADR-0019, ADR-0020)."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.config import PathsConfig
from data_in_beef.domain import LEVEL_PROTEINS, LEVELS
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import compute_metrics, t4_metrics
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.experiments.fuse import (
    KEYS,
    TRUTH,
    paired_runs,
    paired_tables,
    validate_membership,
)
from data_in_beef.experiments.psnet import psnet_variant
from data_in_beef.models.base import (
    LEVEL_COLUMNS,
    LEVEL_PROBA_COLUMNS,
    PROBA_COLUMNS,
    PattyPredictions,
)
from data_in_beef.utils.runs import RunWriter, create_run_dir, read_run_json, read_run_table

__all__ = ["combine_tables", "run_combination", "select_level_run", "select_level_width"]

logger = logging.getLogger(__name__)

SELECTION_METRIC = "t4_balanced_accuracy"
# Widths of the steering curve in % w/w, from no steering to the strongest (ADR-0020).
LEVEL_WIDTHS: tuple[float | None, ...] = (None, 4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5)
_FLOOR = 1e-12


def _steer(
    level_proba: NDArray[np.float64], regressed: NDArray[np.float64], width: float
) -> NDArray[np.float64]:
    """Multiply (n, 3, 6) level probabilities by a bell curve around (n, 3) regressed levels."""
    distance = np.asarray(LEVELS, dtype=np.float64) - regressed[:, :, None]
    log_proba = np.log(np.clip(level_proba, _FLOOR, 1.0)) - distance**2 / (2 * width**2)
    proba = np.exp(log_proba - log_proba.max(axis=2, keepdims=True))
    return np.asarray(proba / proba.sum(axis=2, keepdims=True), dtype=np.float64)


def combine_tables(
    type_table: pd.DataFrame, level_table: pd.DataFrame, level_width: float | None = None
) -> pd.DataFrame:
    """Return decisions with the type of one table and the level classes of the other.

    The level is read from the level output of the protein that the type model chose, so
    every decision (type, level, compliance, cell) is recomputed for each patty. With a
    ``level_width`` in % w/w, the regressed levels of the type table (B3 in a B1 run) steer
    the level classes; a smaller width trusts them more (ADR-0020).
    """
    if level_width is not None and level_width <= 0:
        raise ConfigError("the level width must be positive")
    if not set(LEVEL_PROBA_COLUMNS) <= set(level_table.columns):
        raise ConfigError("the level run must predict level classes (PSNet-19, ADR-0018)")
    types, levels = paired_tables(type_table, level_table)
    shape = (len(levels), len(LEVEL_PROTEINS), len(LEVELS))
    level_proba = levels[list(LEVEL_PROBA_COLUMNS)].to_numpy(dtype=np.float64).reshape(shape)
    level_by_protein = levels[list(LEVEL_COLUMNS)].to_numpy(dtype=np.float64)
    if level_width is not None:
        regressed = types[list(LEVEL_COLUMNS)].to_numpy(dtype=np.float64)
        level_proba = _steer(level_proba, regressed, level_width)
        level_by_protein = np.asarray(LEVELS, dtype=np.float64)[level_proba.argmax(axis=2)]
    predicted = PattyPredictions(
        tuple(types["code"]),
        types[list(PROBA_COLUMNS)].to_numpy(dtype=np.float64),
        level_by_protein,
        levels["n_instances"].to_numpy(dtype=np.int32),
        level_proba=level_proba,
    )
    decisions = predicted.decisions()
    if decisions["pred_type"].tolist() != types["pred_type"].tolist():
        raise ConfigError("the type run's decisions do not follow from its probabilities")
    return pd.concat([types[TRUTH], decisions.drop(columns="code")], axis=1)


def select_level_run(type_run: Path, level_runs: Sequence[Path]) -> tuple[Path, pd.DataFrame]:
    """Choose the level run by the combined model's inner-validation T4 balanced accuracy.

    Only ``predictions_val.csv`` is read, never an outer-test prediction. Exact ties keep
    the earlier run, so list the simplest candidate first.

    Returns
    -------
    chosen : Path
    scores : DataFrame
        One row per candidate, in the given order, with its validation scores.
    """
    if not level_runs:
        raise ConfigError("at least one level run is required")
    type_validation = read_run_table(type_run, "predictions_val.csv")
    rows = []
    for run in level_runs:
        paired_runs(type_run, run)
        table = combine_tables(type_validation, read_run_table(run, "predictions_val.csv"))
        metrics = t4_metrics(table)
        training = read_run_json(run, "config.json").get("training", {})
        rows.append(
            {
                "run": run.name,
                "level_distance_weight": training.get("level_distance_weight", 0.0),
                "n_validation_predictions": len(table),
                **{
                    f"validation_{name}": metrics[name]
                    for name in (SELECTION_METRIC, "t4_level_accuracy", "t4_level_within_1")
                },
            }
        )
    scores = pd.DataFrame(rows)
    best = int(scores[f"validation_{SELECTION_METRIC}"].to_numpy().argmax())
    scores["selected"] = [i == best for i in range(len(scores))]
    return level_runs[best], scores


def select_level_width(type_run: Path, level_run: Path) -> tuple[float | None, pd.DataFrame]:
    """Choose one steering width by inner-validation T4 balanced accuracy, pooled over folds.

    Only ``predictions_val.csv`` is read. Exact ties keep the wider curve. Returns the width
    (``None`` for no steering) and one row of validation scores per width.
    """
    tables = [read_run_table(run, "predictions_val.csv") for run in (type_run, level_run)]
    rows = []
    for width in LEVEL_WIDTHS:
        metrics = t4_metrics(combine_tables(tables[0], tables[1], width))
        rows.append(
            {
                "level_width": "none" if width is None else width,
                f"validation_{SELECTION_METRIC}": metrics[SELECTION_METRIC],
                "validation_t4_level_accuracy": metrics["t4_level_accuracy"],
            }
        )
    scores = pd.DataFrame(rows)
    best = int(scores[f"validation_{SELECTION_METRIC}"].to_numpy().argmax())
    scores["selected"] = [i == best for i in range(len(scores))]
    return LEVEL_WIDTHS[best], scores


def _model_name(config: dict[str, Any]) -> str:
    name = str(config.get("model", "model"))
    return psnet_variant(config.get("training", {})) if name == "psnet" else name


def run_combination(
    paths: PathsConfig,
    type_run: Path,
    level_runs: Sequence[Path],
    *,
    level_width: float | Literal["inner"] | None = None,
    n_boot: int = 2000,
) -> Path:
    """Join two completed runs of identical splits into a combined-model run.

    With several level runs, :func:`select_level_run` chooses one and its scores are saved
    in ``level_selection.csv``. The level network's ``training_log.csv`` is copied, because
    it is the only part of the combination that is trained over epochs. Two permutation
    controls with the same permuted labels can be combined; a control and a real run cannot.
    ``level_width`` steers the level with the type run's regressed levels: a width in % w/w,
    or ``"inner"`` to choose it with :func:`select_level_width`.
    """
    level_run, scores = select_level_run(type_run, level_runs)
    splits, environments, configs = paired_runs(type_run, level_run)
    permuted = [bool(c.get("permutation_control")) for c in configs]
    if permuted[0] != permuted[1]:
        raise ConfigError("a permutation control can only be combined with another control")
    widths = None
    if level_width == "inner":
        level_width, widths = select_level_width(type_run, level_run)
    table, validation = (
        combine_tables(read_run_table(type_run, name), read_run_table(level_run, name), level_width)
        for name in ("predictions.csv", "predictions_val.csv")
    )
    validate_membership(table, splits, "test")
    validate_membership(validation, splits, "val")
    names = [_model_name(c) for c in configs]
    suffix = ("" if level_width is None else "-steered") + ("-permuted" if permuted[0] else "")
    run = RunWriter(
        create_run_dir(
            paths.runs_dir,
            f"combined-{names[0]}-{names[1]}{suffix}",
            str(table["protocol"].iloc[0]),
        )
    )
    sources = {"type_run": str(type_run.resolve()), "level_run": str(level_run.resolve())}
    run.write_json(
        "config.json",
        {
            "model": "combined",
            "type_model": names[0],
            "level_model": names[1],
            "level_width": level_width,
            "permutation_control": permuted[0],
            **sources,
        },
    )
    run.write_json("splits.json", splits)
    run.write_json("environment.json", {**environments[1], "sources": list(sources.values())})
    run.write_csv("level_selection.csv", scores)
    if widths is not None:
        run.write_csv("level_width_selection.csv", widths)
    run.write_csv("predictions.csv", table)
    run.write_csv("predictions_val.csv", validation)
    folds = [
        {**dict(zip(KEYS[:3], key, strict=True)), **compute_metrics(part)}
        for key, part in table.groupby(KEYS[:3], sort=True)
    ]
    run.write_csv("fold_metrics.csv", pd.DataFrame(folds))
    run.write_json("metrics.json", summarize_predictions(table, n_boot=n_boot, seed=0))
    log = level_run / "training_log.csv"
    if log.is_file():
        shutil.copy2(log, run.file("training_log.csv"))
    steering = (
        ""
        if level_width is None
        else f"The regressed level of {names[0]} steers the level class with a width of "
        f"{level_width:g} % w/w (ADR-0020). "
    )
    run.write_text(
        "README.md",
        f"# Combined model\n\nProtein type from {names[0]}, level class from {names[1]} for "
        f"that protein (ADR-0019). {steering}No model was trained to combine them. "
        "`training_log.csv` "
        f"belongs to {names[1]}; its own type output is not used here.\n\n{AUDIT_CAVEAT}\n",
    )
    run.mark_done()
    logger.info("combined %s (type) and %s (level) in %s", names[0], names[1], run.path.name)
    return run.path
