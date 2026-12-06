"""The single evaluation loop used for every model and protocol (06 section 5).

For each fold: fit on the training patties, predict the test patties once, record the
inner-validation predictions, and write the run directory of 06 section 7.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource
from data_in_beef.evaluation.metrics import compute_metrics
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.models.base import PattyModel, PattyPredictions
from data_in_beef.splits import Fold, folds_digest, save_folds, validate_folds
from data_in_beef.utils.runs import RunWriter, capture_environment
from data_in_beef.utils.seeding import derive_seed

__all__ = ["EvaluationResult", "prediction_rows", "run_evaluation"]

logger = logging.getLogger(__name__)

ModelFactory = Callable[[], PattyModel]


@dataclass(frozen=True)
class EvaluationResult:
    """Outputs of one evaluation run."""

    predictions: pd.DataFrame
    val_predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    summary: dict[str, dict[str, object]]


def prediction_rows(
    predictions: PattyPredictions, fold: Fold, catalog: Catalog, task: str = "multitask"
) -> pd.DataFrame:
    """Return the ``predictions.csv`` rows of one fold: identifiers, truth and decisions."""
    decisions = predictions.decisions()
    patties = [catalog.patty(code) for code in predictions.codes]
    truth = pd.DataFrame(
        {
            "protocol": fold.protocol,
            "repeat": fold.repeat,
            "fold": fold.fold,
            "code": [p.code for p in patties],
            "cell": [p.cell for p in patties],
            "day": [p.day for p in patties],
            "true_type": [p.protein.label for p in patties],
            "true_level": [p.level for p in patties],
            "true_compliance": [p.compliance.value for p in patties],
        }
    )
    table = pd.concat([truth, decisions.drop(columns=["code"])], axis=1)
    if task != "multitask":
        table["task"] = task
        table["pred_level"] = np.nan
        table["pred_compliance"] = ""
        if task == "type":
            table[["lvl_PP", "lvl_SP", "lvl_CP"]] = np.nan
        elif task == "level":
            table["pred_type"] = ""
            table[["p_C", "p_PP", "p_SP", "p_CP"]] = np.nan
            table["oracle_level"] = [
                0.0
                if int(p.protein) == 0
                else float(np.clip(predictions.level_by_protein[i, int(p.protein) - 1], 0, 6))
                for i, p in enumerate(patties)
            ]
        else:
            raise ValueError("unknown prediction task")
    return table


def run_evaluation(  # noqa: PLR0913 - the evaluation loop is configured by keyword only
    model_factory: ModelFactory,
    source: InstanceSource,
    catalog: Catalog,
    folds: Sequence[Fold],
    run: RunWriter,
    *,
    base_seed: int,
    config: dict[str, Any] | None = None,
    save_instance_outputs: bool = False,
    save_models: bool = False,
    n_boot: int = 2000,
    extra_environment: dict[str, Any] | None = None,
    task: str = "multitask",
) -> EvaluationResult:
    """Evaluate a model over folds and write a complete run directory.

    Parameters
    ----------
    model_factory : callable
        Returns a fresh, unfitted model for every fold.
    source : InstanceSource
        Input representation.
    catalog : Catalog
        Patty labels and days.
    folds : sequence of Fold
        Saved folds; validated before any fitting (07 section 5).
    run : RunWriter
        Destination run directory.
    base_seed : int
        Fold seeds are ``derive_seed(base_seed, repeat, fold)``.
    config : dict, optional
        Resolved configuration, written to ``config.yaml`` content as JSON-compatible data.
    save_instance_outputs : bool
        Write per-instance outputs of every test patty (for maps and aggregation ablations).
    save_models : bool
        Write every fold's fitted model.
    n_boot : int
        Bootstrap draws for the confidence intervals (0 disables them).
    extra_environment : dict, optional
        Extra facts for ``environment.json``, e.g. cache and catalogue digests.
    """
    validate_folds(folds, catalog)
    save_folds(run.file("splits.json"), folds, catalog)
    run.write_json(
        "environment.json",
        capture_environment(
            {
                "catalog_digest": catalog.digest(),
                "folds_digest": folds_digest(folds),
                "source": source.name,
                **(extra_environment or {}),
            }
        ),
    )
    if config is not None:
        run.write_json("config.json", config)

    test_rows, val_rows, fold_rows, logs = [], [], [], []
    for index, fold in enumerate(folds):
        started = time.perf_counter()
        model = model_factory()
        seed = derive_seed(base_seed, fold.repeat, fold.fold)
        report = model.fit(fold, source, catalog, seed)
        if report.details:
            run.write_json(f"fit_details/{fold.key}.json", report.details)
        predictions = model.predict(fold.test, source)
        if set(predictions.codes) != set(fold.test):
            raise RuntimeError(f"{fold.key}: the model did not predict exactly the test patties")
        rows = prediction_rows(predictions, fold, catalog, task)
        test_rows.append(rows)
        if report.val_predictions is not None:
            val_rows.append(prediction_rows(report.val_predictions, fold, catalog, task))
        if report.log is not None:
            logs.append(
                report.log.assign(protocol=fold.protocol, repeat=fold.repeat, fold=fold.fold)
            )
        if save_instance_outputs:
            _write_instance_outputs(model, source, fold, run)
        if save_models:
            model.save(run.file(f"models/r{fold.repeat}_f{fold.fold}.pt"))
        metrics = compute_metrics(rows)
        fold_rows.append(
            {
                "protocol": fold.protocol,
                "repeat": fold.repeat,
                "fold": fold.fold,
                "n_train": len(fold.train),
                "n_val": len(fold.val),
                "n_test": len(fold.test),
                "fit_seconds": report.seconds,
                "best_epoch": report.best_epoch,
                **{
                    f"detail_{k}": v
                    for k, v in report.details.items()
                    if isinstance(v, str | int | float | bool)
                },
                **metrics,
            }
        )
        logger.info(
            "%s (%d/%d): T1 balanced accuracy %.3f, T2 RMSE %.2f, %.1f s",
            fold.key,
            index + 1,
            len(folds),
            metrics.get("t1_balanced_accuracy", float("nan")),
            metrics.get("t2_rmse", metrics.get("t2_oracle_rmse", float("nan"))),
            time.perf_counter() - started,
        )

    predictions_table = pd.concat(test_rows, ignore_index=True)
    val_table = pd.concat(val_rows, ignore_index=True) if val_rows else pd.DataFrame()
    fold_table = pd.DataFrame(fold_rows)
    run.write_csv("predictions.csv", predictions_table)
    run.write_csv("predictions_val.csv", val_table)
    run.write_csv("fold_metrics.csv", fold_table)
    if logs:
        run.write_csv("training_log.csv", pd.concat(logs, ignore_index=True))
    summary = summarize_predictions(predictions_table, n_boot=n_boot, seed=base_seed)
    run.write_json("metrics.json", summary)
    run.mark_done()
    return EvaluationResult(predictions_table, val_table, fold_table, summary)


def _write_instance_outputs(
    model: PattyModel, source: InstanceSource, fold: Fold, run: RunWriter
) -> None:
    """Write ``instance_outputs/r{repeat}_{code}.npz`` for every test patty of a fold."""
    for code in fold.test:
        outputs = model.instance_outputs(code, source)
        if outputs is None:
            return
        np.savez_compressed(
            run.file(f"instance_outputs/r{fold.repeat}_{code}.npz"),
            type_proba=outputs.type_proba.astype(np.float16),
            level_by_protein=outputs.level_by_protein.astype(np.float16),
            fold=np.asarray([fold.fold]),
        )
