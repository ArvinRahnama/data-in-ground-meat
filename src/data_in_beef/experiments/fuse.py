"""Late fusion of paired completed runs, with weights selected on inner validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.config import PathsConfig
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import compute_metrics, t1_metrics
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.models.base import LEVEL_COLUMNS, PROBA_COLUMNS, PattyPredictions
from data_in_beef.utils.runs import RunWriter, create_run_dir, read_run_json, read_run_table

KEYS = ["protocol", "repeat", "fold", "code"]
TRUTH = [*KEYS, "cell", "day", "true_type", "true_level", "true_compliance"]


def paired_tables(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require identical patty keys and truths with finite normalized predictions."""
    tables = []
    for original in (a, b):
        table = original.copy()
        table["code"] = table.code.astype(str)
        if table.empty or table.duplicated(KEYS).any() or "task" in table.columns:
            raise ConfigError("fusion requires unique, non-empty multitask predictions")
        values = table[[*PROBA_COLUMNS, *LEVEL_COLUMNS]].to_numpy(dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or (values[:, :4] < 0).any()
            or not np.allclose(values[:, :4].sum(axis=1), 1, atol=1e-4)
        ):
            raise ConfigError("fusion requires finite levels and normalized probabilities")
        tables.append(table.sort_values(KEYS).reset_index(drop=True))
    a, b = tables
    if not a[TRUTH].equals(b[TRUTH]):
        raise ConfigError("fusion patty identities or truth labels differ")
    return a, b


def blend_tables(a: pd.DataFrame, b: pd.DataFrame, weight: float) -> pd.DataFrame:
    """Blend probabilities and protein levels, then recompute all patty decisions."""
    a, b = paired_tables(a, b)
    if not 0 <= weight <= 1:
        raise ConfigError("fusion weight must be in [0, 1]")
    probabilities = (
        weight * a[list(PROBA_COLUMNS)].to_numpy()
        + (1 - weight) * b[list(PROBA_COLUMNS)].to_numpy()
    )
    levels = (
        weight * a[list(LEVEL_COLUMNS)].to_numpy()
        + (1 - weight) * b[list(LEVEL_COLUMNS)].to_numpy()
    )
    predicted = PattyPredictions(
        tuple(a.code), probabilities, levels, np.ones(len(a), dtype=np.int32)
    )
    return pd.concat([a[TRUTH], predicted.decisions().drop(columns="code")], axis=1)


# Weight of model A, in tie-break order: equal weight first, then the closest to it
# (ADR-0014 adds the single-model ends 0 and 1 to the original 0.25/0.5/0.75 grid).
WEIGHT_GRID = (0.5, 0.25, 0.75, 0.0, 1.0)


def inner_weight(validation_a: pd.DataFrame, validation_b: pd.DataFrame) -> float:
    """Choose a fixed weight using only paired inner-validation log-loss.

    Log-loss is meaningful only for calibrated probabilities: B1 runs therefore use the
    temperature calibration of ADR-0014. Exact ties keep the earlier grid entry.
    """
    return min(
        WEIGHT_GRID,
        key=lambda w: t1_metrics(blend_tables(validation_a, validation_b, w))["t1_log_loss"],
    )


def validate_membership(table: pd.DataFrame, splits: dict[str, Any], partition: str) -> None:
    """Require exactly the saved patties of ``partition`` ("test" or "val") in ``table``."""
    expected = {
        (f["protocol"], f["repeat"], f["fold"], str(c))
        for f in splits["folds"]
        for c in f[partition]
    }
    actual = set(table[KEYS].itertuples(index=False, name=None))
    if expected != actual:
        raise ConfigError(f"fusion predictions do not match saved {partition} membership")


def paired_runs(
    run_a: Path, run_b: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the shared splits, both environments and both configurations of two runs.

    Raises
    ------
    ConfigError
        If the runs differ in splits, spectral cache or labels.
    """
    splits = read_run_json(run_a, "splits.json")
    if splits != read_run_json(run_b, "splits.json"):
        raise ConfigError("fusion requires identical splits.json contents")
    environments = [read_run_json(p, "environment.json") for p in (run_a, run_b)]
    for field in ("cache_digest", "catalog_digest"):
        if not environments[0].get(field) or environments[0].get(field) != environments[1].get(
            field
        ):
            raise ConfigError(f"fusion {field} mismatch")
    return splits, environments, [read_run_json(p, "config.json") for p in (run_a, run_b)]


def run_fusion(
    paths: PathsConfig, run_a: Path, run_b: Path, weights: str = "equal", *, stack: bool = False
) -> Path:
    """Fuse identical saved splits; save weight provenance and all protocol metrics."""
    if weights not in ("equal", "inner"):
        raise ConfigError("weights must be equal or inner")
    splits, environments, configs = paired_runs(run_a, run_b)
    if any(c.get("permutation_control") for c in configs):
        raise ConfigError("permutation controls cannot be fused")
    if any(c.get("training", {}).get("level_output") == "classes" for c in configs):
        raise ConfigError("fusion averages regressed levels; level classes are not supported")
    a, b = paired_tables(*(read_run_table(p, "predictions.csv") for p in (run_a, run_b)))
    va, vb = paired_tables(*(read_run_table(p, "predictions_val.csv") for p in (run_a, run_b)))
    validate_membership(a, splits, "test")
    validate_membership(va, splits, "val")
    output, validation, selected, metrics = [], [], [], []
    for key, part in a.groupby(KEYS[:3], sort=True):
        identity = pd.Series(key, index=KEYS[:3])
        mask_b = (b[KEYS[:3]] == identity).all(axis=1)
        mask_v = (va[KEYS[:3]] == identity).all(axis=1)
        weight = 0.5 if weights == "equal" else inner_weight(va[mask_v], vb[mask_v])
        fused = blend_tables(part, b[mask_b], weight)
        output.append(fused)
        validation.append(blend_tables(va[mask_v], vb[mask_v], weight))
        selected.append(
            {
                "protocol": key[0],
                "repeat": key[1],
                "fold": key[2],
                "weight_a": weight,
                "selection": weights,
                "validation_codes": va.loc[mask_v, "code"].tolist(),
            }
        )
        metrics.append(
            {"protocol": key[0], "repeat": key[1], "fold": key[2], **compute_metrics(fused)}
        )
    purpose = "stack" if stack else "fusion"
    run = RunWriter(create_run_dir(paths.runs_dir, f"{purpose}-{weights}", str(a.protocol.iloc[0])))
    predictions = pd.concat(output, ignore_index=True)
    run.write_json(
        "config.json",
        {
            "model": "psnet_stack" if stack else "fusion",
            "rung": "R4" if stack else None,
            "confirmation": bool(configs[0].get("confirmation", False)),
            "weights": weights,
            "run_a": str(run_a.resolve()),
            "run_b": str(run_b.resolve()),
        },
    )
    run.write_json("splits.json", splits)
    run.write_json(
        "environment.json",
        {**environments[0], "sources": [str(run_a.resolve()), str(run_b.resolve())]},
    )
    run.write_json("weights.json", {"folds": selected})
    run.write_csv("predictions.csv", predictions)
    run.write_csv("predictions_val.csv", pd.concat(validation, ignore_index=True))
    run.write_csv("fold_metrics.csv", pd.DataFrame(metrics))
    run.write_json("metrics.json", summarize_predictions(predictions, n_boot=2000, seed=0))
    run.write_text(
        "README.md",
        (
            "# Reference-model stacking\n\nBoth models use the same instrument. "
            if stack
            else "# Late instrument fusion\n\nBoth instruments are required at inspection time. "
        )
        + "Inner-tuned validation scores are selection scores, not independent performance "
        f"estimates.\n\n{AUDIT_CAVEAT}\n",
    )
    run.mark_done()
    return run.path
