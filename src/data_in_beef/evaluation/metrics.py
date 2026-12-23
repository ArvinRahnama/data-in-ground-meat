"""Patty-level metrics for tasks T0–T4 and the comparability metrics (05 section 5).

All functions take a predictions table with the columns of ``predictions.csv`` (06 section 7):
``true_type``, ``true_level``, ``true_compliance``, ``pred_type``, ``p_C … p_CP``,
``lvl_PP … lvl_CP``, ``pred_level``, ``pred_compliance`` and ``cell``. Undefined values (for
example a sensitivity without positives) are NaN.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import f1_score

from data_in_beef.domain import ALL_CELLS, LEGAL_LIMIT_PCT, LEVEL_THRESHOLD, LEVELS, Compliance

__all__ = [
    "COMPLIANCE_LABELS",
    "HEADLINE_METRICS",
    "TYPE_LABELS",
    "classification_summary",
    "comparability_metrics",
    "compute_metrics",
    "confusion",
    "headline_metrics",
    "level_classes",
    "per_cell_accuracy",
    "predicted_cells",
    "regression_summary",
    "t0_metrics",
    "t1_metrics",
    "t2_metrics",
    "t3_metrics",
    "t4_metrics",
    "true_cells",
]

TYPE_LABELS = ("C", "PP", "SP", "CP")
# Probability floor of the log-loss (as in scikit-learn).
_LOG_EPS = 1e-15
PROTEIN_LABELS = ("PP", "SP", "CP")
COMPLIANCE_LABELS = tuple(c.value for c in Compliance)
HEADLINE_METRICS = (
    "t1_balanced_accuracy",
    "t1_accuracy",
    "t2_rmse",
    "t3_macro_f1",
    "t0_sensitivity_1",
)


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def confusion(
    true: Iterable[Any], predicted: Iterable[Any], labels: Sequence[str]
) -> NDArray[np.int64]:
    """Return the confusion matrix with true classes as rows and predicted classes as columns."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(true, predicted, strict=True):
        matrix[index[str(t)], index[str(p)]] += 1
    return matrix


def classification_summary(
    true: Iterable[Any], predicted: Iterable[Any], labels: Sequence[str], prefix: str
) -> dict[str, float]:
    """Return accuracy, balanced accuracy, macro-F1 and one-vs-rest sensitivity/specificity.

    Balanced accuracy is the mean recall over the classes present in ``true``; macro-F1 is
    averaged over ``labels``.
    """
    true = [str(v) for v in true]
    predicted = [str(v) for v in predicted]
    matrix = confusion(true, predicted, labels)
    total = int(matrix.sum())
    metrics = {
        f"{prefix}_accuracy": _ratio(int(np.trace(matrix)), total),
        f"{prefix}_n": float(total),
    }
    recalls = []
    for i, label in enumerate(labels):
        tp = matrix[i, i]
        fn = matrix[i].sum() - tp
        fp = matrix[:, i].sum() - tp
        tn = total - tp - fn - fp
        metrics[f"{prefix}_se_{label}"] = _ratio(tp, tp + fn)
        metrics[f"{prefix}_sp_{label}"] = _ratio(tn, tn + fp)
        if tp + fn:
            recalls.append(tp / (tp + fn))
    metrics[f"{prefix}_balanced_accuracy"] = float(np.mean(recalls)) if recalls else float("nan")
    metrics[f"{prefix}_macro_f1"] = (
        float(
            f1_score(
                list(true), list(predicted), labels=list(labels), average="macro", zero_division=0
            )
        )
        if total
        else float("nan")
    )
    return metrics


def t1_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return protein-type (T1) metrics, with the log-loss of the patty probabilities."""
    metrics = classification_summary(table["true_type"], table["pred_type"], TYPE_LABELS, "t1")
    if len(table):
        proba = table[[f"p_{label}" for label in TYPE_LABELS]].to_numpy(dtype=np.float64)
        # Rows sum to 1 only up to rounding (e.g. after a CSV round trip); renormalise.
        proba = np.clip(proba, 0.0, None)
        proba = proba / proba.sum(axis=1, keepdims=True)
        # Computed directly: sklearn's log_loss assumes alphabetically ordered columns, while
        # ours follow the class order [C, PP, SP, CP].
        true_index = np.asarray([TYPE_LABELS.index(str(v)) for v in table["true_type"]])
        p_true = np.clip(proba[np.arange(true_index.size), true_index], _LOG_EPS, 1.0)
        metrics["t1_log_loss"] = float(-np.mean(np.log(p_true)))
    return metrics


def t0_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return detection (T0) metrics: adulterated vs control, and sensitivity per level."""
    adulterated = table["true_type"] != "C"
    detected = table["pred_type"] != "C"
    metrics = {
        "t0_sensitivity": _ratio((adulterated & detected).sum(), adulterated.sum()),
        "t0_specificity": _ratio((~adulterated & ~detected).sum(), (~adulterated).sum()),
        "t0_accuracy": _ratio((adulterated == detected).sum(), len(table)),
    }
    for level in LEVELS:
        at_level = adulterated & (table["true_level"] == level)
        metrics[f"t0_sensitivity_{level}"] = _ratio((at_level & detected).sum(), at_level.sum())
    return metrics


def regression_summary(true: ArrayLike, predicted: ArrayLike, prefix: str) -> dict[str, float]:
    """Return RMSE, MAE, bias, R² and RPD (SD of the reference / RMSE) of level predictions."""
    y = np.asarray(true, dtype=np.float64)
    y_hat = np.asarray(predicted, dtype=np.float64)
    if y.size == 0:
        return {f"{prefix}_{k}": float("nan") for k in ("rmse", "mae", "bias", "r2", "rpd", "n")}
    error = y_hat - y
    rmse = float(np.sqrt(np.mean(error**2)))
    total = float(np.sum((y - y.mean()) ** 2))
    sd = float(np.std(y, ddof=1)) if y.size > 1 else float("nan")
    return {
        f"{prefix}_rmse": rmse,
        f"{prefix}_mae": float(np.mean(np.abs(error))),
        f"{prefix}_bias": float(np.mean(error)),
        f"{prefix}_r2": 1.0 - float(np.sum(error**2)) / total if total else float("nan"),
        f"{prefix}_rpd": _ratio(sd, rmse),
        f"{prefix}_n": float(y.size),
    }


def t2_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return inclusion-level (T2) metrics over protein patties, pooled and per protein.

    *End-to-end* uses the level read from the predicted type (0 when predicted control);
    *conditional* keeps only patties whose type was predicted correctly.
    """
    proteins = table[table["true_type"] != "C"]
    correct = proteins[proteins["pred_type"] == proteins["true_type"]]
    metrics = regression_summary(proteins["true_level"], proteins["pred_level"], "t2")
    metrics.update(regression_summary(correct["true_level"], correct["pred_level"], "t2_cond"))
    for label in PROTEIN_LABELS:
        subset = proteins[proteins["true_type"] == label]
        metrics.update(
            regression_summary(subset["true_level"], subset["pred_level"], f"t2_{label}")
        )
    return metrics


def t3_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return compliance (T3) metrics, with ``>3%`` as positive, and false accusations."""
    metrics = classification_summary(
        table["true_compliance"], table["pred_compliance"], COMPLIANCE_LABELS, "t3"
    )
    illegal = table["true_compliance"] == Compliance.NON_COMPLIANT.value
    flagged = table["pred_compliance"] == Compliance.NON_COMPLIANT.value
    metrics["t3_sensitivity_illegal"] = _ratio((illegal & flagged).sum(), illegal.sum())
    metrics["t3_specificity_illegal"] = _ratio((~illegal & ~flagged).sum(), (~illegal).sum())
    metrics["t3_false_accusation_rate"] = _ratio((~illegal & flagged).sum(), (~illegal).sum())
    return metrics


def comparability_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return the metrics that mirror the reference study's reporting (05 sections 5, 11).

    * ``within_compliance_<P>``: among patties of true protein *P*, accuracy of
      ``<=3%`` vs ``>3%`` from the level output for *P* (the reference hierarchy's node 2).
    * ``per_protein_t3_<P>``: T3 accuracy restricted to controls plus protein *P*.
    * ``joint_accuracy``: type and compliance both correct (7 classes).
    """
    metrics: dict[str, float] = {}
    for label in PROTEIN_LABELS:
        subset = table[table["true_type"] == label]
        decided_illegal = (
            subset[f"illegal_{label}"]
            if f"illegal_{label}" in subset.columns
            else subset[f"lvl_{label}"] > LEVEL_THRESHOLD
        )
        truly_illegal = subset["true_level"] > LEGAL_LIMIT_PCT
        metrics[f"within_compliance_{label}"] = _ratio(
            (decided_illegal == truly_illegal).sum(), len(subset)
        )
        scope = table[table["true_type"].isin(["C", label])]
        metrics[f"per_protein_t3_{label}"] = _ratio(
            (scope["pred_compliance"] == scope["true_compliance"]).sum(), len(scope)
        )
    joint = (table["pred_type"] == table["true_type"]) & (
        table["pred_compliance"] == table["true_compliance"]
    )
    metrics["joint_accuracy"] = _ratio(joint.sum(), len(table))
    return metrics


def per_cell_accuracy(table: pd.DataFrame) -> dict[str, float]:
    """Return T1 accuracy per cell, keyed ``cell_acc_<cell>``."""
    return {
        f"cell_acc_{cell}": _ratio((group["pred_type"] == group["true_type"]).sum(), len(group))
        for cell, group in table.groupby("cell", sort=True)
    }


def level_classes(levels: ArrayLike) -> NDArray[np.int64]:
    """Return the level class (1-6) nearest to each predicted level in % w/w.

    Classified levels are integers already, so only regressed levels are rounded.
    """
    rounded = np.rint(np.asarray(levels, dtype=np.float64))
    return np.clip(rounded, LEVELS[0], LEVELS[-1]).astype(np.int64)


def _cells(types: Iterable[Any], levels: ArrayLike) -> list[str]:
    return [
        "C-0" if kind == "C" else f"{kind}-{level}"
        for kind, level in zip(types, level_classes(levels), strict=True)
    ]


def true_cells(table: pd.DataFrame) -> list[str]:
    """Return the true cell of every row, e.g. ``"PP-3"``, or ``"C-0"`` for control."""
    return _cells(table["true_type"], table["true_level"])


def predicted_cells(table: pd.DataFrame) -> list[str]:
    """Return the predicted cell of every row: predicted type and nearest level class."""
    return _cells(table["pred_type"], table["pred_level"])


def _cell_balanced_accuracy(table: pd.DataFrame) -> float:
    """Return the mean over the cells present of the share with type and level class right."""
    level_right = level_classes(table["pred_level"]) == table["true_level"].to_numpy()
    control = (table["true_type"] == "C").to_numpy()
    correct = (table["pred_type"] == table["true_type"]).to_numpy() & (control | level_right)
    keys = [table["true_type"], table["true_level"]]
    return float(pd.Series(correct, index=table.index).groupby(keys).mean().mean())


def t4_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return cell (T4) metrics: protein type and level class (1-6 %) together, 19 classes.

    ``t4_accuracy``, ``t4_balanced_accuracy``, ``t4_macro_f1`` and the recalls
    ``t4_se_<cell>`` need the type **and** the level class to be right.
    ``t4_level_accuracy`` (also per protein) and ``t4_level_within_1`` read the level output
    of the true protein, so they judge the level alone. ``t4_log_loss`` is reported when the
    model gives level-class probabilities. Regressed levels are rounded to the nearest
    class, so every model can be compared.
    """
    summary = classification_summary(true_cells(table), predicted_cells(table), ALL_CELLS, "t4")
    metrics = {k: v for k, v in summary.items() if not k.startswith("t4_sp_")}
    metrics["t4_balanced_accuracy"] = _cell_balanced_accuracy(table)
    errors = []
    for label in PROTEIN_LABELS:
        subset = table[table["true_type"] == label]
        error = np.abs(level_classes(subset[f"lvl_{label}"]) - subset["true_level"].to_numpy())
        metrics[f"t4_level_accuracy_{label}"] = _ratio(int((error == 0).sum()), len(error))
        errors.append(error)
    pooled = np.concatenate(errors)
    metrics["t4_level_accuracy"] = _ratio(int((pooled == 0).sum()), len(pooled))
    metrics["t4_level_within_1"] = _ratio(int((pooled <= 1).sum()), len(pooled))
    if "plvl_PP_1" in table.columns and len(table):
        proba = [
            row[f"p_{row['true_type']}"]
            * (
                1.0
                if row["true_type"] == "C"
                else row[f"plvl_{row['true_type']}_{int(row['true_level'])}"]
            )
            for row in table.to_dict("records")
        ]
        metrics["t4_log_loss"] = float(-np.mean(np.log(np.clip(proba, _LOG_EPS, 1.0))))
    return metrics


def compute_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return every scalar metric of a predictions table as one flat dictionary."""
    if "task" in table.columns:
        tasks = set(table["task"])
        if tasks == {"type"}:
            return {**t1_metrics(table), **t0_metrics(table), **per_cell_accuracy(table)}
        if tasks == {"level"}:
            proteins = table[table["true_type"] != "C"]
            metrics = regression_summary(
                proteins["true_level"], proteins["oracle_level"], "t2_oracle"
            )
            for label in PROTEIN_LABELS:
                subset = proteins[proteins["true_type"] == label]
                metrics.update(
                    regression_summary(
                        subset["true_level"], subset["oracle_level"], f"t2_oracle_{label}"
                    )
                )
            return metrics
        raise ValueError("a prediction table must contain exactly one supported task")
    metrics = {}
    for function in (
        t1_metrics,
        t0_metrics,
        t2_metrics,
        t3_metrics,
        t4_metrics,
        comparability_metrics,
    ):
        metrics.update(function(table))
    metrics.update(per_cell_accuracy(table))
    return metrics


def headline_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Return the headline metrics only (cheap enough for bootstrapping)."""
    if "task" in table.columns:
        return {
            k: v
            for k, v in compute_metrics(table).items()
            if k in (*HEADLINE_METRICS, "t2_oracle_rmse")
        }
    t1 = classification_summary(table["true_type"], table["pred_type"], TYPE_LABELS, "t1")
    t3 = classification_summary(
        table["true_compliance"], table["pred_compliance"], COMPLIANCE_LABELS, "t3"
    )
    proteins = table[table["true_type"] != "C"]
    error = proteins["pred_level"].to_numpy(dtype=np.float64) - proteins["true_level"].to_numpy(
        dtype=np.float64
    )
    at_one = proteins[proteins["true_level"] == 1]
    return {
        "t1_balanced_accuracy": t1["t1_balanced_accuracy"],
        "t1_accuracy": t1["t1_accuracy"],
        "t2_rmse": float(np.sqrt(np.mean(error**2))) if error.size else float("nan"),
        "t3_macro_f1": t3["t3_macro_f1"],
        "t0_sensitivity_1": _ratio((at_one["pred_type"] != "C").sum(), len(at_one)),
        "t4_balanced_accuracy": _cell_balanced_accuracy(table),
    }
