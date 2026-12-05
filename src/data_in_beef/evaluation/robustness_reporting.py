"""E3 leave-one-day-out comparisons from completed, matched prediction runs."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import COMPLIANCE_LABELS, TYPE_LABELS, compute_metrics
from data_in_beef.utils.runs import RunWriter, read_run_json, read_run_table

__all__ = ["write_robustness_report"]

_MODELS = ("psnet", "b1", "b2", "rh")
_TRUTH = ["code", "cell", "day", "true_type", "true_level", "true_compliance"]
_IDENTITY = ["repeat", "fold", "code"]


def _configuration(config: dict[str, Any]) -> str:
    normalized = copy.deepcopy(config)
    normalized.get("evaluation", {}).pop("protocols", None)
    return json.dumps(normalized, sort_keys=True)


def _validate_days(rows: pd.DataFrame, truth: pd.DataFrame, folds: list[dict[str, Any]]) -> None:
    per_fold = rows.groupby(["repeat", "fold"]).day
    if (
        set(rows["repeat"]) != {0}
        or (per_fold.nunique() != 1).any()
        or (per_fold.first().duplicated().any())
    ):
        raise ConfigError("P3 requires one held-out day per fold and one fold per day")
    day_by_code = truth.set_index("code").day.to_dict()
    for fold in folds:
        test_day = day_by_code[fold["test"][0]]
        if any(day_by_code.get(c) == test_day for c in [*fold["train"], *fold["val"]]):
            raise ConfigError("held-out P3 day occurs in training or validation")


def _validate_values(rows: pd.DataFrame) -> None:
    numeric = rows[["pred_level", "lvl_PP", "lvl_SP", "lvl_CP", *(f"p_{s}" for s in TYPE_LABELS)]]
    proba = rows[[f"p_{s}" for s in TYPE_LABELS]].to_numpy()
    if (
        not np.isfinite(numeric.to_numpy()).all()
        or (proba < 0).any()
        or not np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    ):
        raise ConfigError("invalid prediction probabilities or levels")
    if not set(rows.true_type).issubset(TYPE_LABELS) or not set(rows.pred_type).issubset(
        TYPE_LABELS
    ):
        raise ConfigError("unknown protein type")
    if not set(rows.true_compliance).issubset(COMPLIANCE_LABELS) or not set(
        rows.pred_compliance
    ).issubset(COMPLIANCE_LABELS):
        raise ConfigError("unknown compliance label")


def _read(path: Path) -> dict[str, Any]:
    config = read_run_json(path, "config.json")
    environment = read_run_json(path, "environment.json")
    splits = read_run_json(path, "splits.json")
    rows = read_run_table(path, "predictions.csv")
    if config.get("permutation_control") is not False:
        raise ConfigError(f"E3 requires unpermuted evaluations: {path}")
    model = config.get("model")
    if model not in _MODELS:
        raise ConfigError(f"unsupported E3 model: {model}")
    if environment.get("source") != ("hsi_pixels" if model == "psnet" else "hsi_mean"):
        raise ConfigError("E3 requires HSI pixel PSNet and mean-spectrum baselines")
    required = {
        *_TRUTH,
        *_IDENTITY,
        "protocol",
        "pred_type",
        "pred_level",
        "pred_compliance",
        *(f"p_{label}" for label in TYPE_LABELS),
        "lvl_PP",
        "lvl_SP",
        "lvl_CP",
    }
    if rows.empty or not required.issubset(rows.columns) or rows[list(required)].isna().any().any():
        raise ConfigError(f"missing prediction values: {path}")
    for column in ("code", "day"):
        rows[column] = rows[column].astype(str)
    protocols = set(rows.protocol)
    if len(protocols) != 1 or not protocols.issubset({"p1", "p3"}):
        raise ConfigError("E3 requires separate P1 and P3 runs")
    protocol = next(iter(protocols))
    folds = splits["folds"]
    expected = {(f["repeat"], f["fold"], c) for f in folds for c in f["test"]}
    actual = set(rows[_IDENTITY].itertuples(index=False, name=None))
    if (
        not folds
        or any(f["protocol"] != protocol for f in folds)
        or (len(rows) != len(expected) or actual != expected)
    ):
        raise ConfigError("prediction rows differ from saved test folds")
    if rows.duplicated(["repeat", "code"]).any():
        raise ConfigError("each patty must occur once per repeat")
    truth = rows[_TRUTH].drop_duplicates().sort_values("code").reset_index(drop=True)
    if truth.code.duplicated().any() or any(
        set(part.code) != set(truth.code) for _, part in rows.groupby("repeat")
    ):
        raise ConfigError("inconsistent patty identities or incomplete repeats")
    if protocol == "p3":
        _validate_days(rows, truth, folds)
    _validate_values(rows)
    for key in ("cache_digest", "catalog_digest"):
        if not environment.get(key):
            raise ConfigError(f"missing {key}")
    return {
        "path": path,
        "model": model,
        "protocol": protocol,
        "config": _configuration(config),
        "environment": environment,
        "splits": splits,
        "rows": rows,
        "truth": truth,
    }


def _matched(paths: Sequence[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    runs = {}
    for path in paths:
        record = _read(path)
        key = (record["model"], record["protocol"])
        if key in runs:
            raise ConfigError(f"duplicate E3 run: {key}")
        runs[key] = record
    if set(runs) != {(model, protocol) for model in _MODELS for protocol in ("p1", "p3")}:
        raise ConfigError("E3 requires P1 and P3 for PSNet, B1, B2 and RH")
    reference = runs[("psnet", "p1")]
    for (model, protocol), record in runs.items():
        if any(
            record["environment"][key] != reference["environment"][key]
            for key in ("cache_digest", "catalog_digest")
        ):
            raise ConfigError("E3 runs use different data")
        if not record["truth"].equals(reference["truth"]):
            raise ConfigError("E3 runs use different patty metadata")
        if record["splits"] != runs[("psnet", protocol)]["splits"]:
            raise ConfigError(f"{protocol}: saved folds differ across models")
        if record["config"] != runs[(model, "p1")]["config"]:
            raise ConfigError(f"{model}: configurations differ between P1 and P3")
    return runs


def write_robustness_report(paths: Sequence[Path], destination: Path) -> pd.DataFrame:
    """Write E3 per-day metrics and P1-to-P3 gaps from eight matched run directories.

    P1 averages pooled out-of-fold metrics across repeats; P3 pools all held-out
    days before computing metrics. Gaps are descriptive percentage-point drops,
    not hypothesis tests. Inputs must be complete and outputs are immutable.

    Returns
    -------
    pandas.DataFrame
        One row per model, with P1/P3 metrics and balanced-accuracy drop in pp.
    """
    runs = _matched(paths)
    summary, per_day = [], []
    for model in _MODELS:
        p1, p3 = (runs[(model, p)]["rows"] for p in ("p1", "p3"))
        p1_metrics = pd.DataFrame([compute_metrics(g) for _, g in p1.groupby("repeat")]).mean()
        p3_metrics = compute_metrics(p3)
        summary.append(
            {
                "model": model,
                "p1_balanced_accuracy": p1_metrics["t1_balanced_accuracy"],
                "p3_balanced_accuracy": p3_metrics["t1_balanced_accuracy"],
                "drop_pp": 100
                * (p1_metrics["t1_balanced_accuracy"] - p3_metrics["t1_balanced_accuracy"]),
                "p1_rmse": p1_metrics["t2_rmse"],
                "p3_rmse": p3_metrics["t2_rmse"],
                "p1_t3_macro_f1": p1_metrics["t3_macro_f1"],
                "p3_t3_macro_f1": p3_metrics["t3_macro_f1"],
            }
        )
        for day, group in p3.groupby("day", sort=True):
            counts = group.true_type.value_counts()
            per_day.append(
                {
                    "model": model,
                    "day": str(day),
                    "n_patties": len(group),
                    **{f"n_{label}": int(counts.get(label, 0)) for label in TYPE_LABELS},
                    **compute_metrics(group),
                }
            )
    summary_frame, day_frame = pd.DataFrame(summary), pd.DataFrame(per_day)
    lines = [
        "# E3 acquisition-day robustness",
        "",
        "P1 averages pooled out-of-fold scores over repeats. P3 pools predictions across "
        "all held-out days; its overall score is not the average of the day scores.",
        "",
        "| Model | P1 balanced accuracy | P3 balanced accuracy | Drop (pp) | P3 RMSE (% w/w) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_frame.itertuples():
        lines.append(
            f"| {row.model} | {row.p1_balanced_accuracy:.2%} | "
            f"{row.p3_balanced_accuracy:.2%} | {row.drop_pp:.2f} | {row.p3_rmse:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Per-day P3 scores",
            "",
            "Balanced accuracy uses only the true classes present in each day. "
            "Support counts are shown in C/PP/SP/CP order; absent classes have no recall estimate.",
            "",
            "| Model | Day | Support | Balanced accuracy | RMSE (% w/w) | T3 macro-F1 |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in day_frame.itertuples():
        level_rmse = cast(float, row.t2_rmse)
        rmse = f"{level_rmse:.3f}" if np.isfinite(level_rmse) else "N/A"
        lines.append(
            f"| {row.model} | {row.day} | {row.n_C}/{row.n_PP}/{row.n_SP}/{row.n_CP} | "
            f"{row.t1_balanced_accuracy:.2%} | {rmse} | {row.t3_macro_f1:.4f} |"
        )
    lines.extend(
        [
            "",
            "These are descriptive comparisons. H3 uncertainty testing remains part of "
            "the full statistical report; these gaps alone do not establish superiority.",
            "",
            AUDIT_CAVEAT,
            "",
        ]
    )
    run = RunWriter(destination)
    run.write_csv("robustness_summary.csv", summary_frame)
    run.write_csv("per_day.csv", day_frame)
    run.write_json("run_manifest.json", {f"{m}_{p}": str(r["path"]) for (m, p), r in runs.items()})
    run.write_text("robustness_report.md", "\n".join(lines))
    run.mark_done()
    return summary_frame
