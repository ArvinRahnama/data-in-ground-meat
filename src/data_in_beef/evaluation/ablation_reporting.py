"""Matched A2/A3 training comparisons and A5 aggregation replay checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.config import PSNetConfig, from_mapping
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import HEADLINE_METRICS, compute_metrics
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.utils.runs import RunWriter, read_run_json, read_run_table

_KEYS = ["protocol", "repeat", "fold", "code"]
_VALUES = ["p_C", "p_PP", "p_SP", "p_CP", "lvl_PP", "lvl_SP", "lvl_CP", "pred_level"]


def verify_mean_replay(reference: pd.DataFrame, replay: pd.DataFrame) -> float:
    """Require matching test identities, metadata, decisions and numerical predictions.

    Returns the largest absolute output difference. A replay may differ by at
    most 1e-6 (absolute plus relative tolerance); categorical decisions must
    match exactly before the other aggregation rules are reported.
    """
    a, b = [t.copy() for t in (reference, replay)]
    for table in (a, b):
        table["code"] = table.code.astype(str)
    a, b = [t.sort_values(_KEYS).reset_index(drop=True) for t in (a, b)]
    fixed = [
        *_KEYS,
        "cell",
        "day",
        "true_type",
        "true_level",
        "true_compliance",
        "pred_type",
        "pred_compliance",
        "n_instances",
    ]
    if (
        a.duplicated(_KEYS).any()
        or b.duplicated(_KEYS).any()
        or not np.array_equal(a[fixed].to_numpy(dtype=object), b[fixed].to_numpy(dtype=object))
    ):
        raise ConfigError("mean replay differs from reference identities, metadata or decisions")
    av, bv = (t[_VALUES].to_numpy(dtype=np.float64) for t in (a, b))
    if not np.allclose(av, bv, rtol=1e-6, atol=1e-6):
        raise ConfigError(
            "mean replay predictions differ from the reference; check device and data"
        )
    return float(np.max(np.abs(av - bv)))


def write_aggregation_report(
    run: RunWriter,
    tables: Mapping[str, pd.DataFrame],
    *,
    n_boot: int,
    seed: int,
) -> None:
    """Write all A5 variants together without choosing a winner from test scores."""
    if set(tables) != {"mean", "vote", "logit"}:
        raise ConfigError("A5 report requires all three aggregation rules")
    rows = []
    for method, table in tables.items():
        summary = summarize_predictions(table, n_boot=n_boot, seed=seed)
        run.write_csv(f"{method}/predictions.csv", table)
        run.write_json(f"{method}/metrics.json", summary)
        mean = summary["p1"]["mean"]
        assert isinstance(mean, dict)
        rows.append({"aggregation": method, **mean})
    frame = pd.DataFrame(rows)
    baseline = float(frame.loc[frame.aggregation == "mean", "t1_balanced_accuracy"].iloc[0])
    frame["balanced_accuracy_change_pp"] = 100 * (frame.t1_balanced_accuracy - baseline)
    run.write_csv("ablation_summary.csv", frame)
    lines = [
        "# A5 aggregation ablation",
        "",
        "Every rule uses the same saved P1 checkpoints and all held-out pixels. "
        "There is no retraining or selection of a preferred rule from these test results.",
        "",
        "Mean-logit probabilities are softmax of the mean raw logits. Majority vote "
        "uses pixel argmax counts; ties use the fixed C/PP/SP/CP order. Per-protein "
        "levels retain the median for every rule.",
        "",
        "| Aggregation | T1 balanced accuracy | Change (pp) | T2 RMSE (% w/w) | T3 macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.aggregation} | {row.t1_balanced_accuracy:.2%} | "
            f"{row.balanced_accuracy_change_pp:+.2f} | {row.t2_rmse:.3f} | {row.t3_macro_f1:.4f} |"
        )
    lines.extend(
        [
            "",
            "P1 metrics pool out-of-fold predictions within each repeat, then average "
            "repeats. Variant metrics.json files retain uncertainty intervals. "
            "A1–A4 and inner-only S1 sensitivity remain separate experiments.",
            "",
            AUDIT_CAVEAT,
            "",
        ]
    )
    run.write_text("ablation_report.md", "\n".join(lines))


def _training_run(path: Path) -> dict[str, Any]:
    snapshot = read_run_json(path, "config.json")
    if snapshot.pop("permutation_control", None) is not False or snapshot.get("model") != "psnet":
        raise ConfigError("Training ablation requires unpermuted PSNet runs")
    config = from_mapping(PSNetConfig, snapshot)
    splits = read_run_json(path, "splits.json")
    environment = read_run_json(path, "environment.json")
    rows = read_run_table(path, "predictions.csv")
    rows["code"] = rows.code.astype(str)
    expected = {(f["repeat"], f["fold"], c) for f in splits["folds"] for c in f["test"]}
    identities = {
        (r, f)
        for r in range(config.evaluation.p1.n_repeats)
        for f in range(config.evaluation.p1.n_splits)
    }
    if set(rows.protocol) != {"p1"} or any(f["protocol"] != "p1" for f in splits["folds"]):
        raise ConfigError("Training ablation requires P1 evaluations")
    if (
        len(splits["folds"]) != len(identities)
        or {(f["repeat"], f["fold"]) for f in splits["folds"]} != identities
    ):
        raise ConfigError("Training ablation requires every configured P1 fold")
    if (
        len(rows) != len(expected)
        or set(rows[["repeat", "fold", "code"]].itertuples(index=False, name=None)) != expected
    ):
        raise ConfigError("Training ablation prediction rows differ from saved folds")
    if (
        rows.duplicated(["repeat", "code"]).any()
        or not np.isfinite(rows[_VALUES].to_numpy(dtype=float)).all()
    ):
        raise ConfigError(
            "Training ablation predictions must be finite and unique within each repeat"
        )
    if any(
        not environment.get(key) for key in ("cache_digest", "catalog_digest", "selected_device")
    ):
        raise ConfigError("Training ablation run is missing data/device provenance")
    return {
        "path": path,
        "config": config,
        "splits": splits,
        "environment": environment,
        "rows": rows.sort_values(_KEYS).reset_index(drop=True),
    }


def _augmentation_pair(paths: Sequence[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(paths) != 2:  # noqa: PLR2004 - a reference/variant pair
        raise ConfigError("A2 requires exactly two runs: reference and no augmentation")
    runs = [_training_run(path) for path in paths]
    keyed = {run["config"].training.augment: run for run in runs}
    if set(keyed) != {True, False}:
        raise ConfigError("A2 requires one augmented reference and one unaugmented run")
    base, variant = keyed[True], keyed[False]
    bc, vc = base["config"], variant["config"]
    normalized = replace(
        vc,
        training=replace(vc.training, augment=True),
        evaluation=replace(vc.evaluation, protocols=bc.evaluation.protocols),
    )
    if normalized != bc:
        raise ConfigError("A2 may change only augmentation and the protocol allowlist")
    _validate_matched_training(base, variant, "A2")
    return base, variant


def _validate_matched_training(base: dict[str, Any], variant: dict[str, Any], label: str) -> None:
    if base["splits"] != variant["splits"]:
        raise ConfigError(f"{label} saved folds differ")
    if any(
        base["environment"][key] != variant["environment"][key]
        for key in ("cache_digest", "catalog_digest", "selected_device")
    ):
        raise ConfigError(f"{label} data or device differs")
    metadata = [*_KEYS, "cell", "day", "true_type", "true_level", "true_compliance", "n_instances"]
    if not np.array_equal(
        base["rows"][metadata].to_numpy(dtype=object),
        variant["rows"][metadata].to_numpy(dtype=object),
    ):
        raise ConfigError(f"{label} prediction metadata differs")
    for fold in base["splits"]["folds"]:
        key = f"p1-r{fold['repeat']}-f{fold['fold']}"
        a, b = [read_run_json(run["path"], f"fit_details/{key}.json") for run in (base, variant)]
        for detail in (a, b):
            if detail.get("fold") != fold or detail.get("statistics_codes") != fold["train"]:
                raise ConfigError(f"{key}: fitting provenance differs from saved folds")
        if any(
            a.get(name) != b.get(name) or name not in a
            for name in ("seed", "statistics_pixels", "validation_indices", "precision")
        ):
            raise ConfigError(f"{key}: {label} seeds, statistics or validation subsets differ")


def write_augmentation_report(paths: Sequence[Path], destination: Path) -> pd.DataFrame:
    """Write A2's matched P1 comparison, allowing only the augmentation switch to change.

    P1 scores pool folds within each repeat, then average repeats. Paired
    per-repeat changes are descriptive; they do not choose a new configuration.
    """
    base, variant = _augmentation_pair(paths)
    frames = {}
    for name, record in (("reference", base), ("a2_no_augmentation", variant)):
        frames[name] = pd.DataFrame(
            {
                int(repeat): compute_metrics(group)
                for repeat, group in record["rows"].groupby("repeat")
            }
        ).T
    summary = pd.DataFrame(
        [{"variant": name, **frame.mean().to_dict()} for name, frame in frames.items()]
    )
    delta = (
        frames["a2_no_augmentation"][list(HEADLINE_METRICS)]
        - frames["reference"][list(HEADLINE_METRICS)]
    )
    delta.index.name = "repeat"
    run = RunWriter(destination)
    run.write_csv("ablation_summary.csv", summary)
    run.write_csv("paired_repeat_changes.csv", delta.reset_index())
    run.write_json(
        "run_manifest.json", {"reference": str(base["path"]), "a2": str(variant["path"])}
    )
    for name, frame in frames.items():
        frame.index.name = "repeat"
        run.write_csv(f"{name}_repeat_metrics.csv", frame.reset_index())
    lines = [
        "# A2 no-augmentation ablation",
        "",
        "The runs use identical saved P1 folds, data, seeds, validation subsets and "
        "non-augmentation settings. A2 disables pixel binning, baseline tilt, band shift "
        "and Gaussian noise; balanced pixel sampling, preprocessing, dropout and "
        "label smoothing remain unchanged.",
        "",
        "| Variant | T1 balanced accuracy | T2 RMSE (% w/w) | T3 macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.variant} | {row.t1_balanced_accuracy:.2%} | "
            f"{row.t2_rmse:.3f} | {row.t3_macro_f1:.4f} |"
        )
    change = 100 * float(delta.t1_balanced_accuracy.mean())
    lines.extend(
        [
            "",
            f"A2 minus reference balanced accuracy: {change:+.2f} percentage points.",
            "",
            "Metrics pool held-out predictions within each P1 repeat, then average repeats. "
            "The paired-repeat CSV records changes; uncertainty intervals remain in the "
            "source runs. These are descriptive results and do not select a new default.",
            "",
            AUDIT_CAVEAT,
            "",
        ]
    )
    run.write_text("ablation_report.md", "\n".join(lines))
    run.mark_done()
    return summary


def write_channel_report(paths: Sequence[Path], destination: Path) -> pd.DataFrame:
    """Compare the primary two-channel P1 run with both predeclared A3 variants.

    Only the selected channel and protocol allowlist may differ. All three
    results are retained; test scores do not select a new default.
    """
    if len(paths) != 3:  # noqa: PLR2004 - primary, SNV-only and SG1-only
        raise ConfigError("A3 requires reference, SNV-only and SG1-only runs")
    records = [_training_run(path) for path in paths]
    keyed = {record["config"].preprocess.channels: record for record in records}
    if set(keyed) != {("snv", "sg1"), ("snv",), ("sg1",)}:
        raise ConfigError("A3 requires distinct two-channel, SNV-only and SG1-only runs")
    base = keyed[("snv", "sg1")]
    bc = base["config"]
    for channel in ("snv", "sg1"):
        variant = keyed[(channel,)]
        vc = variant["config"]
        normalized = replace(
            vc,
            preprocess=replace(vc.preprocess, channels=bc.preprocess.channels),
            evaluation=replace(vc.evaluation, protocols=bc.evaluation.protocols),
        )
        if normalized != bc:
            raise ConfigError("A3 may change only input channels and the protocol allowlist")
        _validate_matched_training(base, variant, "A3")
    ordered = {"reference": base, "snv_only": keyed[("snv",)], "sg1_only": keyed[("sg1",)]}
    frames = {
        name: pd.DataFrame(
            {int(r): compute_metrics(g) for r, g in record["rows"].groupby("repeat")}
        ).T
        for name, record in ordered.items()
    }
    summary = pd.DataFrame(
        [{"variant": name, **frame.mean().to_dict()} for name, frame in frames.items()]
    )
    baseline = float(frames["reference"].t1_balanced_accuracy.mean())
    summary["balanced_accuracy_change_pp"] = 100 * (summary.t1_balanced_accuracy - baseline)
    run = RunWriter(destination)
    run.write_csv("ablation_summary.csv", summary)
    run.write_json(
        "run_manifest.json", {name: str(record["path"]) for name, record in ordered.items()}
    )
    for name, frame in frames.items():
        frame.index.name = "repeat"
        run.write_csv(f"{name}_repeat_metrics.csv", frame.reset_index())
        if name != "reference":
            delta = frame[list(HEADLINE_METRICS)] - frames["reference"][list(HEADLINE_METRICS)]
            run.write_csv(f"{name}_paired_changes.csv", delta.reset_index())
    lines = [
        "# A3 input-channel ablation",
        "",
        "All runs share data, saved P1 folds, seeds, validation subsets and non-channel "
        "settings. SG1 is the first derivative of the SNV spectrum. The single-channel "
        "stem has 224 fewer weights; every other layer stays fixed.",
        "",
        "| Variant | T1 balanced accuracy | Change (pp) | T2 RMSE (% w/w) | T3 macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.variant} | {row.t1_balanced_accuracy:.2%} | "
            f"{row.balanced_accuracy_change_pp:+.2f} | {row.t2_rmse:.3f} | {row.t3_macro_f1:.4f} |"
        )
    lines.extend(
        [
            "",
            "P1 metrics pool held-out predictions within each repeat and average repeats. "
            "Paired changes are descriptive; uncertainty intervals remain in the source runs. "
            "These test results do not select a new default.",
            "",
            AUDIT_CAVEAT,
            "",
        ]
    )
    run.write_text("ablation_report.md", "\n".join(lines))
    run.mark_done()
    return summary
