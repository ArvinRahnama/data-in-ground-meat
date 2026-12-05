"""Validate complete PSNet runs and write the M6 review with explicit P3 limitations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.utils.runs import RunWriter, read_run_json, read_run_table

__all__ = ["validate_psnet_artifacts", "write_psnet_review"]

_CHANCE_RANGE = (0.18, 0.32)


def validate_psnet_artifacts(path: Path) -> dict[str, int]:
    """Check fold identities, saved outputs, fitting provenance and best-epoch records."""
    splits = read_run_json(path, "splits.json")["folds"]
    rows = read_run_table(path, "predictions.csv")
    rows["code"] = rows.code.astype(str)
    logs = read_run_table(path, "training_log.csv")
    metrics = read_run_table(path, "fold_metrics.csv")
    expected = {(f["repeat"], f["fold"], c) for f in splits for c in f["test"]}
    actual = set(zip(rows["repeat"], rows["fold"], rows.code, strict=True))
    if actual != expected or len(rows) != len(expected):
        raise ConfigError("prediction rows do not match saved test folds exactly")
    identities = {(f["repeat"], f["fold"]) for f in splits}
    if set(zip(metrics["repeat"], metrics["fold"], strict=True)) != identities or len(
        metrics
    ) != len(splits):
        raise ConfigError("fold metrics do not match saved folds")
    if set(zip(logs["repeat"], logs["fold"], strict=True)) != identities:
        raise ConfigError("training logs do not match saved folds")
    for fold in splits:
        _validate_fold(path, fold, rows, logs)
    models = {f"r{f['repeat']}_f{f['fold']}.pt" for f in splits}
    instances = {f"r{r}_{code}.npz" for r, _, code in expected}
    if {p.name for p in (path / "models").glob("*.pt")} != models:
        raise ConfigError("missing or unexpected model checkpoints")
    if {p.name for p in (path / "instance_outputs").glob("*.npz")} != instances:
        raise ConfigError("missing or unexpected instance output files")
    return {"folds": len(splits), "predictions": len(rows), "instance_files": len(instances)}


def _validate_fold(
    path: Path, fold: dict[str, Any], rows: pd.DataFrame, logs: pd.DataFrame
) -> None:
    repeat, index = fold["repeat"], fold["fold"]
    key = f"{fold['protocol']}-r{repeat}-f{index}"
    detail = read_run_json(path, f"fit_details/{key}.json")
    if detail["fold"] != fold or detail["statistics_codes"] != fold["train"]:
        raise ConfigError(f"{key}: fitting provenance differs from saved folds")
    if set(detail["validation_indices"]) != set(fold["val"]):
        raise ConfigError(f"{key}: validation subset provenance is incomplete")
    epochs = logs[(logs["repeat"] == repeat) & (logs["fold"] == index)]
    best = epochs.loc[epochs.val_loss.idxmin()]
    if int(best.epoch) != detail["best_epoch"] or not np.isclose(
        best.val_loss, detail["best_val_loss"]
    ):
        raise ConfigError(f"{key}: best epoch differs from the training log")
    selected = rows[(rows["repeat"] == repeat) & (rows["fold"] == index)]
    for row in selected.itertuples():
        with np.load(path / "instance_outputs" / f"r{repeat}_{row.code}.npz") as output:
            if (
                output["type_proba"].shape != (row.n_instances, 4)
                or output["level_by_protein"].shape != (row.n_instances, 3)
                or output["fold"].tolist() != [index]
            ):
                raise ConfigError(f"{key}: invalid instance outputs for {row.code}")
            if (
                not np.isfinite(output["type_proba"]).all()
                or not np.isfinite(output["level_by_protein"]).all()
            ):
                raise ConfigError(f"{key}: non-finite instance outputs for {row.code}")


def _runs(paths: Sequence[Path], model: str) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for path in paths:
        config = read_run_json(path, "config.json")
        if config["model"] != model:
            raise ConfigError(f"expected {model} run: {path}")
        metrics = read_run_json(path, "metrics.json")
        protocol = next(iter(metrics))
        key = "e7" if config["permutation_control"] else protocol
        if key in runs:
            raise ConfigError(f"duplicate {key} run")
        runs[key] = {
            "path": path,
            "config": config,
            "metrics": metrics[protocol],
            "splits": read_run_json(path, "splits.json"),
            "environment": read_run_json(path, "environment.json"),
        }
    return runs


def write_psnet_review(
    paths: Sequence[Path], baseline_paths: Sequence[Path], destination: Path
) -> dict[str, Any]:
    """Write M6 metrics, timing and control checks from PSNet and matched B1 runs.

    Requires PSNet P1/P2/E7 and B1 P1/P2/P3. Baseline P3 is included as context;
    PSNet P3 remains pending M7, so this review makes no superiority claim.
    """
    psnet, baseline = _runs(paths, "psnet"), _runs(baseline_paths, "b1")
    if set(psnet) != {"p1", "p2", "e7"} or set(baseline) != {"p1", "p2", "p3"}:
        raise ConfigError("review requires PSNet P1/P2/E7 and B1 P1/P2/P3")
    for protocol in ("p1", "p2"):
        if (
            psnet[protocol]["splits"]["folds_digest"]
            != baseline[protocol]["splits"]["folds_digest"]
        ):
            raise ConfigError(f"{protocol}: PSNet and baseline folds differ")
        if (
            psnet[protocol]["environment"]["cache_digest"]
            != baseline[protocol]["environment"]["cache_digest"]
        ):
            raise ConfigError(f"{protocol}: PSNet and baseline data differ")
    first_repeat = [f for f in psnet["p1"]["splits"]["folds"] if f["repeat"] == 0]
    if first_repeat != psnet["e7"]["splits"]["folds"]:
        raise ConfigError("E7 must use exactly P1 repeat 0")
    configurations = {
        json.dumps(
            {k: v for k, v in run["config"].items() if k != "permutation_control"}, sort_keys=True
        )
        for run in psnet.values()
    }
    if len(configurations) != 1:
        raise ConfigError("PSNet configurations differ between control and evaluation")
    artifacts = {key: validate_psnet_artifacts(run["path"]) for key, run in psnet.items()}
    e7 = psnet["e7"]["metrics"]["mean"]["t1_balanced_accuracy"]
    gates = {
        "permutation_balanced_accuracy": e7,
        "permutation_gate_passed": _CHANCE_RANGE[0] <= e7 <= _CHANCE_RANGE[1],
        "artifacts": artifacts,
        "psnet_p3": "pending M7",
    }
    rows = []
    for name, runs in (("PSNet", psnet), ("B1+B3", baseline)):
        for protocol, record in runs.items():
            if protocol == "e7":
                continue
            table = read_run_table(record["path"], "fold_metrics.csv")
            mean = record["metrics"]["mean"]
            rows.append(
                {
                    "model": name,
                    "protocol": protocol,
                    "balanced_accuracy": mean["t1_balanced_accuracy"],
                    "accuracy": mean["t1_accuracy"],
                    "level_rmse": mean["t2_rmse"],
                    "compliance_macro_f1": mean["t3_macro_f1"],
                    "fit_seconds_mean": float(table.fit_seconds.mean()),
                    "fit_seconds_max": float(table.fit_seconds.max()),
                    "fit_seconds_total": float(table.fit_seconds.sum()),
                }
            )
    summary = pd.DataFrame(rows)
    run = RunWriter(destination)
    run.write_csv("psnet_summary.csv", summary)
    run.write_json("gates.json", gates)
    run.write_json(
        "run_manifest.json",
        {"psnet": [str(p) for p in paths], "baselines": [str(p) for p in baseline_paths]},
    )
    lines = [
        "# M6 PSNet review",
        "",
        "All values come from the completed runs in run_manifest.json.",
        "",
        "| Model | Protocol | Balanced accuracy | Accuracy | Level RMSE (% w/w) | T3 macro-F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        lines.append(
            f"| {row.model} | {str(row.protocol).upper()} | {row.balanced_accuracy:.2%} | "
            f"{row.accuracy:.2%} | {row.level_rmse:.3f} | {row.compliance_macro_f1:.4f} |"
        )
    lines.extend(
        [
            "",
            f"E7 balanced accuracy: {e7:.2%}; chance-control gate "
            f"{'PASS' if gates['permutation_gate_passed'] else 'FAIL'} (18–32%).",
            "",
            "P1 pools out-of-fold predictions within each repeat, then averages repeats. "
            "P2 averages held-out split results. Run metrics.json files contain "
            "uncertainty intervals.",
            "",
            "PSNet P3 is pending M7. The completed baseline P3 result shows the day-confound "
            "limitation; P1/P2 results alone do not establish robustness or superiority.",
            "",
            AUDIT_CAVEAT,
            "",
        ]
    )
    run.write_text("psnet_report.md", "\n".join(lines))
    run.mark_done()
    return gates
