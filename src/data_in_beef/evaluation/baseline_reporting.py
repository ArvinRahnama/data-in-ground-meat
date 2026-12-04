"""Build the M5 gate review from completed baseline run directories."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import compute_metrics
from data_in_beef.utils.runs import RunWriter, is_done

__all__ = ["write_baseline_review"]


def _read_runs(paths: Sequence[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    runs = {}
    for path in paths:
        if not is_done(path):
            raise ConfigError(f"incomplete run: {path}")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        splits = json.loads((path / "splits.json").read_text(encoding="utf-8"))
        protocol = next(iter(metrics))
        model = "e7" if config["permutation_control"] else config["model"]
        key = (model, protocol)
        if key in runs:
            raise ConfigError(f"duplicate model/protocol in review: {key}")
        runs[key] = {"path": path, "summary": metrics[protocol], "splits": splits}
    expected = {
        (model, protocol) for model in ("b1", "b2", "rh") for protocol in ("p1", "p2", "p3")
    }
    if set(runs) != expected | {("e7", "p1")}:
        raise ConfigError("review requires B1/B2/RH under P1/P2/P3 and one E7 P1 run")
    for protocol in ("p1", "p2", "p3"):
        digests = {runs[model, protocol]["splits"]["folds_digest"] for model in ("b1", "b2", "rh")}
        if len(digests) != 1:
            raise ConfigError(f"baseline splits differ under {protocol}")
    return runs


def write_baseline_review(paths: Sequence[Path], destination: Path) -> dict[str, Any]:
    """Write the M5 summary, per-day results and gate decisions from explicit run paths."""
    runs = _read_runs(paths)
    rows = []
    for model in ("b1", "b2", "rh"):
        p1, p2, p3 = (runs[model, protocol]["summary"] for protocol in ("p1", "p2", "p3"))
        rows.append(
            {
                "model": model.upper() + "+B3",
                "p1_balanced_accuracy": p1["mean"]["t1_balanced_accuracy"],
                "p1_sd": p1["sd"]["t1_balanced_accuracy"],
                "p2_accuracy": p2["mean"]["t1_accuracy"],
                "p3_balanced_accuracy": p3["mean"]["t1_balanced_accuracy"],
                "p1_level_rmse": p1["mean"]["t2_rmse"],
                "p1_compliance_macro_f1": p1["mean"]["t3_macro_f1"],
            }
        )
    table = pd.DataFrame(rows)
    e7 = float(runs["e7", "p1"]["summary"]["mean"]["t1_balanced_accuracy"])
    gate = {
        "baseline_gate_passed": bool(table.p2_accuracy.iloc[:2].max() >= 0.80),  # noqa: PLR2004 - preregistered gate
        "permutation_balanced_accuracy": e7,
        "permutation_gate_passed": 0.18 <= e7 <= 0.32,  # noqa: PLR2004 - 25% +/-7pp
    }
    run = RunWriter(destination)
    run.write_csv("baseline_summary.csv", table)
    run.write_json("gates.json", gate)
    run.write_json("run_manifest.json", [str(path) for path in paths])
    day_rows = []
    for model in ("b1", "b2", "rh"):
        predictions = pd.read_csv(
            runs[model, "p3"]["path"] / "predictions.csv", dtype={"code": str, "day": str}
        )
        for day, group in predictions.groupby("day"):
            day_rows.append({"model": model, "day": day, **compute_metrics(group)})
    run.write_csv("p3_per_day.csv", pd.DataFrame(day_rows))
    lines = [
        "# M5 baseline and permutation-control review",
        "",
        "All values below are computed from the completed runs listed in run_manifest.json.",
        "",
        "| Model | P1 balanced accuracy (mean +/- SD) | P2 accuracy | P3 balanced accuracy "
        "| P1 level RMSE (% w/w) | P1 T3 macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples():
        lines.append(
            f"| {row.model} | {row.p1_balanced_accuracy:.2%} +/- {row.p1_sd:.2%} | "
            f"{row.p2_accuracy:.2%} | {row.p3_balanced_accuracy:.2%} | "
            f"{row.p1_level_rmse:.3f} | {row.p1_compliance_macro_f1:.4f} |"
        )
    lines += [
        "",
        "P1 pools out-of-fold predictions within each of five repeats; P2 averages ten "
        "70:30 splits. P3 pools all eight held-out-day predictions, rather than averaging "
        "day-specific balanced accuracies over different class subsets. Per-day results "
        "are in p3_per_day.csv; run metrics.json files contain bootstrap intervals.",
        "",
        f"Baseline gate: **{'PASS' if gate['baseline_gate_passed'] else 'FAIL'}** "
        "(best B1/B2 P2 accuracy >= 80%).",
        f"E7 B1 balanced accuracy: **{e7:.2%}**; gate "
        f"**{'PASS' if gate['permutation_gate_passed'] else 'FAIL'}** (18–32%). "
        "This is the single seed-0 label permutation on P1 repeat 0.",
        "",
        "B3 level regressors accompany every classifier. RH compliance uses its binary "
        "nodes and can differ from thresholding B3 levels. B1 uses argmax of PLS scores "
        "and uncalibrated softmax probabilities, rather than the original toolbox's "
        "probability-of-membership rule. P3 level/compliance results partly involve "
        "extrapolation to levels absent from a protein's training days.",
        "",
        AUDIT_CAVEAT,
        "",
    ]
    run.write_text("baseline_report.md", "\n".join(lines))
    run.mark_done()
    return gate
