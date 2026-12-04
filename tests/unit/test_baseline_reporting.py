from __future__ import annotations

import json

import pandas as pd
import pytest

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.baseline_reporting import write_baseline_review
from data_in_beef.utils.runs import RunWriter


def _runs(root, p2_accuracy, control_accuracy):
    paths = []
    for model, protocol in [(m, p) for m in ("b1", "b2", "rh") for p in ("p1", "p2", "p3")] + [
        ("e7", "p1")
    ]:
        run = RunWriter(root / f"{model}_{protocol}")
        metrics = {
            "t1_balanced_accuracy": control_accuracy if model == "e7" else 0.9,
            "t1_accuracy": p2_accuracy,
            "t2_rmse": 0.5,
            "t3_macro_f1": 0.8,
        }
        run.write_json("config.json", {"model": model, "permutation_control": model == "e7"})
        run.write_json(
            "metrics.json", {protocol: {"mean": metrics, "sd": {"t1_balanced_accuracy": 0.01}}}
        )
        run.write_json("splits.json", {"folds_digest": protocol})
        if protocol == "p3":
            table = pd.DataFrame(
                {
                    "code": ["10101", "20101", "30101", "40101"],
                    "day": ["day"] * 4,
                    "true_type": ["C", "PP", "SP", "CP"],
                    "pred_type": ["C", "PP", "SP", "CP"],
                    "true_level": [0, 1, 1, 1],
                    "pred_level": [0.0, 1.0, 1.0, 1.0],
                    "true_compliance": ["C", "<=3%", "<=3%", "<=3%"],
                    "pred_compliance": ["C", "<=3%", "<=3%", "<=3%"],
                    "cell": ["C-0", "PP-1", "SP-1", "CP-1"],
                }
            )
            for label in ("C", "PP", "SP", "CP"):
                table[f"p_{label}"] = (table.true_type == label).astype(float)
            for label in ("PP", "SP", "CP"):
                table[f"lvl_{label}"] = 1.0
            run.write_csv("predictions.csv", table)
        run.mark_done()
        paths.append(run.path)
    return paths


@pytest.mark.parametrize(
    ("accuracy", "control", "passed"), [(0.8, 0.18, True), (0.79, 0.33, False)]
)
def test_review_gates_and_p3_are_explicit(tmp_path, accuracy, control, passed):
    paths = _runs(tmp_path / "inputs", accuracy, control)
    destination = tmp_path / "review"
    result = write_baseline_review(paths, destination)
    assert result["baseline_gate_passed"] is passed
    assert result["permutation_gate_passed"] is passed
    assert (destination / "DONE").exists()
    assert "P3 balanced accuracy" in (destination / "baseline_report.md").read_text()
    table = pd.read_csv(destination / "p3_per_day.csv")
    assert len(table) == 3
    assert table.t1_accuracy.eq(1).all()
    assert json.loads((destination / "gates.json").read_text()) == result


def test_review_rejects_missing_incomplete_and_duplicate_runs(tmp_path):
    paths = _runs(tmp_path / "inputs", 0.9, 0.25)
    with pytest.raises(ConfigError, match="requires"):
        write_baseline_review(paths[:-1], tmp_path / "missing")
    with pytest.raises(ConfigError, match="duplicate"):
        write_baseline_review([*paths, paths[0]], tmp_path / "duplicate")
    with pytest.raises(ConfigError, match="incomplete"):
        write_baseline_review([tmp_path / "absent"], tmp_path / "incomplete")
    assert not list(tmp_path.glob("*/DONE"))
