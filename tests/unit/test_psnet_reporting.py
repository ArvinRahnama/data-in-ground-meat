from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.psnet_reporting import validate_psnet_artifacts, write_psnet_review
from data_in_beef.utils.runs import RunWriter


def _run(path, model, protocol, permutation=False):
    run = RunWriter(path)
    run.write_json("config.json", {"model": model, "permutation_control": permutation})
    fold = {
        "protocol": protocol,
        "repeat": 0,
        "fold": 0,
        "train": ["20101"],
        "val": ["30101"],
        "test": ["10101"],
    }
    run.write_json("splits.json", {"folds_digest": protocol, "folds": [fold]})
    run.write_json("environment.json", {"cache_digest": "cache"})
    run.write_json(
        "metrics.json",
        {
            protocol: {
                "mean": {
                    "t1_balanced_accuracy": 0.25 if permutation else 0.9,
                    "t1_accuracy": 0.9,
                    "t2_rmse": 0.7,
                    "t3_macro_f1": 0.8,
                }
            }
        },
    )
    run.write_csv(
        "predictions.csv",
        pd.DataFrame(
            {
                "repeat": [0],
                "fold": [0],
                "code": ["10101"],
                "n_instances": [2],
            }
        ),
    )
    run.write_csv(
        "fold_metrics.csv", pd.DataFrame({"repeat": [0], "fold": [0], "fit_seconds": [1.0]})
    )
    run.write_csv(
        "training_log.csv",
        pd.DataFrame(
            {
                "repeat": [0, 0],
                "fold": [0, 0],
                "epoch": [1, 2],
                "val_loss": [0.5, 0.6],
            }
        ),
    )
    run.write_json(
        f"fit_details/{protocol}-r0-f0.json",
        {
            "fold": fold,
            "statistics_codes": fold["train"],
            "validation_indices": {"30101": [0]},
            "best_epoch": 1,
            "best_val_loss": 0.5,
        },
    )
    run.write_text("models/r0_f0.pt", "checkpoint")
    np.savez_compressed(
        run.file("instance_outputs/r0_10101.npz"),
        type_proba=np.full((2, 4), 0.25, dtype=np.float16),
        level_by_protein=np.zeros((2, 3), dtype=np.float16),
        fold=[0],
    )
    run.mark_done()
    return path


@pytest.fixture
def runs(tmp_path):
    psnet = [
        _run(tmp_path / "p1", "psnet", "p1"),
        _run(tmp_path / "p2", "psnet", "p2"),
        _run(tmp_path / "e7", "psnet", "p1", True),
    ]
    baseline = [_run(tmp_path / f"b1_{p}", "b1", p) for p in ("p1", "p2", "p3")]
    return psnet, baseline


def test_review_has_p3_limitation_and_artifact_counts(runs, tmp_path):
    psnet, baseline = runs
    gate = write_psnet_review(psnet, baseline, tmp_path / "review")
    assert gate["permutation_gate_passed"]
    assert gate["artifacts"]["p1"] == {"folds": 1, "predictions": 1, "instance_files": 1}
    assert (tmp_path / "review" / "DONE").exists()
    text = (tmp_path / "review" / "psnet_report.md").read_text()
    assert "PSNet P3 is pending M7" in text
    assert "one animal" in text
    assert "P3" in text
    assert len(pd.read_csv(tmp_path / "review" / "psnet_summary.csv")) == 5


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "model", "folds", "data", "e7", "config"]
)
def test_reject_incomparable_reviews(runs, tmp_path, problem):
    psnet, baseline = runs
    if problem == "missing":
        psnet = psnet[:-1]
    elif problem == "duplicate":
        psnet = [*psnet, psnet[0]]
    else:
        file, field, value = {
            "model": ("config.json", "model", "b2"),
            "folds": ("splits.json", "folds_digest", "different"),
            "data": ("environment.json", "cache_digest", "different"),
            "e7": ("splits.json", "folds", []),
            "config": ("config.json", "extra_setting", True),
        }[problem]
        path = (psnet[2] if problem == "e7" else psnet[0]) / file
        content = json.loads(path.read_text())
        content[field] = value
        path.write_text(json.dumps(content))
    with pytest.raises(ConfigError):
        write_psnet_review(psnet, baseline, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    "problem",
    [
        "predictions",
        "metrics",
        "logs",
        "provenance",
        "validation",
        "best",
        "models",
        "instances",
        "shape",
        "nonfinite",
    ],
)
def test_reject_incomplete_or_inconsistent_artifacts(runs, problem):
    path = runs[0][0]
    if problem in {"predictions", "metrics", "logs"}:
        file = {
            "predictions": "predictions.csv",
            "metrics": "fold_metrics.csv",
            "logs": "training_log.csv",
        }[problem]
        table = pd.read_csv(path / file)
        table["fold"] = 99
        table.to_csv(path / file, index=False)
    elif problem in {"provenance", "validation", "best"}:
        file = path / "fit_details" / "p1-r0-f0.json"
        content = json.loads(file.read_text())
        key, value = {
            "provenance": ("statistics_codes", ["10101"]),
            "validation": ("validation_indices", {}),
            "best": ("best_epoch", 2),
        }[problem]
        content[key] = value
        file.write_text(json.dumps(content))
    elif problem in {"models", "instances"}:
        (path / problem.replace("instances", "instance_outputs") / "extra.pt").write_text("extra")
        if problem == "instances":
            (path / "instance_outputs" / "extra.npz").write_text("extra")
    else:
        probabilities = np.full((2, 4), 0.25, dtype=np.float16)
        if problem == "shape":
            probabilities = probabilities[:1]
        else:
            probabilities[0, 0] = np.nan
        np.savez_compressed(
            path / "instance_outputs" / "r0_10101.npz",
            type_proba=probabilities,
            level_by_protein=np.zeros((2, 3), dtype=np.float16),
            fold=[0],
        )
    with pytest.raises(ConfigError):
        validate_psnet_artifacts(path)
