from __future__ import annotations

import json

import pandas as pd
import pytest

from data_in_beef.cli import EXIT_FAILURE, main
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.robustness_reporting import write_robustness_report
from data_in_beef.utils.runs import RunWriter


@pytest.fixture
def runs(tmp_path):
    paths = []
    # Unequal day supports and class composition: mean day BA=.75, pooled BA=.625.
    types = ["C", "C", "PP", "SP", "CP"]
    codes = ["10101", "10102", "20101", "30101", "40101"]
    for model in ("psnet", "b1", "b2", "rh"):
        for protocol in ("p1", "p3"):
            path = tmp_path / f"{model}_{protocol}"
            paths.append(path)
            writer = RunWriter(path)
            writer.write_json(
                "config.json",
                {
                    "model": model,
                    "permutation_control": False,
                    "evaluation": {"protocols": [protocol]},
                },
            )
            writer.write_json(
                "environment.json",
                {
                    "cache_digest": "cache",
                    "catalog_digest": "catalog",
                    "source": "hsi_pixels" if model == "psnet" else "hsi_mean",
                },
            )
            records, folds = [], []
            repeats = range(2) if protocol == "p1" else range(1)
            for repeat in repeats:
                for fold, test in enumerate((codes[:1], codes[1:])):
                    folds.append(
                        {
                            "protocol": protocol,
                            "repeat": repeat,
                            "fold": fold,
                            "train": [c for c in codes if c not in test],
                            "val": [],
                            "test": test,
                        }
                    )
                for i, (code, label) in enumerate(zip(codes, types, strict=True)):
                    predicted = "SP" if protocol == "p3" and i in {1, 2} else label
                    # The second P1 repeat misses all four types: mean BA=.5.
                    if protocol == "p1" and repeat == 1:
                        predicted = "PP" if label == "C" else "C"
                    records.append(
                        {
                            "protocol": protocol,
                            "repeat": repeat,
                            "fold": int(i > 0),
                            "code": code,
                            "day": "A" if i == 0 else "B",
                            "cell": label,
                            "true_type": label,
                            "true_level": int(label != "C"),
                            "true_compliance": "C" if label == "C" else "<=3%",
                            "pred_type": predicted,
                            "pred_level": 1.0,
                            "pred_compliance": "C" if predicted == "C" else "<=3%",
                            "lvl_PP": 1.0,
                            "lvl_SP": 1.0,
                            "lvl_CP": 1.0,
                            **{
                                f"p_{t}": 0.7 if t == predicted else 0.1
                                for t in ("C", "PP", "SP", "CP")
                            },
                        }
                    )
            writer.write_json("splits.json", {"folds_digest": protocol, "folds": folds})
            writer.write_csv("predictions.csv", pd.DataFrame(records))
            writer.mark_done()
    return paths


def test_report_pools_days_and_averages_repeats(runs, tmp_path):
    destination = tmp_path / "report"
    summary = write_robustness_report(runs, destination)
    assert summary.p1_balanced_accuracy.tolist() == pytest.approx([0.5] * 4)
    assert summary.p3_balanced_accuracy.tolist() == pytest.approx([0.625] * 4)
    assert summary.drop_pp.tolist() == pytest.approx([-12.5] * 4)
    days = pd.read_csv(destination / "per_day.csv")
    psnet = days[days.model == "psnet"]
    assert psnet.t1_balanced_accuracy.tolist() == pytest.approx([1.0, 0.5])
    assert psnet.n_patties.tolist() == [1, 4]
    assert psnet.n_PP.tolist() == [0, 1]
    report = (destination / "robustness_report.md").read_text()
    assert "one animal" in report
    assert "descriptive comparisons" in report
    assert "N/A" in report  # the control-only day has no protein-level RMSE
    assert (destination / "DONE").exists()
    with pytest.raises(FileExistsError):
        write_robustness_report(runs, destination)


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "incomplete",
        "config",
        "permuted",
        "model",
        "cache",
        "catalog",
        "folds",
        "day_leak",
        "metadata",
        "probabilities",
        "nonfinite",
        "rows",
        "mixed_days",
        "unknown_type",
        "compliance",
        "source",
        "null",
        "protocol",
    ],
)
def test_report_rejects_unmatched_inputs(runs, tmp_path, problem):
    path = runs[1]
    if problem == "missing":
        runs = runs[:-1]
    elif problem == "duplicate":
        runs = [*runs, runs[0]]
    elif problem == "incomplete":
        (path / "DONE").unlink()
    elif problem in {
        "config",
        "permuted",
        "model",
        "cache",
        "catalog",
        "folds",
        "day_leak",
        "source",
    }:
        file, field, value = {
            "config": ("config.json", "training", {"lr": 0.1}),
            "source": ("environment.json", "source", "micronir"),
            "permuted": ("config.json", "permutation_control", True),
            "model": ("config.json", "model", "invalid"),
            "cache": ("environment.json", "cache_digest", "different"),
            "catalog": ("environment.json", "catalog_digest", None),
            "folds": ("splits.json", "folds_digest", "different"),
            "day_leak": ("splits.json", "unused", None),
        }[problem]
        target = path / file
        data = json.loads(target.read_text())
        if problem == "day_leak":
            data["folds"][0]["val"] = ["10101"]
        else:
            data[field] = value
        target.write_text(json.dumps(data))
    else:
        target = path / "predictions.csv"
        rows = pd.read_csv(target)
        if problem == "rows":
            rows = rows.iloc[:-1]
        else:
            column, value = {
                "metadata": ("true_level", 9),
                "probabilities": ("p_C", -0.1),
                "nonfinite": ("pred_level", float("inf")),
                "mixed_days": ("day", "A"),
                "unknown_type": ("pred_type", "XX"),
                "compliance": ("pred_compliance", "XX"),
                "null": ("pred_level", None),
                "protocol": ("protocol", "p2"),
            }[problem]
            rows.loc[1, column] = value
        rows.to_csv(target, index=False)
    with pytest.raises(ConfigError):
        write_robustness_report(runs, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_report_cli(runs, tmp_path, caplog):
    assert (
        main(["report", *map(str, runs), "--section", "robustness", "--out", str(tmp_path / "cli")])
        == 0
    )
    assert (tmp_path / "cli" / "DONE").exists()
    assert main(["report", str(runs[0]), "--section", "robustness"]) == EXIT_FAILURE
    assert main(["report", str(runs[0])]) == EXIT_FAILURE
    assert "--out is required" in caplog.text
    assert main(["report", "--out", str(tmp_path / "full")]) == EXIT_FAILURE
    assert "requires --manifest" in caplog.text


@pytest.mark.parametrize("problem", ["duplicate_patty", "missing_repeat_patty", "changing_truth"])
def test_report_rejects_inconsistent_repeats(runs, tmp_path, problem):
    path = runs[0]
    rows = pd.read_csv(path / "predictions.csv")
    splits = json.loads((path / "splits.json").read_text())
    if problem == "duplicate_patty":
        extra = rows.iloc[[0]].copy()
        extra["fold"] = 1
        rows = pd.concat([rows, extra], ignore_index=True)
        splits["folds"][1]["test"].append("10101")
    elif problem == "missing_repeat_patty":
        rows = rows.iloc[:-1]
        splits["folds"][-1]["test"].remove("40101")
    else:
        rows.loc[5, "true_level"] = 1
    rows.to_csv(path / "predictions.csv", index=False)
    (path / "splits.json").write_text(json.dumps(splits))
    with pytest.raises(ConfigError):
        write_robustness_report(runs, tmp_path / "invalid")
