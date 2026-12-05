from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import pytest

from data_in_beef.cli import main
from data_in_beef.config import (
    EvaluationConfig,
    P1Config,
    PSNetConfig,
    TrainingConfig,
    from_mapping,
    read_yaml,
)
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.ablation_reporting import write_augmentation_report
from data_in_beef.utils.runs import RunWriter


@pytest.fixture
def pair(tmp_path):
    paths = []
    labels = ["C", "PP", "SP", "CP"]
    codes = ["10101", "20101", "30101", "40101"]
    for augment in (True, False):
        path = tmp_path / str(augment)
        paths.append(path)
        run = RunWriter(path)
        config = PSNetConfig(
            training=TrainingConfig(augment=augment), evaluation=EvaluationConfig(p1=P1Config(2, 2))
        )
        run.write_json("config.json", {**asdict(config), "permutation_control": False})
        run.write_json(
            "environment.json",
            {"cache_digest": "cache", "catalog_digest": "catalog", "selected_device": "cpu"},
        )
        folds, rows = [], []
        for repeat in range(2):
            for fold in range(2):
                tests = codes[fold * 2 : fold * 2 + 2]
                spec = {
                    "protocol": "p1",
                    "repeat": repeat,
                    "fold": fold,
                    "train": [c for c in codes if c not in tests],
                    "val": [],
                    "test": tests,
                }
                folds.append(spec)
                run.write_json(
                    f"fit_details/p1-r{repeat}-f{fold}.json",
                    {
                        "fold": spec,
                        "statistics_codes": spec["train"],
                        "statistics_pixels": 6,
                        "seed": 1000 * repeat + fold,
                        "validation_indices": {},
                        "precision": "fp32",
                    },
                )
                for code in tests:
                    label = labels[codes.index(code)]
                    pred = "C" if label == "PP" and not augment else label
                    rows.append(
                        {
                            "protocol": "p1",
                            "repeat": repeat,
                            "fold": fold,
                            "code": code,
                            "day": "day_a",
                            "cell": label,
                            "true_type": label,
                            "true_level": int(label != "C"),
                            "true_compliance": "C" if label == "C" else "<=3%",
                            "pred_type": pred,
                            "pred_level": float(pred != "C"),
                            "pred_compliance": "C" if pred == "C" else "<=3%",
                            "n_instances": 3,
                            "lvl_PP": 1.0,
                            "lvl_SP": 1.0,
                            "lvl_CP": 1.0,
                            **{f"p_{t}": 0.7 if t == pred else 0.1 for t in labels},
                        }
                    )
        run.write_json("splits.json", {"folds_digest": "folds", "folds": folds})
        run.write_csv("predictions.csv", pd.DataFrame(rows))
        run.mark_done()
    return paths


def test_a2_preset_changes_only_augmentation_and_allowlist():
    base = from_mapping(PSNetConfig, read_yaml(Path("configs/psnet_hsi.yaml")))
    a2 = from_mapping(PSNetConfig, read_yaml(Path("configs/ablations/a2_no_augmentation.yaml")))
    assert not a2.training.augment
    assert a2.evaluation.protocols == ("p1",)
    assert (
        replace(a2, training=replace(a2.training, augment=True), evaluation=base.evaluation) == base
    )


def test_report_matches_repeats_and_includes_limitations(pair, tmp_path):
    dest = tmp_path / "report"
    summary = write_augmentation_report(pair[::-1], dest)
    assert summary.t1_balanced_accuracy.tolist() == pytest.approx([1.0, 0.75])
    delta = pd.read_csv(dest / "paired_repeat_changes.csv")
    assert delta["repeat"].tolist() == [0, 1]
    assert delta.t1_balanced_accuracy.tolist() == pytest.approx([-0.25, -0.25])
    report = (dest / "ablation_report.md").read_text()
    assert "-25.00 percentage points" in report
    assert "one animal" in report
    assert (dest / "DONE").exists()
    assert (
        main(
            ["report", *map(str, pair), "--section", "augmentation", "--out", str(tmp_path / "cli")]
        )
        == 0
    )
    with pytest.raises(FileExistsError):
        write_augmentation_report(pair, dest)


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "same",
        "incomplete",
        "config",
        "permutation",
        "data",
        "device",
        "folds",
        "partial",
        "rows",
        "metadata",
        "nonfinite",
        "protocol",
        "provenance",
        "seed",
        "validation",
    ],
)
def test_reject_unmatched_a2_runs(pair, tmp_path, problem):
    path = pair[1]
    if problem == "missing":
        pair = pair[:1]
    elif problem == "same":
        pair = [pair[0], pair[0]]
    elif problem == "incomplete":
        (path / "DONE").unlink()
    elif problem in {"rows", "metadata", "nonfinite", "protocol"}:
        target = path / "predictions.csv"
        table = pd.read_csv(target)
        if problem == "rows":
            table = table.iloc[:-1]
        else:
            key, value = {
                "metadata": ("n_instances", 4),
                "nonfinite": ("lvl_PP", float("inf")),
                "protocol": ("protocol", "p2"),
            }[problem]
            table.loc[0, key] = value
        table.to_csv(target, index=False)
    else:
        name, key, value = {
            "config": ("config.json", "n_boot", 10),
            "permutation": ("config.json", "permutation_control", True),
            "data": ("environment.json", "cache_digest", "different"),
            "device": ("environment.json", "selected_device", None),
            "folds": ("splits.json", "folds_digest", "different"),
            "partial": ("splits.json", "folds", []),
            "provenance": ("fit_details/p1-r0-f0.json", "statistics_codes", []),
            "seed": ("fit_details/p1-r0-f0.json", "seed", 99),
            "validation": ("fit_details/p1-r0-f0.json", "validation_indices", {"10101": [1]}),
        }[problem]
        target = path / name
        content = json.loads(target.read_text())
        content[key] = value
        target.write_text(json.dumps(content))
    with pytest.raises(ConfigError):
        write_augmentation_report(pair, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
