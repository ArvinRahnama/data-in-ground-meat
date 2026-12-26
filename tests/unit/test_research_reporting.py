from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation import reporting
from data_in_beef.evaluation.metrics import compute_metrics
from data_in_beef.evaluation.research import (
    _encoded,
    _weighted_score,
    hypothesis_table,
    inner_balanced_accuracy,
    inner_log_loss,
    ladder_trigger,
    paired_bootstrap,
    paired_ttest,
    repeat_mean,
    target_table,
)
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.utils.runs import RunWriter


def predictions(protocol="p1", *, chance=False, confirmation=False):
    rows = []
    repeats = (
        range(5, 10)
        if confirmation and protocol == "p1"
        else range(10, 20)
        if confirmation
        else range(2)
        if protocol != "p3"
        else range(1)
    )
    for repeat in repeats:
        for i in range(16):
            if protocol == "p2" and i % 2 != repeat % 2:
                continue
            label = ("C", "PP", "SP", "CP")[i // 4]
            level = 0 if label == "C" else (1, 2, 4, 6)[i % 4]
            predicted = "C" if chance else label
            rows.append(
                {
                    "protocol": protocol,
                    "repeat": repeat,
                    "fold": 0 if protocol == "p2" else i % 2,
                    "code": str(10000 + i),
                    "cell": f"{label}-{level}",
                    "day": f"day{i % 2}",
                    "true_type": label,
                    "true_level": level,
                    "true_compliance": "C" if label == "C" else "<=3%" if level <= 3 else ">3%",
                    "pred_type": predicted,
                    "pred_level": 0 if predicted == "C" else min(6, level + 0.1),
                    "pred_compliance": "C" if predicted == "C" else "<=3%" if level <= 3 else ">3%",
                    "n_instances": 5,
                    **{f"p_{p}": 0.97 if p == predicted else 0.01 for p in ("C", "PP", "SP", "CP")},
                    **{f"lvl_{p}": level + 0.1 for p in ("PP", "SP", "CP")},
                }
            )
    return pd.DataFrame(rows)


def test_paired_statistics_and_vectorized_cluster_scores():
    table = predictions()
    codes = sorted(table.code.unique())
    for task, metric, key in [
        ("type", "ba", "t1_balanced_accuracy"),
        ("compliance", "f1", "t3_macro_f1"),
    ]:
        actual = _weighted_score(_encoded(table, codes, task), np.ones(len(codes)), metric)
        assert actual == pytest.approx(repeat_mean(table)[key])
    chance = predictions(chance=True)
    result = paired_ttest(table, chance, 0.02)
    assert result["difference"] == pytest.approx(0.75)
    assert result["p_greater"] == 0
    with pytest.raises(ConfigError, match="identical P1"):
        paired_ttest(table.iloc[:-1], chance)
    boot = paired_bootstrap({"first": table, "second": table}, n_boot=20)
    np.testing.assert_array_equal(boot["first_ba"], boot["second_ba"])
    changed = table.copy()
    changed.loc[0, "true_level"] = 9
    with pytest.raises(ConfigError, match="matching patty"):
        paired_bootstrap({"first": table, "second": changed}, n_boot=2)


def test_hypothesis_decisions_and_target_failures():
    good, bad = predictions(), predictions(chance=True)
    data = {
        "psnet": good,
        "b1": bad,
        "b2": bad,
        "rh": good,
        "micronir": bad,
        "fusion": good,
        "psnet_p3": predictions("p3"),
        "b1_p3": predictions("p3", chance=True),
        "b2_p3": predictions("p3", chance=True),
    }
    table, recommendation = hypothesis_table(data, n_boot=30)
    decisions = table.set_index("hypothesis").met
    assert all(decisions[h] for h in ("H1", "H2", "H3", "H4"))
    assert not decisions.H5
    assert "Recommend PSNet" in recommendation
    data["b1"] = good
    _, recommendation = hypothesis_table(data, n_boot=30)
    assert "Recommend B1" in recommendation
    targets = target_table(predictions("p2"), predictions("p2"))
    assert targets.met.all()
    trigger = ladder_trigger(bad, predictions("p2", chance=True), predictions("p2"), good, good)
    assert {"G1", "H1"} <= set(trigger["missed"])
    with pytest.raises(ConfigError, match="P2"):
        target_table(good, good)


def write_run(path, protocol, *, chance=False, confirmation=False, bad=False):
    table = predictions(protocol, chance=chance or bad, confirmation=confirmation)
    run = RunWriter(path)
    folds = []
    all_codes = {str(10000 + i) for i in range(16)}
    for (repeat, fold), part in table.groupby(["repeat", "fold"]):
        folds.append(
            {
                "protocol": protocol,
                "repeat": int(repeat),
                "fold": int(fold),
                "test": part.code.tolist(),
                "train": sorted(all_codes - set(part.code)),
                "val": [],
            }
        )
    run.write_json("splits.json", {"folds": folds})
    run.write_json("config.json", {"model": "psnet", "permutation_control": chance})
    run.write_json("environment.json", {"catalog_digest": "same", "cache_digest": "same"})
    run.write_csv("predictions.csv", table)
    run.write_json("metrics.json", summarize_predictions(table, n_boot=0))
    run.mark_done()
    return str(path)


@pytest.fixture
def report_manifest(tmp_path):
    protocols = {p: write_run(tmp_path / p, p) for p in ("p1", "p2", "p3")}
    weak = {p: write_run(tmp_path / ("weak-" + p), p, bad=True) for p in ("p1", "p2", "p3")}
    auxiliary = {}
    for kind in ("audit", "maps", "importance_b1", "importance_psnet", "sensitivity"):
        run = RunWriter(tmp_path / kind)
        name = (
            "figures/pca.png"
            if kind == "audit"
            else "cells/C-0.png"
            if kind == "maps"
            else "importance.png"
        )
        Image.new("RGB", (10, 10), "white").save(run.file(name))
        run.write_csv(
            "summary.csv",
            pd.DataFrame({"setting": ["default"], "mean": [1.0], "std": [0.0], "count": [5]}),
        )
        run.mark_done()
        auxiliary[kind] = str(run.path)
    control = write_run(tmp_path / "control", "p1", chance=True)
    return {
        "models": {
            name: dict(weak if name in ("b1_hsi", "b2_hsi") else protocols)
            for name in reporting._REQUIRED_MODELS
        },
        "ablations": dict.fromkeys(reporting._REQUIRED_ABLATIONS, protocols["p1"]),
        "controls": {"b1": control, "psnet": control},
        "auxiliary": auxiliary,
    }


def test_full_report_tables_figures_and_immutable_outputs(report_manifest, tmp_path):
    destination = tmp_path / "report"
    reporting.write_full_report(report_manifest, destination, n_boot=20)
    assert (destination / "DONE").exists()
    assert (destination / "figures/confusion.png").stat().st_size > 1000
    for prefix in "ABCDEFG":
        assert list((destination / "tables").glob(prefix + "_*.csv"))
    assert "one animal" in (destination / "README.md").read_text()
    assert json.loads((destination / "source_hashes.json").read_text())
    with pytest.raises(FileExistsError):
        reporting.write_full_report(report_manifest, destination, n_boot=2)


def test_report_adds_the_combined_model_as_exploratory_evidence(report_manifest, tmp_path):
    models = report_manifest["models"]
    models["psnet19_hsi"] = models["combined_hsi"] = models["rh_hsi"]
    with pytest.raises(ConfigError, match="E7 controls"):
        reporting.write_full_report(report_manifest, tmp_path / "bad", n_boot=20)
    control = report_manifest["controls"]["b1"]
    report_manifest["controls"] |= {"psnet19": control, "combined": control}
    reporting.write_full_report(report_manifest, tmp_path / "report", n_boot=20)
    table = pd.read_csv(tmp_path / "report/tables/I_level_classes.csv")
    assert table.model.tolist() == ["psnet_hsi", "b1_hsi", "psnet19_hsi", "combined_hsi"]
    assert np.isfinite(table.drop(columns="model").to_numpy()).all()
    text = (tmp_path / "report/README.md").read_text(encoding="utf-8")
    assert "Combined model (exploratory)" in text
    assert "I level classes" in text


def test_report_accepts_runs_saved_before_the_level_class_metrics(report_manifest, tmp_path):
    path = tmp_path / "p1"
    saved = json.loads((path / "metrics.json").read_text())
    mean = saved["p1"]["mean"]
    saved["p1"]["mean"] = {k: v for k, v in mean.items() if not k.startswith("t4_")}
    assert len(saved["p1"]["mean"]) < len(mean)
    (path / "metrics.json").write_text(json.dumps(saved))
    table = reporting.read_predictions(path)
    assert "t4_balanced_accuracy" in reporting._summary(path, table)["mean"]
    del saved["p1"]["mean"]["t2_rmse"]
    (path / "metrics.json").write_text(json.dumps(saved))
    with pytest.raises(ConfigError, match="t2_rmse"):
        reporting._summary(path, table)


def test_report_rejects_missing_dependencies_and_bad_predictions(report_manifest, tmp_path):
    bad = copy.deepcopy(report_manifest)
    bad["models"].pop("b1_hsi")
    with pytest.raises(ConfigError, match="every primary"):
        reporting.write_full_report(bad, tmp_path / "bad")
    bad = copy.deepcopy(report_manifest)
    bad["auxiliary"].pop("maps")
    with pytest.raises(ConfigError, match="interpretation"):
        reporting.write_full_report(bad, tmp_path / "bad")
    path = tmp_path / "p1"
    table = pd.read_csv(path / "predictions.csv")
    table.loc[0, "p_C"] = -1
    table.to_csv(path / "predictions.csv", index=False)
    with pytest.raises(ConfigError, match="normalized"):
        reporting.read_predictions(path)


def test_exhausted_ladder_reports_every_rung_without_confirmation(report_manifest, tmp_path):
    report_manifest["auxiliary"]["attention_maps"] = report_manifest["auxiliary"]["maps"]
    base = report_manifest["models"]["b1_hsi"]
    report_manifest["models"]["psnet_hsi"] = base
    setup = {"base": None, "binned": False, "attention": False, "stack": False}
    report_manifest["ladder"] = [
        {
            "rung": f"R{i}",
            "hsi": base,
            "micronir": base,
            "setup": {"hsi": setup, "micronir": setup},
            "best_after": {"hsi": "R1", "micronir": "R1"},
        }
        for i in range(1, 5)
    ]
    # Claiming success for a configuration that still misses targets is rejected.
    report_manifest["ladder_outcome"] = "met"
    report_manifest["selected_rung"] = "R4"
    with pytest.raises(ConfigError, match="first successful rung"):
        reporting.write_full_report(report_manifest, tmp_path / "invalid", n_boot=20)
    report_manifest["ladder_outcome"] = "exhausted"
    report_manifest["selected_rung"] = None
    report_manifest["final_models"] = {"hsi": base["p1"], "micronir": base["p1"]}
    reporting.write_full_report(report_manifest, tmp_path / "report", n_boot=20)
    ladder = pd.read_csv(tmp_path / "report/tables/H_ladder.csv")
    assert len(ladder) == 8
    assert {"base", "binned", "attention", "stack", "best_after"} <= set(ladder.columns)
    assert not (tmp_path / "report/tables/A_confirmation_headline.csv").exists()
    readme = (tmp_path / "report/README.md").read_text()
    assert "exhausted" in readme
    # Without a selected configuration, the README points at the primary final models.
    assert "no selected bundle was fitted" in readme
    assert "bundle.json" not in readme
    assert "<final-run>/model.pt" in readme


def test_inner_validation_scores_average_over_folds():
    validation = predictions("p1")
    accuracy = inner_balanced_accuracy(validation)
    assert 0.0 <= accuracy <= 1.0
    folds = validation.groupby(["repeat", "fold"])
    expected = np.mean([compute_metrics(part)["t1_balanced_accuracy"] for _, part in folds])
    assert accuracy == pytest.approx(expected)
    assert inner_log_loss(validation) > 0


def test_targets_separate_aims_from_ladder_triggers():
    table = target_table(predictions("p2"), predictions("p2"))
    assert set(table.loc[table.role == "aim", "target"]) == {"G7"}
    targets = set(table.loc[table.role == "target", "target"])
    assert targets == {f"G{i}" for i in (1, 2, 3, 4, 5, 6, 8)}
