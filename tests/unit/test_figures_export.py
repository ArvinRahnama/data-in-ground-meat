from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_in_beef.evaluation.export import export_outputs
from data_in_beef.evaluation.figures import comparison_figures, metrics_table, run_figures
from data_in_beef.experiments.outputs import list_runs, plot_runs

_LEVELS = {"C": [0], "PP": [1, 2, 3, 4, 5, 6], "SP": [1, 2, 3, 4, 5, 6], "CP": [1, 2, 3, 4, 5, 6]}


def _predictions(protocol: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(2):
        for protein, levels in _LEVELS.items():
            for level in levels:
                for replicate in range(2):
                    correct = rng.random() < 0.8
                    predicted = protein if correct else rng.choice(["C", "PP", "SP", "CP"])
                    proba = np.full(4, 0.1)
                    proba[["C", "PP", "SP", "CP"].index(predicted)] = 0.7
                    estimate = 0.0 if predicted == "C" else float(level + rng.normal(0, 0.5))

                    def compliance(kind: str, value: float) -> str:
                        return "C" if kind == "C" else "<=3%" if value <= 3 else ">3%"

                    day = f"d{level % 3}" if protocol == "p3" else "d0"
                    rows.append(
                        {
                            "protocol": protocol,
                            "repeat": repeat,
                            "fold": 0,
                            "code": f"{protein}{level}{replicate}{repeat}",
                            "cell": f"{protein}-{level}",
                            "day": day,
                            "true_type": protein,
                            "true_level": level,
                            "true_compliance": compliance(protein, level),
                            "pred_type": predicted,
                            "p_C": proba[0],
                            "p_PP": proba[1],
                            "p_SP": proba[2],
                            "p_CP": proba[3],
                            "lvl_PP": estimate,
                            "lvl_SP": estimate,
                            "lvl_CP": estimate,
                            "pred_level": estimate,
                            "pred_compliance": compliance(predicted, estimate),
                            "n_instances": 5,
                        }
                    )
    return pd.DataFrame(rows)


def _run(root: Path, name: str, protocol: str, *, seed: int = 0, trained: bool = True) -> Path:
    run = root / name
    run.mkdir(parents=True)
    _predictions(protocol, seed).to_csv(run / "predictions.csv", index=False)
    mean = {
        "t1_accuracy": 0.8,
        "t1_balanced_accuracy": 0.8 - 0.1 * seed,
        "t2_rmse": 0.9,
        "t3_macro_f1": 0.7,
        **{f"t0_sensitivity_{level}": 0.5 + 0.08 * level for level in range(1, 7)},
    }
    metrics = {protocol: {"mean": mean, "sd": dict.fromkeys(mean, 0.02)}}
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run / "config.json").write_text(json.dumps({"model": "psnet"}), encoding="utf-8")
    if trained:
        log = pd.DataFrame(
            {
                "epoch": [1, 2, 3, 1, 2, 3],
                "train_loss": [2.0, 1.5, 1.2, 2.1, 1.4, 1.1],
                "val_loss": [2.1, 1.7, 1.6, 2.0, 1.8, 1.7],
                "protocol": protocol,
                "repeat": 0,
                "fold": [0, 0, 0, 1, 1, 1],
            }
        )
        log.to_csv(run / "training_log.csv", index=False)
    (run / "DONE").write_text("now", encoding="utf-8")
    return run


@pytest.fixture
def runs(tmp_path: Path) -> dict[str, dict[str, Path]]:
    return {
        model: {
            p: _run(tmp_path / "runs", f"{model}_{p}", p, seed=i, trained=model == "psnet_hsi")
            for p in ("p1", "p2", "p3")
        }
        for i, model in enumerate(("psnet_hsi", "b1_hsi"))
    }


def test_run_figures_cover_every_saved_file(runs, tmp_path):
    written = run_figures(runs["psnet_hsi"]["p3"], tmp_path / "out")
    names = {p.name for p in written}
    assert names == {
        "confusion_type.png",
        "confusion_compliance.png",
        "levels.png",
        "cells.png",
        "per_day.png",
        "training.png",
    }
    assert all(p.stat().st_size > 1000 for p in written)
    p1 = {p.name for p in run_figures(runs["b1_hsi"]["p1"], tmp_path / "b1")}
    assert "per_day.png" not in p1
    assert "training.png" not in p1


def test_run_figures_skip_runs_without_predictions(tmp_path):
    (tmp_path / "empty").mkdir()
    assert run_figures(tmp_path / "empty", tmp_path / "out") == []


def test_comparison_figures_from_metrics(runs, tmp_path):
    table = metrics_table(
        runs, ("t1_balanced_accuracy", "t2_rmse", "t3_macro_f1", "t0_sensitivity_1")
    )
    assert len(table) == 6
    b1 = table.loc[table.model == "b1_hsi", "t1_balanced_accuracy_mean"]
    assert b1.iloc[0] == pytest.approx(0.7)
    ablations = pd.DataFrame({"ablation": ["primary", "A1"], "t1_balanced_accuracy": [0.8, 0.5]})
    sensitivity = pd.DataFrame(
        {"setting": ["default", "lr=0.001"], "mean": [0.8, 0.9], "std": [0.1, 0.1]}
    )
    written = comparison_figures(
        table, tmp_path / "cmp", ablations=ablations, sensitivity=sensitivity
    )
    assert {p.name for p in written} == {
        "t1_balanced_accuracy.png",
        "t3_macro_f1.png",
        "t2_rmse.png",
        "detection_by_level.png",
        "ablations.png",
        "sensitivity_s1.png",
    }


def test_export_collects_figures_tables_and_index(runs, tmp_path):
    incomplete = tmp_path / "runs" / "unfinished"
    incomplete.mkdir()
    manifest = {
        "models": {
            **{m: {p: str(r) for p, r in protocols.items()} for m, protocols in runs.items()},
            "rh_hsi": {"p1": str(incomplete)},
        },
        "ablations": {"A1": str(runs["b1_hsi"]["p1"])},
    }
    first = export_outputs(manifest, tmp_path / "outputs", name="test")
    second = export_outputs(manifest, tmp_path / "outputs", name="test")
    assert first != second
    readme = (first / "README.md").read_text(encoding="utf-8")
    assert "psnet_hsi" in readme
    assert "one animal" in readme
    assert (first / "tables" / "metrics_by_model.csv").is_file()
    assert (first / "tables" / "ablations.md").is_file()
    assert (first / "figures" / "comparison" / "t1_balanced_accuracy.png").is_file()
    assert (first / "figures" / "models" / "psnet_hsi" / "p3" / "per_day.png").is_file()
    assert (first / "figures" / "ablations" / "A1" / "p1" / "confusion_type.png").is_file()
    assert (first / "data" / "models" / "b1_hsi" / "p2" / "predictions.csv").is_file()
    assert not (first / "figures" / "models" / "rh_hsi").exists()
    assert json.loads((first / "manifest.json").read_text(encoding="utf-8"))["report"] is None
    index = (tmp_path / "outputs" / "README.md").read_text(encoding="utf-8")
    assert index.index(second.name) < index.index(first.name)


def test_output_entry_points_plot_and_list(runs, tmp_path):
    counts = plot_runs([runs["b1_hsi"]["p2"]], tmp_path / "plots")
    assert counts[runs["b1_hsi"]["p2"]] == 4
    (tmp_path / "runs" / "partial").mkdir()
    listed = list_runs(tmp_path / "runs", contains="hsi")
    assert len(listed) == 6
    assert listed[0].metrics["t1_balanced_accuracy"] == pytest.approx(0.7)
    assert len(list_runs(tmp_path / "runs", include_incomplete=True)) == 7
