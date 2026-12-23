"""Combined model (ADR-0019): type of one run, level classes of another, chosen on validation."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from data_in_beef.cli import main
from data_in_beef.config import load_paths
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.figures import run_figures
from data_in_beef.experiments.combine import (
    LEVEL_WIDTHS,
    combine_tables,
    run_combination,
    select_level_run,
    select_level_width,
)
from data_in_beef.models.base import LEVEL_PROBA_COLUMNS
from tests.integration.test_level_class_model import _classes
from tests.integration.test_psnet import _cli_run, _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


@pytest.fixture(scope="module")
def runs(psnet_data, tmp_path_factory):
    """Return paths, one regression run and level-class runs with weights 0 and 1."""
    root = tmp_path_factory.mktemp("combine")
    type_run, _ = _cli_run(psnet_data, root)
    found = []
    for weight in (0.0, 1.0):
        config = _classes(psnet_data[2])
        config = dataclasses.replace(
            config, training=dataclasses.replace(config.training, level_distance_weight=weight)
        )
        settings = root / f"d{weight:g}.yaml"
        settings.write_text(yaml.safe_dump(dataclasses.asdict(config)))
        base = ["--paths", str(root / "paths.yaml"), "--log-level", "WARNING", "evaluate"]
        options = ["--protocol", "p1", "--device", "cpu", "--workers", "1"]
        assert main([*base, "--config", str(settings), *options]) == 0
        name = "psnet19-hsi" if weight == 0 else "psnet19-d1-hsi"
        found.append(next((root / "runs").glob(f"*_{name}_p1")))
    return load_paths(root / "paths.yaml"), type_run, found


def _sorted(run, name="predictions.csv"):
    return pd.read_csv(run / name).sort_values(["repeat", "fold", "code"]).reset_index(drop=True)


def test_combined_run_takes_type_and_level_from_their_models(runs, tmp_path):
    paths, type_run, level_runs = runs
    run = run_combination(paths, type_run, level_runs[:1], n_boot=0)
    assert run.name.endswith("_combined-psnet-psnet19_p1")
    assert (run / "DONE").exists()
    combined, types, levels = _sorted(run), _sorted(type_run), _sorted(level_runs[0])
    assert combined.pred_type.tolist() == types.pred_type.tolist()
    expected = [
        0.0 if kind == "C" else levels.loc[i, f"lvl_{kind}"]
        for i, kind in enumerate(types.pred_type)
    ]
    assert combined.pred_level.tolist() == expected
    figures = {p.name for p in run_figures(run, tmp_path)}
    assert {"confusion_cells.png", "loss.png", "validation.png"} <= figures
    config = json.loads((run / "config.json").read_text())
    assert (config["type_model"], config["level_model"]) == ("psnet", "psnet19")


def test_selection_reads_validation_predictions_only(runs, monkeypatch):
    _, type_run, level_runs = runs
    read = []
    original = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda p, *a, **k: read.append(p.name) or original(p))
    chosen, scores = select_level_run(type_run, level_runs)
    assert set(read) == {"predictions_val.csv"}
    values = scores["validation_t4_balanced_accuracy"].to_numpy()
    assert chosen == level_runs[int(np.argmax(values))]
    assert scores.selected.sum() == 1
    assert select_level_run(type_run, [level_runs[1], level_runs[1]])[1].selected.tolist() == [
        True,
        False,
    ]


def test_combination_rejects_unsuitable_runs(runs):
    _, type_run, level_runs = runs
    with pytest.raises(ConfigError, match="level classes"):
        combine_tables(_sorted(type_run), _sorted(type_run))
    altered = _sorted(type_run)
    altered["pred_type"] = "C"
    with pytest.raises(ConfigError, match="do not follow"):
        combine_tables(altered, _sorted(level_runs[0]))


def test_steering_follows_the_regressed_level(runs):
    _, type_run, level_runs = runs
    types, levels = _sorted(type_run), _sorted(level_runs[0])
    plain = combine_tables(types, levels)
    wide, narrow = (combine_tables(types, levels, width) for width in (1e6, 1e-2))
    assert wide.pred_level.tolist() == plain.pred_level.tolist()
    for i, kind in enumerate(types.pred_type):
        nearest = 0 if kind == "C" else np.clip(np.rint(types.loc[i, f"lvl_{kind}"]), 1, 6)
        assert narrow.loc[i, "pred_level"] == nearest
    # Hand-computed for one patty and protein.
    columns = [c for c in LEVEL_PROBA_COLUMNS if c.startswith("plvl_SP")]
    weight = np.exp(-((np.arange(1, 7) - types.loc[0, "lvl_SP"]) ** 2) / (2 * 2.0**2))
    expected = levels.loc[0, columns].to_numpy(dtype=float) * weight
    steered = combine_tables(types, levels, 2.0).loc[0, columns].to_numpy(dtype=float)
    np.testing.assert_allclose(steered, expected / expected.sum(), rtol=1e-6)
    with pytest.raises(ConfigError, match="positive"):
        combine_tables(types, levels, 0.0)


def test_width_is_chosen_on_validation_and_recorded(runs, monkeypatch):
    paths, type_run, level_runs = runs
    read = []
    original = pd.read_csv
    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_csv", lambda p, *a, **k: read.append(p.name) or original(p))
        width, scores = select_level_width(type_run, level_runs[0])
    assert set(read) == {"predictions_val.csv"}
    assert len(scores) == len(LEVEL_WIDTHS)
    best = scores.validation_t4_balanced_accuracy.to_numpy().argmax()
    assert width == LEVEL_WIDTHS[int(best)]
    run = run_combination(paths, type_run, level_runs[:1], level_width="inner", n_boot=0)
    assert json.loads((run / "config.json").read_text())["level_width"] == width
    assert (run / "level_width_selection.csv").exists()
    assert ("-steered_" in run.name) == (width is not None)
