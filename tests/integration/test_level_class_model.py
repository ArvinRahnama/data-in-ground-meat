"""PSNet-19 end to end on the synthetic dataset: training, checkpoint, CLI run and guards."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
import yaml

from data_in_beef.cli import main
from data_in_beef.config import PathsConfig
from data_in_beef.data.sources import HsiPixelSource
from data_in_beef.errors import ConfigError
from data_in_beef.experiments.ladder import run_ladder_rung
from data_in_beef.experiments.sensitivity import sensitivity_configs
from data_in_beef.models.psnet import PSNet
from data_in_beef.training.trainer import train_fold
from data_in_beef.training.validation import validation_loss
from tests.integration.test_psnet import GuardedSource, _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


def _classes(config):
    training = dataclasses.replace(config.training, level_output="classes", level_loss_weight=1.0)
    return dataclasses.replace(config, training=training)


def test_training_checkpoint_and_level_probabilities(psnet_data, tmp_path):
    _, cache, config, folds = psnet_data
    fold, source = folds[0], HsiPixelSource(cache, 32, 64)
    model = PSNet(_classes(config), "cpu", train_fold)
    report = model.fit(fold, GuardedSource(source, fold.train + fold.val), cache.catalog, 13)
    log = report.log
    assert np.allclose(log.train_loss, log.train_type_loss + log.train_level_loss)
    assert np.allclose(log.val_loss, log.val_type_loss + log.val_level_loss)
    for column in ("val_type_accuracy", "val_level_accuracy", "val_cell_accuracy"):
        assert log[column].between(0, 1).all()
    assert validation_loss(report.val_predictions, cache.catalog, model) == pytest.approx(
        log.val_loss.min()
    )
    codes = fold.test[:4]
    predicted = model.predict(codes, source)
    assert predicted.level_proba.shape == (4, 3, 6)
    np.testing.assert_array_equal(
        predicted.level_by_protein, predicted.level_proba.argmax(axis=2) + 1
    )
    pixel_levels = model.instance_outputs(codes[0], source).level_by_protein
    assert pixel_levels.shape[1] == 3
    assert ((pixel_levels >= 1) & (pixel_levels <= 6)).all()
    path = tmp_path / "model.pt"
    model.save(path)
    replay = PSNet.load(path, "cpu").predict(codes, source)
    np.testing.assert_array_equal(predicted.type_proba, replay.type_proba)
    np.testing.assert_array_equal(predicted.level_proba, replay.level_proba)


def test_cli_run_and_exported_diagrams(psnet_data, tmp_path):
    root, cache, config, _ = psnet_data
    paths, settings = tmp_path / "paths.yaml", tmp_path / "psnet19.yaml"
    locations = {
        "data_root": str(root / "dataset"),
        "cache_dir": str(cache.root),
        "runs_dir": str(tmp_path / "runs"),
    }
    paths.write_text(yaml.safe_dump(locations))
    settings.write_text(yaml.safe_dump(dataclasses.asdict(_classes(config))))
    base = ["--paths", str(paths), "--log-level", "WARNING"]
    options = ["--config", str(settings), "--protocol", "p1", "--device", "cpu", "--workers", "1"]
    assert main([*base, "evaluate", *options]) == 0
    run = next((tmp_path / "runs").glob("*_psnet19-hsi_p1"))
    table = pd.read_csv(run / "predictions.csv")
    assert len(table) == len(cache.catalog)
    expected = np.where(
        table.pred_type == "C",
        "C-0",
        table.pred_type + "-" + table.pred_level.astype(int).astype(str),
    )
    assert table.pred_cell.tolist() == expected.tolist()
    assert main([*base, "plots", str(run), "--out", str(tmp_path / "plots")]) == 0
    names = {p.name for p in (tmp_path / "plots" / run.name).glob("*.png")}
    assert {"loss.png", "validation.png", "loss_per_fit.png", "confusion_cells.png"} <= names


def test_regression_only_experiments_reject_level_classes(psnet_data, tmp_path):
    config = _classes(psnet_data[2])
    with pytest.raises(ConfigError, match="ADR-0018"):
        sensitivity_configs(config)
    paths = PathsConfig(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ConfigError, match="ADR-0018"):
        run_ladder_rung(paths, config, "p1", "R1", trigger={"missed": ["G1"]})
