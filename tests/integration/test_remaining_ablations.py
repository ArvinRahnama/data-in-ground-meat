from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from data_in_beef.data.sources import HsiPixelSource
from data_in_beef.evaluation.metrics import compute_metrics, headline_metrics
from data_in_beef.experiments.evaluate import prediction_rows
from data_in_beef.models.psnet import PSNet
from data_in_beef.training.trainer import train_fold
from data_in_beef.training.validation import validation_loss
from tests.integration.test_psnet import GuardedSource, _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


@pytest.mark.parametrize("task", ["type", "level"])
def test_single_task_heads_have_no_unused_parameters_or_metrics(psnet_data, tmp_path, task):
    _, cache, config, folds = psnet_data
    config = dataclasses.replace(config, training=dataclasses.replace(config.training, task=task))
    source = HsiPixelSource(cache, 32, 64)
    fold = folds[0]
    model = PSNet(config, "cpu", train_fold)
    report = model.fit(fold, GuardedSource(source, fold.train + fold.val), cache.catalog, 13)
    network = model.fitted_module().network
    assert (network.type_head is None) == (task == "level")
    assert (network.level_head is None) == (task == "type")
    assert validation_loss(report.val_predictions, cache.catalog, model) == pytest.approx(
        report.log.val_loss.min()
    )
    predictions = model.predict(fold.test, source)
    table = prediction_rows(predictions, fold, cache.catalog, task)
    metrics = compute_metrics(table)
    assert not any(k.startswith("t3_") for k in metrics)
    assert "t2_rmse" not in metrics
    assert table.pred_level.isna().all()
    assert (table.pred_compliance == "").all()
    if task == "type":
        assert "t1_accuracy" in metrics
        assert table.lvl_PP.isna().all()
    else:
        assert "t1_accuracy" not in metrics
        assert "t2_oracle_rmse" in metrics
        assert table.p_C.isna().all()
        assert (table.pred_type == "").all()
    assert all(np.isfinite(v) for v in headline_metrics(table).values())
    path = tmp_path / "model.pt"
    model.save(path)
    restored = PSNet.load(path, "cpu").predict(fold.test, source)
    np.testing.assert_array_equal(predictions.level_by_protein, restored.level_by_protein)
    np.testing.assert_array_equal(predictions.type_proba, restored.type_proba)


def test_mean_model_statistics_and_predictions_use_full_means(psnet_data, tmp_path):
    _, cache, config, folds = psnet_data
    config = dataclasses.replace(
        config,
        training=dataclasses.replace(
            config.training, representation="patty_mean", mean_draws=2, statistics_pixels=1000
        ),
    )
    source = HsiPixelSource(cache, 32, 64)
    fold = folds[0]
    model = PSNet(config, "cpu", train_fold)
    report = model.fit(fold, GuardedSource(source, fold.train + fold.val), cache.catalog, 7)
    assert report.details["statistics_pixels"] == len(fold.train)
    assert all(
        len(report.details["validation_indices"][c]) == len(source.instances(c)) for c in fold.val
    )
    assert (report.val_predictions.n_instances == 1).all()
    raw = source.instances(fold.test[0])
    expected = model.raw_outputs(
        raw.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    )
    result = model.predict(fold.test[:1], source)
    np.testing.assert_array_equal(result.type_proba, expected[0])
    assert result.n_instances.tolist() == [1]
    path = tmp_path / "mean.pt"
    model.save(path)
    np.testing.assert_array_equal(
        PSNet.load(path, "cpu").predict(fold.test[:1], source).type_proba, result.type_proba
    )
