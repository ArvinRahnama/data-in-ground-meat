from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from data_in_beef.config import PreprocessConfig, PSNetConfig, TrainingConfig, from_mapping
from data_in_beef.errors import ConfigError
from data_in_beef.spectra.preprocess import input_channels
from data_in_beef.training.state import EarlyStopping, fit_standardisation, learning_rate


def test_statistics_match_training_channels_and_sampling_is_seeded():
    rng = np.random.default_rng(4)
    arrays = {
        "a": rng.normal(size=(12, 32)).astype(np.float32),
        "b": rng.normal(size=(20, 32)).astype(np.float32),
    }
    p = PreprocessConfig()
    mean, scale, n = fit_standardisation(arrays, p, np.random.default_rng(5))
    channels = input_channels(np.concatenate(list(arrays.values())), p.channels, 15, 2)
    np.testing.assert_allclose(mean, channels.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(scale, channels.std(axis=0), atol=1e-6)
    assert n == 32
    first = fit_standardisation(arrays, p, np.random.default_rng(5), 10)
    second = fit_standardisation(arrays, p, np.random.default_rng(5), 10)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[2] == 10
    flat = {"a": np.ones((8, 32), dtype=np.float32)}
    mean, scale, _ = fit_standardisation(flat, p, np.random.default_rng(5))
    assert np.isfinite(mean).all()
    assert (scale > 0).all()
    with pytest.raises(ValueError, match="statistics"):
        fit_standardisation({}, p, rng)


def test_early_stopping_restores_best_weights_and_buffers():
    module = torch.nn.BatchNorm1d(2)
    stop = EarlyStopping(2)
    for epoch, loss in enumerate([4, 2, 3, 3], 1):
        with torch.no_grad():
            module.weight.fill_(epoch)
            module.running_mean.fill_(epoch)
        assert stop.update(epoch, loss, module) == (epoch == 4)
    stop.restore(module)
    assert stop.best_epoch == 2
    assert (module.weight == 2).all()
    assert (module.running_mean == 2).all()
    assert not module.training
    with pytest.raises(RuntimeError, match="non-finite"):
        stop.update(5, float("nan"), module)
    with pytest.raises(RuntimeError, match="no best"):
        EarlyStopping(2).restore(module)


def test_learning_rate_has_warmup_and_cosine_endpoints():
    config = TrainingConfig()
    assert learning_rate(0, config) == config.lr / 2
    assert learning_rate(1, config) == config.lr
    assert learning_rate(2, config) == pytest.approx(config.lr)
    assert learning_rate(59, config) == config.min_lr
    assert learning_rate(20, config) > learning_rate(40, config)
    with pytest.raises(ValueError, match="epoch"):
        learning_rate(60, config)


@pytest.mark.parametrize(
    "settings",
    [
        {"batch_size": 0},
        {"warmup_epochs": 60},
        {"lr": float("nan")},
        {"min_lr": 0.1},
        {"dropout": 1},
        {"level_loss_weight": -1},
        {"binning_sizes": ()},
        {"binning_p": 2},
    ],
)
def test_reject_invalid_training_config(settings):
    with pytest.raises(ConfigError):
        from_mapping(TrainingConfig, settings)


@pytest.mark.parametrize(
    "settings",
    [
        {"source": {"kind": "micronir_scans"}},
        {"source": {"band_start": 256}},
        {"preprocess": {"channels": ["snv", "snv"]}},
        {"preprocess": {"sg_window": 14}},
        {"n_boot": -1},
        {"training": {"typo": 1}},
    ],
)
def test_reject_invalid_psnet_config(settings):
    with pytest.raises(ConfigError):
        from_mapping(PSNetConfig, settings)


def test_config_round_trip():
    config = PSNetConfig()
    assert from_mapping(PSNetConfig, dataclasses.asdict(config)) == config
