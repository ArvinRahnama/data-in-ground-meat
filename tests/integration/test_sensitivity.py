from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from data_in_beef.config import PathsConfig, PSNetConfig
from data_in_beef.data.sources import HsiPixelSource
from data_in_beef.errors import ConfigError, LeakageError
from data_in_beef.experiments import sensitivity
from data_in_beef.splits import save_folds
from tests.integration.test_psnet import _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


def test_sensitivity_range_and_no_outer_access(psnet_data, tmp_path, monkeypatch):
    root, cache, config, folds = psnet_data
    variants = sensitivity.sensitivity_configs(PSNetConfig())
    assert len(variants) == 17
    assert variants["pixels_per_patty=512"].training.pixels_per_patty == 512
    assert variants["width_multiplier=2.0"].training.width_multiplier == 2
    source = sensitivity.InnerSource(
        HsiPixelSource(cache, 32, 64), frozenset(folds[0].train + folds[0].val)
    )
    with pytest.raises(LeakageError, match="outer-test"):
        source.instances(folds[0].test[0])
    with pytest.raises(LeakageError, match="outer-test"):
        source.coords(folds[0].test[0])
    assert source.coords(folds[0].train[0]) is None
    paths = PathsConfig(root / "dataset", cache.root, tmp_path)
    save_folds(tmp_path / "splits/p1.json", folds, cache.catalog)
    monkeypatch.setattr(sensitivity, "sensitivity_configs", lambda cfg: {"default": cfg})
    monkeypatch.setattr(sensitivity, "make_source", lambda *a, **k: source)
    # One fold's guard deliberately rejects the second fold, proving the runner
    # cannot silently infer outer-test patties. Use per-fold guards in the full run.
    with pytest.raises(LeakageError, match="outer-test"):
        sensitivity.run_sensitivity(paths, config, "cpu")
    monkeypatch.setattr(sensitivity, "make_source", lambda *a, **k: HsiPixelSource(cache, 32, 64))
    result = sensitivity.run_sensitivity(paths, config, "cpu")
    assert (result / "DONE").exists()
    assert len(pd.read_csv(result / "validation.csv")) == 2
    assert not (result / "predictions.csv").exists()
    summary = pd.read_csv(result / "summary.csv")
    for column in ("validation_loss_mean", "type_nll_mean", "level_huber_mean"):
        assert column in summary
    assert summary.t1_balanced_accuracy_mean.between(0, 1).all()
    assert "lower is better" in (result / "README.md").read_text(encoding="utf-8")


def test_sensitivity_rejects_nonprimary_task():
    config = PSNetConfig()
    config = dataclasses.replace(config, training=dataclasses.replace(config.training, task="type"))
    with pytest.raises(ConfigError, match="primary"):
        sensitivity.sensitivity_configs(config)
