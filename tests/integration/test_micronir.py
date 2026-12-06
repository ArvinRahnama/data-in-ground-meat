from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from data_in_beef.config import SourceConfig
from data_in_beef.data.sources import MicroNirSource
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.models.psnet import PSNet
from data_in_beef.training.trainer import train_fold
from tests.integration.test_baselines import baseline_data
from tests.integration.test_psnet import GuardedSource, _single_thread, psnet_data

__all__ = ["_single_thread", "baseline_data", "psnet_data"]


def test_micronir_psnet_requires_explicit_replacement_beyond_its_spectra():
    from data_in_beef.config import PSNetConfig, TrainingConfig  # noqa: PLC0415
    from data_in_beef.errors import ConfigError  # noqa: PLC0415

    with pytest.raises(ConfigError, match="ADR-0012"):
        PSNetConfig(
            source=SourceConfig(kind="micronir_scans", band_start=0, band_stop=125),
            training=TrainingConfig(pixels_per_patty=256, binning_sizes=(2,)),
        )
    config = PSNetConfig(
        source=SourceConfig(kind="micronir_scans", band_start=0, band_stop=125),
        training=TrainingConfig(
            pixels_per_patty=256, sample_with_replacement=True, binning_sizes=(2,)
        ),
    )
    assert config.training.sample_with_replacement


@pytest.mark.parametrize("average", [False, True])
@pytest.mark.parametrize("budget", [False, True], ids=["all-spectra", "adr-0012-budget"])
def test_micronir_psnet_preserves_all_scans_and_checkpoint(psnet_data, tmp_path, average, budget):
    _, cache, config, folds = psnet_data
    source = MicroNirSource(cache, average=average)
    config = dataclasses.replace(
        config,
        source=SourceConfig(kind=source.name),
        preprocess=dataclasses.replace(config.preprocess, sg_window=7),
        training=dataclasses.replace(
            config.training,
            pixels_per_patty=16 if budget else 1 if average else 5,
            sample_with_replacement=budget,
            binning_sizes=(2,),
            validation_pixels=5,
        ),
    )
    model = PSNet(config, "cpu", train_fold)
    fold = folds[0]
    report = model.fit(fold, GuardedSource(source, fold.train + fold.val), cache.catalog, 13)
    assert (report.val_predictions.n_instances == (1 if average else 5)).all()
    result = model.predict(fold.test, source)
    assert np.isfinite(result.type_proba).all()
    path = tmp_path / "model.pt"
    model.save(path)
    np.testing.assert_array_equal(
        result.type_proba, PSNet.load(path, "cpu").predict(fold.test, source).type_proba
    )


@pytest.mark.parametrize("kind", ["b1", "b2", "rh"])
def test_scan_baselines_group_component_selection_by_patty(baseline_data, kind):
    _, cache, config, folds = baseline_data
    config = dataclasses.replace(config, source=SourceConfig(kind="micronir_scans"), sg_window=7)
    source = MicroNirSource(cache)
    model = BaselineModel(kind, config)
    fold = folds[0]
    report = model.fit(fold, source, cache.catalog, 2)
    for selection in (report.details["validation_selection"], report.details["outer_selection"]):
        for node in [selection["type"], *selection["levels"], *selection["nodes"]]:
            for split in node.get("inner_folds", []):
                assert not set(split["train"]) & set(split["test"])
                assert len(split["train"]) == 5 * len(set(split["train"]))
    result = model.predict(fold.test, source)
    assert (result.n_instances == 5).all()
    np.testing.assert_allclose(result.type_proba.sum(axis=1), 1)
    spectra = source.instances(fold.test[0]).astype(np.float64)
    np.testing.assert_allclose(result.type_proba[0], model.type_model.predict(spectra).mean(axis=0))
    np.testing.assert_allclose(
        result.level_by_protein[0], np.median(model.level_model.predict(spectra), axis=0)
    )
