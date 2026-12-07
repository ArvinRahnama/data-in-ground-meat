from __future__ import annotations

import dataclasses
import pickle
from functools import partial

import numpy as np
import pandas as pd

from data_in_beef.data.sources import HsiMeanSource
from data_in_beef.experiments.evaluate import run_evaluation
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.models.chemometrics import select_pipeline
from data_in_beef.utils.runs import RunWriter
from tests.integration.test_baselines import baseline_data

__all__ = ["baseline_data"]


def test_cache_pickles_as_a_reference_to_its_directory(baseline_data):
    _, cache, _, _ = baseline_data
    source = HsiMeanSource(cache)
    blob = pickle.dumps(source)
    assert len(blob) < 2_000  # the memory-mapped arrays are not copied
    restored = pickle.loads(blob)
    code = cache.catalog.codes[0]
    np.testing.assert_array_equal(restored.instances(code), source.instances(code))


def test_parallel_folds_give_identical_results(baseline_data, tmp_path):
    _, cache, config, folds = baseline_data
    source = HsiMeanSource(cache)
    tables = {}
    for workers in (1, 2):
        run = RunWriter(tmp_path / f"workers-{workers}")
        run_evaluation(
            partial(BaselineModel, "b1", config),
            source,
            cache.catalog,
            folds,
            run,
            base_seed=0,
            n_boot=0,
            save_models=True,
            workers=workers,
        )
        tables[workers] = pd.read_csv(run.path / "predictions.csv")
        assert len(list((run.path / "models").glob("*.pt"))) == len(folds)
        assert len(list((run.path / "fit_details").glob("*.json"))) == len(folds)
    pd.testing.assert_frame_equal(tables[1], tables[2])


def test_pls_da_temperature_keeps_decisions_and_sharpens_probabilities(baseline_data):
    _, cache, config, folds = baseline_data
    source, fold = HsiMeanSource(cache), folds[0]
    spectra = np.concatenate([source.instances(c) for c in fold.train]).astype(np.float64)
    target = np.asarray([int(cache.catalog.patty(c).protein) for c in fold.train], dtype=float)
    metadata = (tuple(fold.train), tuple(cache.catalog.patty(c).cell for c in fold.train))
    plain = select_pipeline(spectra, target, metadata, "b1", config, 0)
    calibrated = select_pipeline(
        spectra, target, metadata, "b1", dataclasses.replace(config, calibration="temperature"), 0
    )
    assert plain.temperature == 1.0
    assert calibrated.details["temperature"] == calibrated.temperature
    assert calibrated.temperature != 1.0
    test = np.concatenate([source.instances(c) for c in fold.test]).astype(np.float64)
    a, b = plain.predict(test), calibrated.predict(test)
    np.testing.assert_array_equal(a.argmax(axis=1), b.argmax(axis=1))
    np.testing.assert_allclose(b.sum(axis=1), 1)
    assert b.max(axis=1).mean() > a.max(axis=1).mean()
