from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline

from data_in_beef.config import AuditConfig, from_mapping
from data_in_beef.errors import ConfigError, DatasetLayoutError, LeakageError
from data_in_beef.evaluation.audit_reporting import reference_drift
from data_in_beef.models.day_probe import (
    make_probe_design,
    prepare_probe_spectra,
    run_day_probe,
)
from data_in_beef.spectra.transformers import make_steps


def test_probe_matches_fold_fitted_pipeline_and_refits_null(monkeypatch):
    rng = np.random.default_rng(42)
    labels = np.repeat([0, 1], 12).astype(np.int64)
    spectra = rng.normal(size=(24, 40)) + labels[:, None] * np.sin(np.arange(40)) * 3
    config = AuditConfig(n_splits=3, n_repeats=2, n_permutations=9)
    design = make_probe_design(tuple(str(i) for i in range(24)), labels, config)
    again = make_probe_design(design.codes, labels, config)
    np.testing.assert_array_equal(design.test_fold, again.test_fold)
    np.testing.assert_array_equal(design.labels, again.labels)
    original_fit = PLSRegression.fit
    fits = []

    def record_fit(self, X, y):
        fits.append((X.copy(), y.copy()))
        return original_fit(self, X, y)

    monkeypatch.setattr(PLSRegression, "fit", record_fit)
    transformed = prepare_probe_spectra(spectra, "b1", config.sg_window)
    result = run_day_probe(transformed, design, config)
    assert len(fits) == 10 * 2 * 3
    for permutation in range(10):
        for repeat in range(2):
            for fold in range(3):
                train = design.test_fold[permutation, repeat] != fold
                X, y = fits[permutation * 6 + repeat * 3 + fold]
                np.testing.assert_array_equal(X, transformed[train])
                np.testing.assert_array_equal(y, design.labels[permutation, train])
    for repeat in range(2):
        for fold in range(3):
            test = design.test_fold[0, repeat] == fold
            model = Pipeline(
                [
                    *make_steps(("sg2", "snv", "mc")),
                    ("pls", PLSRegression(n_components=2, scale=False)),
                ]
            )
            model.fit(spectra[~test], labels[~test])
            rows = result.predictions.query("repeat == @repeat and fold == @fold")
            np.testing.assert_allclose(rows.score, model.predict(spectra[test]).ravel(), atol=1e-10)
    assert result.repeats.accuracy.min() > 0.9
    assert (
        result.p_value
        == (1 + (result.permutations.accuracy >= result.repeats.accuracy.mean()).sum()) / 10
    )
    pd.testing.assert_frame_equal(
        result.predictions, run_day_probe(transformed, design, config).predictions
    )


def test_invalid_design_and_insufficient_controls_are_rejected():
    config = AuditConfig(n_splits=2, n_repeats=1, n_permutations=1, n_components=1)
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    with pytest.raises(DatasetLayoutError, match="unique codes"):
        make_probe_design(("a", "a", "b", "c"), labels, config)
    with pytest.raises(DatasetLayoutError, match="at least"):
        make_probe_design(("a", "b"), np.array([0, 1]), config)
    design = make_probe_design(("a", "b", "c", "d"), labels, config)
    broken = dataclasses.replace(design, test_fold=np.full_like(design.test_fold, -1))
    with pytest.raises(LeakageError, match="fold assignments"):
        run_day_probe(np.ones((4, 8)), broken, config)


@pytest.mark.parametrize(
    "data",
    [
        {"n_splits": 1},
        {"n_permutations": 0},
        {"n_repeats": 0},
        {"n_components": 0},
        {"base_seed": -1},
        {"sg_window": 4},
        {"probe_days": ["a", "a"]},
        {"pca_cells": []},
        {"typo": 4},
    ],
)
def test_audit_config_rejects_bad_values(data):
    with pytest.raises(ConfigError):
        from_mapping(AuditConfig, data)


def test_white_reference_drift_has_hand_computed_values():
    curves, summary = reference_drift(
        np.array([[90.0, 180.0], [110.0, 220.0]]), ("a", "b"), np.array([1000.0, 1200.0])
    )
    np.testing.assert_allclose(curves.relative_drift_pct, [-10, -10, 10, 10])
    np.testing.assert_allclose(summary.relative_rms_drift_pct, [10, 10])
    with pytest.raises(DatasetLayoutError, match="positive"):
        reference_drift(np.zeros((2, 2)), ("a", "b"), np.array([1000.0, 1200.0]))
