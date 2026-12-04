from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from data_in_beef.cli import main
from data_in_beef.config import BaselineConfig, EvaluationConfig, P1Config
from data_in_beef.data.cache import build_cache
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import HsiMeanSource
from data_in_beef.errors import LeakageError
from data_in_beef.experiments.baselines import permuted_catalog
from data_in_beef.models.base import PattyPredictions
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.splits import make_folds
from tests.conftest import make_synthetic_dataset


@pytest.fixture(scope="module")
def baseline_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("baselines")
    data = make_synthetic_dataset(root / "dataset", replicates=4, control_replicates=24)
    cache = build_cache(data, root / "cache")
    settings = BaselineConfig(
        max_components=2, inner_splits=2, n_boot=0, evaluation=EvaluationConfig(p1=P1Config(2, 1))
    )
    folds = make_folds(cache.catalog, "p1", settings.evaluation)
    return root, cache, settings, folds


@pytest.mark.parametrize("kind", ["b1", "b2", "rh"])
def test_baseline_validation_is_independent_of_validation_labels(baseline_data, kind, tmp_path):
    _, cache, config, folds = baseline_data
    source, fold = HsiMeanSource(cache), folds[0]
    model = BaselineModel(kind, config)
    report = model.fit(fold, source, cache.catalog, 0)
    assert report.val_predictions is not None
    selected = report.details["validation_selection"]
    assert set(selected["type"]["training_codes"]) == set(fold.train)
    assert set(report.details["outer_selection"]["type"]["training_codes"]) == set(fold.outer_train)
    for selection in [selected["type"], *selected["levels"], *selected["nodes"]]:
        for split in selection.get("inner_folds", []):
            assert not set(split["train"]) & set(split["test"])
            assert set(split["train"] + split["test"]) <= set(fold.train)
    # Rotate all validation target pairs while retaining physical code and spectra.
    donors = [cache.catalog.patty(c) for c in fold.val]
    replacement = {code: donors[(i + 1) % len(donors)] for i, code in enumerate(fold.val)}
    modified = Catalog(
        tuple(
            dataclasses.replace(
                p, protein=replacement[p.code].protein, level=replacement[p.code].level
            )
            if p.code in replacement
            else p
            for p in cache.catalog.patties
        ),
        cache.catalog.n_pixels,
    )
    changed = BaselineModel(kind, config).fit(fold, source, modified, 0)
    np.testing.assert_array_equal(
        report.val_predictions.type_proba, changed.val_predictions.type_proba
    )
    np.testing.assert_array_equal(
        report.val_predictions.level_by_protein, changed.val_predictions.level_by_protein
    )
    predictions = model.predict(fold.test, source)
    assert np.isfinite(predictions.type_proba).all()
    np.testing.assert_allclose(predictions.type_proba.sum(axis=1), 1)
    path = tmp_path / "model.pkl"
    model.save(path)
    np.testing.assert_array_equal(
        predictions.type_proba, BaselineModel.load(path).predict(fold.test, source).type_proba
    )
    with pytest.raises(LeakageError, match="overlap"):
        model.fit(
            dataclasses.replace(fold, test=fold.test + fold.train[:1]), source, cache.catalog, 0
        )


def test_hierarchy_compliance_is_separate_from_regression():
    prediction = PattyPredictions(
        ("20101",),
        np.array([[0.0, 1.0, 0.0, 0.0]]),
        np.array([[1.0, 2.0, 3.0]]),
        np.array([1], dtype=np.int32),
        np.array([[True, False, False]]),
    )
    table = prediction.decisions()
    assert table.pred_level.iloc[0] == 1
    assert table.pred_compliance.iloc[0] == ">3%"
    combined = PattyPredictions.concat([prediction, prediction])
    assert combined.compliance_by_protein.all(axis=0).tolist() == [True, False, False]


def test_permutation_preserves_physical_identities(baseline_data):
    _, cache, _, _ = baseline_data
    permuted, mapping = permuted_catalog(cache.catalog, 0)
    assert permuted.codes == cache.catalog.codes
    assert permuted.n_pixels == cache.catalog.n_pixels
    assert set(mapping.values()) == set(cache.catalog.codes)
    assert any(code != donor for code, donor in mapping.items())
    for patty in permuted.patties:
        assert patty.day == cache.catalog.patty(patty.code).day
        donor = cache.catalog.patty(mapping[patty.code])
        assert (patty.protein, patty.level) == (donor.protein, donor.level)


def test_cli_suite_and_permutation_outputs(baseline_data, tmp_path, monkeypatch):
    root, cache, config, _ = baseline_data
    for name in ("DIB_DATA_ROOT", "DIB_CACHE_DIR", "DIB_RUNS_DIR"):
        monkeypatch.delenv(name, raising=False)
    paths = tmp_path / "paths.yaml"
    paths.write_text(
        yaml.safe_dump(
            {
                "data_root": str(root / "dataset"),
                "cache_dir": str(cache.root),
                "runs_dir": str(tmp_path / "runs"),
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(yaml.safe_dump(dataclasses.asdict(config)), encoding="utf-8")
    args = ["--paths", str(paths), "evaluate", "--config", str(config_path), "--protocol", "p1"]
    assert main(args) == 0
    directories = list((tmp_path / "runs").glob("*_p1"))
    assert len(directories) == 3
    digests = set()
    for run in directories:
        assert (run / "DONE").is_file()
        digests.add(json.loads((run / "splits.json").read_text())["folds_digest"])
        table = pd.read_csv(run / "predictions.csv")
        assert len(table) == len(cache.catalog)
        assert table.code.nunique() == len(table)
        assert len(list((run / "fit_details").glob("*.json"))) == 2
    assert len(digests) == 1
    assert main([*args, "--permutation-control"]) == 0
    control = next((tmp_path / "runs").glob("*permuted_p1"))
    assert (control / "permuted_labels.json").exists()
    assert json.loads((control / "splits.json").read_text())["folds_digest"] in digests
    changed = dataclasses.replace(
        config, evaluation=dataclasses.replace(config.evaluation, base_seed=1)
    )
    config_path.write_text(yaml.safe_dump(dataclasses.asdict(changed)), encoding="utf-8")
    assert main(args) == 1
