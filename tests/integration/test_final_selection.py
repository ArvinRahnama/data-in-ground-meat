from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

from data_in_beef.config import PathsConfig, SourceConfig
from data_in_beef.data.sources import MicroNirSource
from data_in_beef.experiments.final import run_predict
from data_in_beef.experiments.final_selection import run_selected_final
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.models.psnet_ensemble import PSNetEnsemble
from data_in_beef.splits import make_confirmation_folds, save_folds
from data_in_beef.utils.runs import RunWriter
from tests.integration.test_psnet import _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


def test_selected_final_uses_validation_durations_and_no_new_performance(psnet_data, tmp_path):
    root, cache, config, _ = psnet_data
    config = dataclasses.replace(
        config,
        source=SourceConfig(kind="micronir_scans"),
        preprocess=dataclasses.replace(config.preprocess, sg_window=7),
        training=dataclasses.replace(config.training, pixels_per_patty=5, binning_sizes=(2,)),
    )
    folds = make_confirmation_folds(cache.catalog, "p1", config.evaluation)
    steps = []
    for rung in ("R1", "R2", "R3", "R4"):
        run = RunWriter(tmp_path / rung)
        save_folds(run.file("splits.json"), folds, cache.catalog)
        for fold in folds:
            run.write_json(
                f"fit_details/{fold.key}.json",
                {"members": [{"best_epoch": 1, "attention_best_epoch": 1} for _ in range(5)]},
            )
        run.write_json("weights.json", {"folds": [{"weight_a": 0.25} for _ in folds]})
        run.mark_done()
        steps.append({"rung": rung, "micronir": {"p1": str(run.path)}})
    paths = PathsConfig(root / "dataset", cache.root, tmp_path / "runs")
    output = run_selected_final(paths, config, steps, "micronir", device="cpu")
    assert (output / "DONE").exists()
    bundle = json.loads((output / "bundle.json").read_text())
    assert not bundle["performance_estimate"]
    assert bundle["weight"] == 0.25
    assert bundle["provenance"]["epochs_by_member"] == [1] * 5
    assert set(bundle["provenance"]["statistics_codes"]) == set(cache.catalog.codes)
    assert not (output / "metrics.json").exists()
    model = PSNetEnsemble.load(output / "ensemble.pt", "cpu")
    assert model.members[0].provenance["attention_best_epoch"] == 1
    for kind in ("b1", "b2", "rh"):
        baseline = BaselineModel.load(output / f"{kind}.pkl")
        assert set(baseline.type_model.details["training_codes"]) == set(cache.catalog.codes)
    codes = cache.catalog.codes[:2]
    prediction = run_predict(paths, output / "bundle.json", codes, device="cpu")
    table = pd.read_csv(prediction / "predictions.csv")
    assert not (prediction / "metrics.json").exists()
    neural = model.predict(codes, MicroNirSource(cache))
    reference = BaselineModel.load(output / "b1.pkl").predict(
        codes, MicroNirSource(cache, average=True)
    )
    np.testing.assert_allclose(
        table.p_C, 0.25 * neural.type_proba[:, 0] + 0.75 * reference.type_proba[:, 0]
    )
