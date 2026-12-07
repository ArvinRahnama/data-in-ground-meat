from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data_in_beef.config import load_paths
from data_in_beef.errors import ConfigError, LeakageError
from data_in_beef.experiments import fuse
from data_in_beef.experiments.interpret import run_importance, run_maps
from data_in_beef.interpretation.maps import spatial_layer, validate_map_provenance
from data_in_beef.utils.runs import RunWriter
from tests.integration.test_psnet import _cli_run, _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


def test_maps_and_occlusion_replay_only_held_out_models(psnet_data, tmp_path):
    reference, _ = _cli_run(psnet_data, tmp_path)
    paths = load_paths(tmp_path / "paths.yaml")
    result = run_maps(paths, reference, ["10101", "20101"])
    assert (result / "DONE").exists()
    metadata = json.loads((result / "manifest.json").read_text())
    for row in metadata["maps"]:
        assert row["code"] in row["fold"]["test"]
        assert row["code"] not in row["fold"]["train"] + row["fold"]["val"]
        assert (result / "patties" / f"{row['code']}.png").stat().st_size > 1000
    importance = run_importance(paths, reference, "cpu")
    assert (importance / "DONE").exists()
    table = pd.read_csv(importance / "importance.csv")
    assert len(table) == 14
    assert np.isfinite(table[["delta_ba", "delta_rmse"]]).all().all()
    with pytest.raises(ConfigError, match="unique codes"):
        run_maps(paths, reference, ["10101", "10101"])


def test_map_provenance_and_row_order_rejections():
    with pytest.raises(LeakageError, match="out-of-fold"):
        validate_map_provenance("a", {"test": ["a"], "train": ["a"], "val": []})
    mask = np.array([[True, False], [False, True]])
    coords = np.array([[0, 0], [1, 1]], dtype=np.int16)
    layer = spatial_layer(np.array([1.0, 2.0]), coords, mask)
    assert layer[0, 0] == 1
    assert layer[1, 1] == 2
    assert np.isnan(layer[0, 1])
    with pytest.raises(ValueError, match="row-major"):
        spatial_layer(np.array([1.0, 2.0]), coords[::-1], mask)


def test_fusion_and_validation_only_weight_selection(psnet_data, tmp_path, monkeypatch):
    reference, _ = _cli_run(psnet_data, tmp_path)
    paths = load_paths(tmp_path / "paths.yaml")
    summarize = fuse.summarize_predictions
    monkeypatch.setattr(
        fuse, "summarize_predictions", lambda table, **kw: summarize(table, n_boot=0)
    )
    fused = fuse.run_fusion(paths, reference, reference, "inner")
    assert (fused / "DONE").exists()
    weights = json.loads((fused / "weights.json").read_text())["folds"]
    assert all(w["weight_a"] == 0.5 for w in weights)
    original = pd.read_csv(reference / "predictions.csv")
    replay = pd.read_csv(fused / "predictions.csv")
    np.testing.assert_allclose(original.sort_values("code").p_C, replay.sort_values("code").p_C)
    validation = pd.read_csv(reference / "predictions_val.csv")
    perfect = validation.copy()
    for label in ("C", "PP", "SP", "CP"):
        perfect[f"p_{label}"] = (perfect.true_type == label).astype(float)
    assert fuse.inner_weight(perfect, validation) == 1.0  # ADR-0014 grid includes the ends
    assert fuse.inner_weight(validation, perfect) == 0.0
    bad = perfect.copy()
    bad.loc[0, "true_type"] = "invalid"
    with pytest.raises(ConfigError, match="truth"):
        fuse.paired_tables(bad, validation)
    # A different split identity must fail before reading any predictions.
    altered = RunWriter(tmp_path / "altered")
    altered.write_json("splits.json", {"folds": []})
    altered.mark_done()
    with pytest.raises(ConfigError, match="identical splits"):
        fuse.run_fusion(paths, reference, altered.path)
