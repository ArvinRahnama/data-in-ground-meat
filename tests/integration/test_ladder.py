from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from data_in_beef.config import PathsConfig, SourceConfig
from data_in_beef.data.sources import MicroNirSource
from data_in_beef.errors import ConfigError, LeakageError
from data_in_beef.experiments.interpret import run_maps
from data_in_beef.experiments.ladder import run_ladder_rung
from data_in_beef.models.psnet_ensemble import PSNetEnsemble, binned_prediction
from data_in_beef.models.psnet_mil import PSNetMIL
from data_in_beef.splits import make_confirmation_folds, make_folds
from data_in_beef.training.mil import train_attention
from data_in_beef.training.trainer import train_fold
from data_in_beef.utils.runs import read_run_arrays
from tests.integration.test_psnet import GuardedSource, _single_thread, psnet_data

__all__ = ["_single_thread", "psnet_data"]


def test_ensemble_binned_inference_and_attention_checkpoint(psnet_data, tmp_path):
    _, cache, config, folds = psnet_data
    config = dataclasses.replace(
        config,
        source=SourceConfig(kind="micronir_scans"),
        preprocess=dataclasses.replace(config.preprocess, sg_window=7),
        training=dataclasses.replace(config.training, pixels_per_patty=5, binning_sizes=(2,)),
    )
    source = MicroNirSource(cache)
    fold = folds[0]
    ensemble = PSNetEnsemble(config, "cpu", train_fold)
    report = ensemble.fit(fold, GuardedSource(source, fold.train + fold.val), cache.catalog, 3)
    assert report.details["member_seeds"] == [103, 203, 303, 403, 503]
    codes = fold.test[:2]
    result = ensemble.predict(codes, source)
    np.testing.assert_allclose(
        result.type_proba,
        np.mean([m.predict(codes, source).type_proba for m in ensemble.members], axis=0),
    )
    a = binned_prediction(ensemble.members[0], codes, source, 42)
    b = binned_prediction(ensemble.members[0], codes[::-1], source, 42)
    np.testing.assert_allclose(a.type_proba, b.type_proba[::-1], rtol=0, atol=1e-7)
    assert a.n_instances.tolist() == [5, 5]
    ensemble.binned = True
    attention = PSNetMIL(ensemble.members[0])
    guard = GuardedSource(source, fold.train + fold.val)
    attention_report = train_attention(attention, fold, guard, cache.catalog, 30_003)
    assert 1 <= attention_report.best_epoch <= 20
    assert set(guard.accessed) == set(fold.train + fold.val)
    for weights in attention.attention_weights.values():
        assert weights.shape == (5,)
        assert weights.sum() == pytest.approx(1)
    assert all(torch.isfinite(t).all() for t in attention.bag_module.state_dict().values())
    ensemble.members[0] = attention
    result = ensemble.predict(codes, source)
    path = tmp_path / "ensemble.pt"
    ensemble.save(path)
    restored = PSNetEnsemble.load(path, "cpu")
    np.testing.assert_array_equal(result.type_proba, restored.predict(codes, source).type_proba)
    with pytest.raises(LeakageError, match="same inner-training"):
        train_attention(attention, folds[1], guard, cache.catalog, 1)


def test_confirmation_uses_fresh_seeds_and_retains_original_design(psnet_data):
    _, cache, config, _ = psnet_data
    original = make_folds(cache.catalog, "p1", config.evaluation)
    confirmation = make_confirmation_folds(cache.catalog, "p1", config.evaluation)
    assert {f.repeat for f in confirmation} == set(range(5, 10))
    assert len(confirmation) == 10
    assert original == make_folds(cache.catalog, "p1", config.evaluation)
    assert {
        f.repeat for f in make_confirmation_folds(cache.catalog, "p2", config.evaluation)
    } == set(range(10, 20))


def test_rungs_replay_r1_with_their_setup_and_out_of_fold_attention_maps(psnet_data, tmp_path):
    root, cache, config, _ = psnet_data
    paths = PathsConfig(root / "dataset", cache.root, tmp_path / "runs")
    trigger = {"missed": ["H1"]}
    with pytest.raises(ConfigError, match="recorded missed targets"):
        run_ladder_rung(paths, config, "p1", "R1", trigger={}, device="cpu")
    with pytest.raises(ConfigError, match="replay the completed R1"):
        run_ladder_rung(paths, config, "p1", "R2", trigger=trigger, device="cpu")
    r1 = run_ladder_rung(paths, config, "p1", "R1", trigger=trigger, device="cpu")
    with pytest.raises(ConfigError, match="binned"):
        run_ladder_rung(
            paths, config, "p1", "R2", trigger=trigger, reference=r1, binned=False, device="cpu"
        )
    r2 = run_ladder_rung(paths, config, "p1", "R2", trigger=trigger, reference=r1, device="cpu")
    # ADR-0014: R3 extends the better of R1 and R2; here the unbinned R1 configuration.
    r3 = run_ladder_rung(
        paths, config, "p1", "R3", trigger=trigger, reference=r1, binned=False, device="cpu"
    )
    for run in (r1, r2, r3):
        assert (run / "DONE").exists()
    with pytest.raises(ConfigError, match="R1 run"):
        run_ladder_rung(paths, config, "p1", "R3", trigger=trigger, reference=r2, device="cpu")
    assert json.loads((r2 / "config.json").read_text())["binned"] is True
    assert json.loads((r3 / "config.json").read_text())["binned"] is False
    # Replayed members are referenced, not copied (known issue 12); R3 stores only member 1.
    assert not list((r2 / "models").rglob("member*.pt"))
    assert {p.name for p in (r3 / "models").rglob("member*")} == {
        "member1.pt",
        "member1.attention.pt",
    }
    reference = r3
    codes = cache.catalog.codes[:2]
    maps = run_maps(paths, reference, codes, device="cpu")
    manifest = json.loads((maps / "manifest.json").read_text())
    assert manifest["pixel_model"] == "R3 first attention member"
    for code, item in zip(codes, manifest["maps"], strict=True):
        arrays = read_run_arrays(maps, f"attention/{code}.npz")
        assert len(arrays["weights"]) == len(arrays["coords"])
        assert arrays["weights"].sum() == pytest.approx(1, abs=1e-5)
        assert code in item["fold"]["test"]
        assert code not in item["fold"]["train"] + item["fold"]["val"]
        assert (maps / "patties" / f"{code}.png").stat().st_size > 1000
