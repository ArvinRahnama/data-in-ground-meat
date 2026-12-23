from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from data_in_beef.cli import main
from data_in_beef.config import (
    EvaluationConfig,
    P1Config,
    PreprocessConfig,
    PSNetConfig,
    SourceConfig,
    TrainingConfig,
)
from data_in_beef.data.cache import build_cache
from data_in_beef.data.sources import HsiPixelSource
from data_in_beef.errors import LeakageError
from data_in_beef.models.psnet import PSNet
from data_in_beef.splits import make_folds
from data_in_beef.training import trainer
from data_in_beef.training.trainer import train_fold
from data_in_beef.training.validation import validation_loss
from tests.conftest import make_synthetic_dataset


@pytest.fixture(scope="module")
def psnet_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("psnet")
    data = make_synthetic_dataset(root / "dataset", replicates=4, control_replicates=24)
    cache = build_cache(data, root / "cache")
    config = PSNetConfig(
        source=SourceConfig(band_start=32, band_stop=64),
        training=TrainingConfig(
            pixels_per_patty=2,
            batch_size=128,
            statistics_pixels=64,
            validation_pixels=4,
            max_epochs=3,
            warmup_epochs=1,
        ),
        evaluation=EvaluationConfig(p1=P1Config(2, 1), save_instance_outputs=True),
        n_boot=0,
    )
    return root, cache, config, make_folds(cache.catalog, "p1", config.evaluation)


@pytest.fixture(autouse=True)
def _single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


class GuardedSource:
    def __init__(self, source, allowed):
        self.source, self.allowed = source, set(allowed)
        self.name, self.wavelengths_nm = source.name, source.wavelengths_nm
        self.accessed = []

    def instances(self, code):
        assert code in self.allowed, f"unexpected access: {code}"
        self.accessed.append(code)
        return self.source.instances(code)

    def coords(self, code):
        return self.source.coords(code)


def test_cpu_reproducibility_best_restore_and_checkpoint(psnet_data, tmp_path):
    _, cache, config, folds = psnet_data
    fold = folds[0]
    source = HsiPixelSource(cache, config.source.band_start, config.source.band_stop)
    models, reports = [], []
    for _ in range(2):
        guard = GuardedSource(source, fold.train + fold.val)
        model = PSNet(config, "cpu", train_fold)
        report = model.fit(fold, guard, cache.catalog, 13)
        assert set(guard.accessed) == set(fold.train + fold.val)
        assert report.details["statistics_codes"] == list(fold.train)
        assert report.details["statistics_pixels"] == 64
        assert validation_loss(report.val_predictions, cache.catalog, model) == pytest.approx(
            report.log.val_loss.min()
        )
        assert report.best_epoch == int(report.log.loc[report.log.val_loss.idxmin(), "epoch"])
        assert (report.val_predictions.n_instances == 4).all()
        models.append(model)
        reports.append(report)
    for key, tensor in models[0].fitted_module().state_dict().items():
        torch.testing.assert_close(
            tensor, models[1].fitted_module().state_dict()[key], rtol=0, atol=0
        )
    pd.testing.assert_frame_equal(
        reports[0].log.drop(columns="seconds"), reports[1].log.drop(columns="seconds")
    )
    codes = fold.test[:2]
    guard = GuardedSource(source, codes)
    predicted = models[0].predict(codes, guard)
    assert (predicted.n_instances > 16).all()
    for code in codes:
        outputs = models[0].instance_outputs(code, guard)
        assert len(outputs.type_proba) == len(source.instances(code))
    assert guard.accessed == list(codes)
    path = tmp_path / "model.pt"
    models[0].save(path)
    restored = PSNet.load(path, "cpu")
    replay = restored.predict(codes, source)
    np.testing.assert_array_equal(predicted.type_proba, replay.type_proba)
    np.testing.assert_array_equal(predicted.level_by_protein, replay.level_by_protein)
    assert restored.provenance == models[0].provenance


def test_overlap_rejected_before_reading_any_spectra(psnet_data):
    _, cache, config, folds = psnet_data
    fold = folds[0]
    guard = GuardedSource(HsiPixelSource(cache, 32, 64), [])
    model = PSNet(config, "cpu", train_fold)
    for bad in [
        dataclasses.replace(fold, val=fold.val + fold.train[:1]),
        dataclasses.replace(fold, val=fold.val + fold.val[:1]),
    ]:
        with pytest.raises(LeakageError, match=r"shared|duplicate"):
            model.fit(bad, guard, cache.catalog, 0)
    assert not guard.accessed


def test_no_augmentation_disables_binning_and_spectral_transforms(psnet_data, monkeypatch):
    _, cache, config, folds = psnet_data
    config = dataclasses.replace(
        config, training=dataclasses.replace(config.training, augment=False)
    )
    source = HsiPixelSource(cache, config.source.band_start, config.source.band_stop)
    sample = trainer.sample_epoch
    probabilities = []

    def checked_sample(*args, **kwargs):
        probabilities.append(kwargs["binning_p"])
        return sample(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("spectral augmentation must be disabled in A2")

    monkeypatch.setattr(trainer, "sample_epoch", checked_sample)
    monkeypatch.setattr(trainer, "augment_batch", forbidden)
    model = PSNet(config, "cpu", train_fold)
    report = model.fit(folds[0], source, cache.catalog, 13)
    assert probabilities == [0] * len(report.log)
    assert report.best_epoch >= 1


@pytest.mark.parametrize("channel", ["snv", "sg1"])
def test_single_channel_training_and_checkpoint(psnet_data, tmp_path, channel):
    _, cache, config, folds = psnet_data
    config = dataclasses.replace(config, preprocess=PreprocessConfig(channels=(channel,)))
    source = HsiPixelSource(cache, config.source.band_start, config.source.band_stop)
    model = PSNet(config, "cpu", train_fold)
    report = model.fit(
        folds[0], GuardedSource(source, folds[0].train + folds[0].val), cache.catalog, 13
    )
    assert report.best_epoch >= 1
    assert model.fitted_module().mean.shape == (1, 32)
    assert model.fitted_module().network.stem[0].weight.shape == (32, 1, 7)
    codes = folds[0].test[:2]
    prediction = model.predict(codes, source)
    path = tmp_path / "single.pt"
    model.save(path)
    restored = PSNet.load(path, "cpu")
    assert restored.config.preprocess.channels == (channel,)
    replay = restored.predict(codes, source)
    np.testing.assert_array_equal(prediction.type_proba, replay.type_proba)
    np.testing.assert_array_equal(prediction.level_by_protein, replay.level_by_protein)


def _cli_run(psnet_data, tmp_path, epochs=1, permutation=False):
    root, cache, config, _ = psnet_data
    if epochs > 1:
        config = dataclasses.replace(config, source=SourceConfig())
    config = dataclasses.replace(
        config,
        training=dataclasses.replace(
            config.training,
            max_epochs=epochs,
            warmup_epochs=0,
            patience=8,
            pixels_per_patty=8,
            statistics_pixels=512,
            lr=0.005,
        ),
    )
    paths = tmp_path / "paths.yaml"
    paths.write_text(
        yaml.safe_dump(
            {
                "data_root": str(root / "dataset"),
                "cache_dir": str(cache.root),
                "runs_dir": str(tmp_path / "runs"),
            }
        )
    )
    settings = tmp_path / "psnet.yaml"
    settings.write_text(yaml.safe_dump(dataclasses.asdict(config)))
    args = [
        "--paths",
        str(paths),
        "--log-level",
        "WARNING",
        "evaluate",
        "--config",
        str(settings),
        "--protocol",
        "p1",
        "--device",
        "cpu",
    ]
    if permutation:
        args.append("--permutation-control")
    assert main(args) == 0
    name = "*_psnet-hsi-permuted_p1" if permutation else "*_psnet-hsi_p1"
    run = next((tmp_path / "runs").glob(name))
    assert (run / "DONE").exists()
    predicted = pd.read_csv(run / "predictions.csv")
    assert len(predicted) == len(cache.catalog)
    assert len(list((run / "instance_outputs").glob("*.npz"))) == len(cache.catalog)
    assert len(list((run / "models").glob("*.pt"))) == 2
    assert (run / "training_log.csv").exists()
    for file in (run / "fit_details").glob("*.json"):
        provenance = json.loads(file.read_text())
        assert not set(provenance["statistics_codes"]) & set(provenance["fold"]["test"])
    return run, predicted


def test_cli_psnet_complete_run(psnet_data, tmp_path):
    reference, _ = _cli_run(psnet_data, tmp_path)
    assert (
        main(
            [
                "--paths",
                str(tmp_path / "paths.yaml"),
                "--log-level",
                "WARNING",
                "train-final",
                "--config",
                str(reference / "config.yaml"),
                "--run",
                str(reference),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    final = next((tmp_path / "runs").glob("*_psnet-hsi_final"))
    assert (final / "DONE").exists()
    assert not (final / "metrics.json").exists()
    model = PSNet.load(final / "model.pt", "cpu")
    assert model.provenance["final_model"]
    assert model.provenance["epochs"] == 1
    assert set(model.provenance["statistics_codes"]) == set(psnet_data[1].catalog.codes)
    assert (
        main(
            [
                "--paths",
                str(tmp_path / "paths.yaml"),
                "predict",
                "--model",
                str(final / "model.pt"),
                "--codes",
                "10101",
                "20101",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    predictions = next((tmp_path / "runs").glob("*_psnet-hsi_predict"))
    table = pd.read_csv(predictions / "predictions.csv", dtype={"code": str})
    assert set(table.code) == {"10101", "20101"}
    assert not (predictions / "metrics.json").exists()


def test_a5_replays_checkpoints_without_training(psnet_data, tmp_path, monkeypatch):
    reference, original = _cli_run(psnet_data, tmp_path)
    settings = tmp_path / "a5.yaml"
    settings.write_text("model: psnet_aggregation\nn_boot: 0\n")

    def forbidden(*args, **kwargs):
        raise AssertionError("A5 must not fit or change checkpoint weights")

    monkeypatch.setattr(PSNet, "fit", forbidden)
    monkeypatch.setattr(PSNet, "save", forbidden)
    assert (
        main(
            [
                "--paths",
                str(tmp_path / "paths.yaml"),
                "evaluate",
                "--config",
                str(settings),
                "--protocol",
                "p1",
                "--device",
                "cpu",
                "--reference-run",
                str(reference),
            ]
        )
        == 0
    )
    output = next((tmp_path / "runs").glob("*_psnet-aggregation_p1"))
    assert (output / "DONE").exists()
    checks = json.loads((output / "replay_checks.json").read_text())
    assert len(checks["folds"]) == 2
    assert max(f["max_absolute_mean_replay_difference"] for f in checks["folds"]) < 1e-6
    for method in ("mean", "vote", "logit"):
        table = pd.read_csv(output / method / "predictions.csv")
        assert len(table) == len(original)
        assert table.n_instances.tolist() == original.n_instances.tolist()
        assert set(table.code) == set(original.code)
    mean = pd.read_csv(output / "mean" / "predictions.csv")
    np.testing.assert_allclose(mean.p_C, original.p_C, rtol=0, atol=1e-7)
    report = (output / "ablation_report.md").read_text(encoding="utf-8")
    assert "one animal" in report
    assert "no retraining" in report


@pytest.mark.parametrize(
    "problem", ["cache", "device", "permutation", "protocol", "checkpoint", "statistics", "partial"]
)
def test_a5_rejects_mismatched_reference(psnet_data, tmp_path, problem):
    reference, _ = _cli_run(psnet_data, tmp_path)
    settings = tmp_path / "a5.yaml"
    settings.write_text("model: psnet_aggregation\nn_boot: 0\n")
    if problem in {"checkpoint", "statistics"}:
        path = reference / "models" / "r0_f0.pt"
        content = torch.load(path, weights_only=True)
        field = "fold" if problem == "checkpoint" else "statistics_codes"
        content["provenance"][field] = []
        torch.save(content, path)
    elif problem == "protocol":
        path = reference / "predictions.csv"
        table = pd.read_csv(path)
        table["protocol"] = "p2"
        table.to_csv(path, index=False)
    else:
        name, field, value = {
            "cache": ("environment.json", "cache_digest", "different"),
            "device": ("environment.json", "selected_device", "cuda"),
            "permutation": ("config.json", "permutation_control", True),
            "partial": ("config.json", None, None),
        }[problem]
        path = reference / name
        content = json.loads(path.read_text())
        if problem == "partial":
            content["evaluation"]["p1"]["n_repeats"] = 2
        else:
            content[field] = value
        path.write_text(json.dumps(content))
    assert (
        main(
            [
                "--paths",
                str(tmp_path / "paths.yaml"),
                "evaluate",
                "--config",
                str(settings),
                "--protocol",
                "p1",
                "--device",
                "cpu",
                "--reference-run",
                str(reference),
            ]
        )
        == 1
    )
    assert not list((tmp_path / "runs").glob("*_psnet-aggregation_p1/DONE"))


@pytest.mark.slow
def test_cli_psnet_above_chance(psnet_data, tmp_path):
    _, predicted = _cli_run(psnet_data, tmp_path, epochs=24)
    assert (predicted.pred_type == predicted.true_type).mean() > 0.25


def test_permutation_uses_saved_physical_folds(psnet_data, tmp_path):
    run, predicted = _cli_run(psnet_data, tmp_path, permutation=True)
    mapping = json.loads((run / "permuted_labels.json").read_text())
    saved = json.loads((tmp_path / "runs" / "splits" / "p1.json").read_text())
    actual = json.loads((run / "splits.json").read_text())
    assert saved["folds_digest"] == actual["folds_digest"]
    catalog = psnet_data[1].catalog
    assert set(mapping) == set(mapping.values()) == set(catalog.codes)
    for row in predicted.itertuples():
        donor = catalog.patty(mapping[str(row.code)])
        assert row.true_type == donor.protein.label
        assert row.true_level == donor.level


@pytest.mark.gpu
def test_cuda_checkpoint_and_full_pixel_inference(psnet_data, tmp_path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA with bfloat16 support")
    _, cache, config, folds = psnet_data
    source = HsiPixelSource(cache, config.source.band_start, config.source.band_stop)
    model = PSNet(config, "cuda", train_fold)
    report = model.fit(folds[0], source, cache.catalog, 13)
    assert report.details["precision"] == "bf16"
    codes = folds[0].test[:2]
    predicted = model.predict(codes, source)
    checkpoint = tmp_path / "cuda.pt"
    model.save(checkpoint)
    restored = PSNet.load(checkpoint, "cuda")
    replay = restored.predict(codes, source)
    np.testing.assert_allclose(predicted.type_proba, replay.type_proba, atol=1e-6)
    np.testing.assert_allclose(predicted.level_by_protein, replay.level_by_protein, atol=1e-6)
