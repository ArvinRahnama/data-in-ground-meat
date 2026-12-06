"""Final all-patty PSNet fitting from a completed P1 run, and checkpoint prediction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from data_in_beef.config import PathsConfig, PSNetConfig, from_mapping
from data_in_beef.data.cache import open_cache
from data_in_beef.data.sources import make_source
from data_in_beef.errors import ConfigError
from data_in_beef.models.psnet import PSNet
from data_in_beef.splits import load_folds
from data_in_beef.training.trainer import train_final
from data_in_beef.utils.logging_setup import configure_logging
from data_in_beef.utils.runs import (
    RunWriter,
    capture_environment,
    create_run_dir,
    read_run_json,
    read_run_table,
)

__all__ = ["run_final", "run_predict", "select_final_epochs"]


def select_final_epochs(reference: Path, config: PSNetConfig) -> int:
    """Select the median best epoch from every configured P1 fold, without test metrics."""
    snapshot = read_run_json(reference, "config.json")
    if snapshot.pop("permutation_control", False) or snapshot.get("model") != "psnet":
        raise ConfigError("final training requires a non-permuted PSNet P1 run")
    if from_mapping(PSNetConfig, snapshot) != config:
        raise ConfigError("final configuration must match the reference P1 configuration")
    table = read_run_table(reference, "fold_metrics.csv")
    expected = {
        (r, f)
        for r in range(config.evaluation.p1.n_repeats)
        for f in range(config.evaluation.p1.n_splits)
    }
    actual = set(zip(table["repeat"], table["fold"], strict=True))
    if set(table.protocol) != {"p1"} or actual != expected or len(table) != len(expected):
        raise ConfigError("reference must contain every configured P1 fold exactly once")
    epochs = table.best_epoch.to_numpy(dtype=np.float64)
    if not np.isfinite(epochs).all() or not np.equal(epochs, np.floor(epochs)).all():
        raise ConfigError("reference best epochs must be finite integers")
    if not ((epochs >= 1) & (epochs <= config.training.max_epochs)).all():
        raise ConfigError("reference best epochs are outside the configured schedule")
    return int(np.median(epochs))


def run_final(
    paths: PathsConfig,
    config: PSNetConfig,
    reference: Path,
    *,
    device: str = "auto",
    log_level: str = "INFO",
) -> Path:
    """Fit all patties with the P1-selected duration and save a demonstration model."""
    epochs = select_final_epochs(reference, config)
    cache = open_cache(paths.cache_dir)
    environment = read_run_json(reference, "environment.json")
    if (
        environment["catalog_digest"] != cache.catalog.digest()
        or environment["cache_digest"] != cache.digest
    ):
        raise ConfigError("reference catalogue/cache does not match final training data")
    load_folds(reference / "splits.json", cache.catalog)
    source = make_source(cache, **asdict(config.source))
    model = PSNet(config, device)
    instrument = "hsi" if config.source.kind == "hsi_pixels" else config.source.kind
    run = RunWriter(create_run_dir(paths.runs_dir, f"psnet-{instrument}", "final"))
    run.write_text("config.yaml", yaml.safe_dump(asdict(config), sort_keys=False))
    run.write_json(
        "environment.json",
        capture_environment(
            {
                "catalog_digest": cache.catalog.digest(),
                "cache_digest": cache.digest,
                "reference_p1": str(reference.resolve()),
                "epochs": epochs,
                "reference_folds_digest": environment["folds_digest"],
            }
        ),
    )
    configure_logging(log_level, run.file("run.log"))
    try:
        report = train_final(model, source, cache.catalog, config.evaluation.base_seed, epochs)
        model.provenance["reference_p1"] = str(reference.resolve())
        model.provenance["cache_digest"] = cache.digest
        model.save(run.file("model.pt"))
        if report.log is not None:
            run.write_csv("training_log.csv", report.log)
        run.write_json("fit_details.json", {**model.provenance, "fit_seconds": report.seconds})
        run.write_text(
            "README.txt",
            "Final model fitted on all patties. Predictions and maps are "
            "demonstrations; use the reference P1 run for performance estimates.\n",
        )
        run.mark_done()
    finally:
        configure_logging(log_level)
    return run.path


def run_predict(
    paths: PathsConfig, checkpoint: Path, codes: Sequence[str] | None, *, device: str = "auto"
) -> Path:
    """Save checkpoint decisions without assigning an independent performance estimate."""
    if checkpoint.suffix == ".json":
        from data_in_beef.experiments.final_selection import predict_selected  # noqa: PLC0415

        return predict_selected(paths, checkpoint, codes, device)
    cache = open_cache(paths.cache_dir)
    model = PSNet.load(checkpoint, device)
    requested = tuple(codes) if codes is not None else cache.catalog.codes
    if (
        not requested
        or len(set(requested)) != len(requested)
        or not set(requested) <= set(cache.catalog.codes)
    ):
        raise ConfigError("prediction codes must be non-empty, unique and present in the catalogue")
    source = make_source(cache, **asdict(model.config.source))
    predictions = model.predict(requested, source)
    run = RunWriter(create_run_dir(paths.runs_dir, "psnet-hsi", "predict"))
    run.write_csv("predictions.csv", predictions.decisions())
    run.write_json(
        "environment.json",
        capture_environment(
            {
                "checkpoint": str(checkpoint.resolve()),
                "model_provenance": model.provenance,
                "catalog_digest": cache.catalog.digest(),
                "cache_digest": cache.digest,
                "performance_estimate": False,
            }
        ),
    )
    run.mark_done()
    return run.path
