"""Run PSNet evaluation and its E7 permutation control on saved patty folds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from data_in_beef.config import PathsConfig, Protocol, PSNetConfig
from data_in_beef.data.cache import open_cache
from data_in_beef.data.sources import make_source
from data_in_beef.errors import ConfigError
from data_in_beef.experiments.baselines import permuted_catalog
from data_in_beef.experiments.evaluate import run_evaluation
from data_in_beef.models.psnet import PSNet, resolve_device
from data_in_beef.splits import folds_digest, load_folds, make_folds, save_folds
from data_in_beef.training.trainer import train_fold
from data_in_beef.utils.logging_setup import configure_logging
from data_in_beef.utils.parallel import resolve_workers
from data_in_beef.utils.runs import RunWriter, create_run_dir

__all__ = ["psnet_variant", "run_psnet"]


def psnet_variant(training: Mapping[str, Any]) -> str:
    """Return the run-name prefix of a PSNet variant from its training settings.

    ``psnet`` regresses the level, ``psnet19`` classifies it (ADR-0018), and
    ``psnet19-d<weight>`` adds the level distance term (ADR-0019).
    """
    if training.get("level_output", "regression") != "classes":
        return "psnet"
    weight = float(training.get("level_distance_weight", 0.0))
    return f"psnet19-d{weight:g}" if weight > 0 else "psnet19"


def run_psnet(  # noqa: PLR0913 - explicit CLI options
    paths: PathsConfig,
    config: PSNetConfig,
    protocol: Protocol,
    *,
    device: str = "auto",
    repeats: int | None = None,
    permutation_control: bool = False,
    log_level: str = "INFO",
    workers: int | str = 1,
) -> Path:
    """Evaluate PSNet with saved folds, paired label permutation and full provenance."""
    selected_device = str(resolve_device(device))
    if protocol not in config.evaluation.protocols:
        raise ConfigError(f"protocol {protocol} is not enabled in the PSNet configuration")
    if repeats is not None and (
        protocol != "p1" or not 1 <= repeats <= config.evaluation.p1.n_repeats
    ):
        raise ConfigError("--repeats must select available P1 repeats")
    if permutation_control and protocol != "p1":
        raise ConfigError("E7 requires P1 repeat 0")
    cache = open_cache(paths.cache_dir)
    source = make_source(cache, **asdict(config.source))
    saved = paths.runs_dir / "splits" / f"{protocol}.json"
    if not saved.exists():
        save_folds(saved, make_folds(cache.catalog, protocol, config.evaluation), cache.catalog)
    folds = load_folds(saved, cache.catalog)
    expected = make_folds(cache.catalog, protocol, config.evaluation)
    if folds_digest(expected) != folds_digest(folds):
        raise ConfigError("saved folds disagree with requested settings; use a separate runs_dir")
    if repeats is not None:
        folds = [f for f in folds if f.repeat < repeats]
    catalog = cache.catalog
    mapping: dict[str, str] = {}
    if permutation_control:
        catalog, mapping = permuted_catalog(catalog, config.evaluation.base_seed)
        folds = [f for f in folds if f.repeat == 0]
    instrument = "hsi" if config.source.kind == "hsi_pixels" else config.source.kind
    variant = psnet_variant(asdict(config.training))
    name = f"{variant}-{instrument}" + ("-permuted" if permutation_control else "")
    run = RunWriter(create_run_dir(paths.runs_dir, name, protocol))
    snapshot: dict[str, Any] = {**asdict(config), "permutation_control": permutation_control}
    run.write_text("config.yaml", yaml.safe_dump(asdict(config), sort_keys=False))
    if mapping:
        run.write_json("permuted_labels.json", mapping)
    configure_logging(log_level, run.file("run.log"))
    try:
        run_evaluation(
            partial(PSNet, config, selected_device, train_fold),
            source,
            catalog,
            folds,
            run,
            base_seed=config.evaluation.base_seed,
            config=snapshot,
            n_boot=config.n_boot,
            task=config.training.task,
            save_models=True,
            save_instance_outputs=config.evaluation.save_instance_outputs,
            workers=resolve_workers(workers, len(folds), gpu=selected_device.startswith("cuda")),
            extra_environment={
                "cache_digest": cache.digest,
                "original_catalog_digest": cache.catalog.digest(),
                "split_source": str(saved),
                "permutation_control": permutation_control,
                "selected_device": selected_device,
            },
        )
    finally:
        configure_logging(log_level)
    return run.path
