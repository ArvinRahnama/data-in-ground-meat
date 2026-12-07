"""Run the E1 baseline suite and the E7 label-permutation control on saved folds."""

from __future__ import annotations

import dataclasses
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from data_in_beef.config import BaselineConfig, PathsConfig, Protocol
from data_in_beef.data.cache import open_cache
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import make_source
from data_in_beef.errors import ConfigError
from data_in_beef.experiments.evaluate import run_evaluation
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.splits import (
    folds_digest,
    load_folds,
    make_confirmation_folds,
    make_folds,
    save_folds,
)
from data_in_beef.utils.logging_setup import configure_logging
from data_in_beef.utils.parallel import resolve_workers
from data_in_beef.utils.runs import RunWriter, create_run_dir

__all__ = ["permuted_catalog", "run_baselines"]


def permuted_catalog(catalog: Catalog, seed: int) -> tuple[Catalog, dict[str, str]]:
    """Shuffle paired protein/level targets while preserving physical identities and days."""
    donors = np.random.default_rng(seed).permutation(len(catalog))
    patties = tuple(
        dataclasses.replace(
            p, protein=catalog.patties[int(i)].protein, level=catalog.patties[int(i)].level
        )
        for p, i in zip(catalog.patties, donors, strict=True)
    )
    mapping = {
        p.code: catalog.patties[int(i)].code for p, i in zip(catalog.patties, donors, strict=True)
    }
    return Catalog(patties, catalog.n_pixels), mapping


def run_baselines(  # noqa: PLR0913, PLR0912 - CLI options and split provenance gates
    paths: PathsConfig,
    config: BaselineConfig,
    protocol: Protocol,
    *,
    repeats: int | None = None,
    permutation_control: bool = False,
    log_level: str = "INFO",
    confirmation: bool = False,
    workers: int | str = 1,
) -> list[Path]:
    """Evaluate every requested baseline, recording configuration, split and label provenance."""
    if protocol not in config.evaluation.protocols:
        raise ConfigError(f"protocol {protocol} is not enabled in the baseline configuration")
    if repeats is not None and (protocol != "p1" or repeats < 1):
        raise ConfigError("--repeats must be positive and applies only to P1")
    if permutation_control and protocol != "p1":
        raise ConfigError("E7 requires P1 repeat 0")
    cache = open_cache(paths.cache_dir)
    source = make_source(cache, **dataclasses.asdict(config.source))
    if confirmation and (protocol == "p3" or permutation_control or repeats is not None):
        raise ConfigError("confirmation requires complete, unpermuted P1 or P2")
    expected = (
        make_confirmation_folds(cache.catalog, protocol, config.evaluation)
        if confirmation
        else make_folds(cache.catalog, protocol, config.evaluation)
    )
    saved = paths.runs_dir / "splits" / f"{'confirmation-' if confirmation else ''}{protocol}.json"
    if not saved.exists():
        save_folds(saved, expected, cache.catalog)
    folds = load_folds(saved, cache.catalog)
    # Validate the requested design before creating a run; fitting uses only loaded folds.
    if folds_digest(expected) != folds_digest(folds):
        raise ConfigError(
            "saved folds disagree with requested evaluation settings; use a separate runs_dir"
        )
    expected_repeats = (
        config.evaluation.p1.n_repeats if protocol == "p1" else config.evaluation.p2.n_seeds
    )
    if repeats is not None and repeats > expected_repeats:
        raise ConfigError("--repeats exceeds saved repeats")
    if repeats is not None:
        folds = [f for f in folds if f.repeat < repeats]
    catalog = cache.catalog
    mapping: dict[str, str] = {}
    if permutation_control:
        catalog, mapping = permuted_catalog(catalog, config.evaluation.base_seed)
        folds = [f for f in folds if f.repeat == 0]
    results = []
    for kind in ("b1",) if permutation_control else config.models:
        instrument = "hsi" if config.source.kind == "hsi_mean" else config.source.kind
        name = f"{kind}-{instrument}" + ("-permuted" if permutation_control else "")
        if confirmation:
            name += "-confirmation"
        run = RunWriter(create_run_dir(paths.runs_dir, name, protocol))
        configure_logging(log_level, run.file("run.log"))
        snapshot: dict[str, Any] = {
            **dataclasses.asdict(config),
            "model": kind,
            "permutation_control": permutation_control,
        }
        if confirmation:
            snapshot["confirmation"] = True
        run.write_text("config.yaml", yaml.safe_dump(snapshot, sort_keys=False))
        if mapping:
            run.write_json("permuted_labels.json", mapping)
        try:
            run_evaluation(
                partial(BaselineModel, kind, config),
                source,
                catalog,
                folds,
                run,
                base_seed=config.evaluation.base_seed,
                config=snapshot,
                n_boot=config.n_boot,
                save_models=True,
                workers=resolve_workers(workers, len(folds), gpu=False),
                extra_environment={
                    "cache_digest": cache.digest,
                    "original_catalog_digest": cache.catalog.digest(),
                    "split_source": str(saved),
                    "permutation_control": permutation_control,
                },
            )
        finally:
            configure_logging(log_level)
        results.append(run.path)
    return results
