"""Replay completed P1 checkpoints for the predeclared A5 aggregation ablation."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data_in_beef.config import AggregationConfig, PathsConfig, PSNetConfig, from_mapping
from data_in_beef.data.cache import open_cache
from data_in_beef.data.sources import make_source
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.ablation_reporting import verify_mean_replay, write_aggregation_report
from data_in_beef.experiments.evaluate import prediction_rows
from data_in_beef.inference import AGGREGATIONS, aggregate_variants
from data_in_beef.models.psnet import PSNet, resolve_device
from data_in_beef.splits import folds_digest, load_folds, make_folds, save_folds
from data_in_beef.utils.runs import (
    RunWriter,
    capture_environment,
    create_run_dir,
    read_run_json,
    read_run_table,
)
from data_in_beef.utils.seeding import derive_seed, seed_everything

logger = logging.getLogger(__name__)


def run_aggregation(
    paths: PathsConfig,
    config: AggregationConfig,
    reference: Path,
    *,
    device: str = "auto",
) -> Path:
    """Replay every P1 fold once and report all A5 rules, with provenance checks."""
    snapshot = read_run_json(reference, "config.json")
    if (
        snapshot.pop("permutation_control", None) is not False
        or snapshot.get("model") != "psnet"
        or snapshot.get("training", {}).get("level_output", "regression") != "regression"
    ):
        raise ConfigError("A5 requires an unpermuted, level-regression PSNet P1 run")
    original_config = from_mapping(PSNetConfig, snapshot)
    environment = read_run_json(reference, "environment.json")
    original = read_run_table(reference, "predictions.csv")
    if set(original.protocol) != {"p1"}:
        raise ConfigError("A5 requires a P1 reference")
    cache = open_cache(paths.cache_dir)
    if (
        environment["cache_digest"] != cache.digest
        or environment["catalog_digest"] != cache.catalog.digest()
    ):
        raise ConfigError("A5 cache/catalogue differs from reference")
    folds = load_folds(reference / "splits.json", cache.catalog)
    if folds_digest(folds) != folds_digest(
        make_folds(cache.catalog, "p1", original_config.evaluation)
    ):
        raise ConfigError("A5 requires every configured P1 fold")
    seed_everything(original_config.evaluation.base_seed)
    selected_device = str(resolve_device(device))
    if selected_device != environment.get("selected_device"):
        raise ConfigError("A5 must use the reference device type to verify mean replay")
    source = make_source(cache, **asdict(original_config.source))
    run = RunWriter(create_run_dir(paths.runs_dir, "psnet-aggregation", "p1"))
    run.write_json("config.json", asdict(config))
    run.write_text("config.yaml", yaml.safe_dump(asdict(config), sort_keys=False))
    run.write_json("reference_config.json", snapshot)
    save_folds(run.file("splits.json"), folds, cache.catalog)
    run.write_json(
        "environment.json",
        capture_environment(
            {
                "reference_run": str(reference.resolve()),
                "reference_git_commit": environment.get("git_commit"),
                "cache_digest": cache.digest,
                "catalog_digest": cache.catalog.digest(),
                "folds_digest": folds_digest(folds),
                "selected_device": selected_device,
                "source": source.name,
                "retrained": False,
                "logits": "raw_checkpoint_outputs",
            }
        ),
    )
    records: dict[str, list[pd.DataFrame]] = {method: [] for method in AGGREGATIONS}
    provenance = []
    for index, fold in enumerate(folds):
        seed_everything(derive_seed(original_config.evaluation.base_seed, fold.repeat, fold.fold))
        checkpoint = reference / "models" / f"r{fold.repeat}_f{fold.fold}.pt"
        model = PSNet.load(checkpoint, selected_device)
        expected_fold = fold.to_dict()
        if model.config != original_config or model.provenance.get("fold") != expected_fold:
            raise ConfigError(f"{fold.key}: checkpoint configuration or fold provenance differs")
        if model.provenance.get("statistics_codes") != list(fold.train) or not np.array_equal(
            model.wavelengths_nm, source.wavelengths_nm
        ):
            raise ConfigError(f"{fold.key}: checkpoint statistics/wavelengths differ")
        arrays = [source.instances(code) for code in fold.test]
        counts = np.asarray([len(a) for a in arrays], dtype=np.int32)
        proba, levels, logits = model.raw_outputs_with_logits(np.concatenate(arrays))
        variants = aggregate_variants(fold.test, counts, proba, levels, logits)
        for method, predictions in variants.items():
            records[method].append(prediction_rows(predictions, fold, cache.catalog))
        selected = original[(original["repeat"] == fold.repeat) & (original["fold"] == fold.fold)]
        difference = verify_mean_replay(selected, records["mean"][-1])
        provenance.append(
            {
                "fold": fold.key,
                "checkpoint": str(checkpoint.resolve()),
                "max_absolute_mean_replay_difference": difference,
            }
        )
        logger.info("A5 %s (%d/%d): mean replay verified", fold.key, index + 1, len(folds))
    tables = {method: pd.concat(parts, ignore_index=True) for method, parts in records.items()}
    verify_mean_replay(original, tables["mean"])
    write_aggregation_report(
        run, tables, n_boot=config.n_boot, seed=original_config.evaluation.base_seed
    )
    run.write_json(
        "replay_checks.json", {"folds": provenance, "reference": str(reference.resolve())}
    )
    run.mark_done()
    return run.path
