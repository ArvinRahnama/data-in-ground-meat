"""All-patty selected-rung bundles with durations fixed by confirmation validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.config import BaselineConfig, PathsConfig, PSNetConfig, SourceConfig
from data_in_beef.data.cache import open_cache
from data_in_beef.data.sources import make_source
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.models.base import PattyPredictions
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.models.psnet import PSNet
from data_in_beef.models.psnet_ensemble import PSNetEnsemble
from data_in_beef.models.psnet_mil import PSNetMIL
from data_in_beef.splits import Fold, load_folds
from data_in_beef.training.mil import train_attention
from data_in_beef.training.trainer import train_final
from data_in_beef.utils.runs import RunWriter, capture_environment, create_run_dir, read_run_json


def run_selected_final(  # noqa: PLR0913, PLR0915 - explicit selected setup and provenance
    paths: PathsConfig,
    config: PSNetConfig,
    steps: Sequence[dict[str, Any]],
    instrument: str,
    *,
    device: str = "auto",
    setup: dict[str, Any] | None = None,
) -> Path:
    """Fit the selected method on all patties, without reporting new scores.

    ``setup`` is the selected rung's recorded configuration (ADR-0014). Without it the
    former cumulative ladder is assumed: R2+ bin, R3+ add attention, R4 stacks.
    """
    if not steps or steps[0]["rung"] != "R1":
        raise ConfigError("final selection requires its complete confirmation chain")
    cache = open_cache(paths.cache_dir)
    source = make_source(cache, **asdict(config.source))
    reference = Path(steps[0][instrument]["p1"])
    folds = load_folds(reference / "splits.json", cache.catalog)
    if {f.repeat for f in folds} != set(range(5, 10)):
        raise ConfigError("selected final durations require fresh confirmation folds")
    details = [read_run_json(reference, f"fit_details/{f.key}.json") for f in folds]
    epochs = [
        int(np.median([d["members"][member]["best_epoch"] for d in details])) for member in range(5)
    ]
    ensemble = PSNetEnsemble(config, device)
    logs = []
    for member, duration in enumerate(epochs, 1):
        model = PSNet(config, device)
        report = train_final(
            model, source, cache.catalog, config.evaluation.base_seed + 100 * member, duration
        )
        ensemble.members.append(model)
        if report.log is not None:
            logs.append(report.log.assign(member=member, stage="encoder"))
    rung = steps[-1]["rung"]
    if setup is None:
        setup = {"binned": rung != "R1", "attention": rung in ("R3", "R4"), "stack": rung == "R4"}
    ensemble.binned = bool(setup["binned"])
    if setup["attention"]:
        attention_reference = Path(next(s for s in steps if s["rung"] == "R3")[instrument]["p1"])
        attention_epochs = int(
            np.median(
                [
                    read_run_json(attention_reference, f"fit_details/{f.key}.json")["members"][0][
                        "attention_best_epoch"
                    ]
                    for f in folds
                ]
            )
        )
        attention = PSNetMIL(ensemble.members[0])
        full_fold = Fold("p1", 0, 0, tuple(cache.catalog.codes), (), ())
        report = train_attention(
            attention,
            full_fold,
            source,
            cache.catalog,
            config.evaluation.base_seed + 30_000,
            final_epochs=attention_epochs,
        )
        ensemble.members[0] = attention
        if report.log is not None:
            logs.append(report.log.assign(member=1, stage="attention"))
    ensemble.provenance = {
        "final_model": True,
        "rung": rung,
        "reference_p1": str(Path(steps[-1][instrument]["p1"]).resolve()),
        "statistics_codes": list(cache.catalog.codes),
        "epochs_by_member": epochs,
        "catalog_digest": cache.catalog.digest(),
        "cache_digest": cache.digest,
    }
    run = RunWriter(
        create_run_dir(paths.runs_dir, f"selected-{rung.lower()}-{instrument}", "final")
    )
    ensemble.save(run.file("ensemble.pt"))
    baseline_source = SourceConfig(kind="hsi_mean" if instrument == "hsi" else "micronir_mean")
    baseline_config = BaselineConfig(
        source=baseline_source,
        sg_window=15 if instrument == "hsi" else 7,
        calibration="temperature",
    )
    mean_source = make_source(cache, **asdict(baseline_source))
    full_fold = Fold("p1", 0, 0, tuple(cache.catalog.codes), (), ())
    for kind in ("b1", "b2", "rh"):
        baseline = BaselineModel(kind, baseline_config)
        report = baseline.fit(full_fold, mean_source, cache.catalog, config.evaluation.base_seed)
        baseline.save(run.file(f"{kind}.pkl"))
        run.write_json(f"{kind}_fit.json", report.details)
    weight = 1.0
    if setup["stack"]:
        selected = read_run_json(Path(steps[-1][instrument]["p1"]), "weights.json")["folds"]
        weight = float(np.median([f["weight_a"] for f in selected]))
    bundle = {
        "model": "selected_psnet",
        "rung": rung,
        "setup": setup,
        "ensemble": "ensemble.pt",
        "baseline": "b1.pkl",
        "baseline_source": asdict(baseline_source),
        "weight": weight,
        "weight_rule": "median confirmation-fold inner-selected weight",
        "performance_estimate": False,
        "provenance": ensemble.provenance,
    }
    run.write_json("bundle.json", bundle)
    run.write_json("environment.json", capture_environment(ensemble.provenance))
    run.write_csv("training_log.csv", pd.concat(logs, ignore_index=True))
    run.write_text(
        "README.md",
        f"# Final selected method\n\nAll models use all {len(cache.catalog)} patties. "
        "Use the confirmation runs for performance estimates. Member durations and "
        "the stacking weight are medians of confirmation-fold inner-validation selections. "
        "The three reference models are included for the protocol's recommendation rule. "
        f"\n\n{AUDIT_CAVEAT}\n",
    )
    run.mark_done()
    return run.path


def predict_selected(
    paths: PathsConfig, checkpoint: Path, codes: Sequence[str] | None, device: str
) -> Path:
    """Predict with a completed selected-rung bundle without assigning performance scores."""
    bundle = read_run_json(checkpoint.parent, checkpoint.name)
    if bundle.get("model") != "selected_psnet":
        raise ConfigError("unsupported final bundle")
    cache = open_cache(paths.cache_dir)
    if bundle["provenance"]["cache_digest"] != cache.digest:
        raise ConfigError("final bundle cache does not match prediction data")
    requested = tuple(codes) if codes is not None else cache.catalog.codes
    if (
        not requested
        or len(set(requested)) != len(requested)
        or not set(requested) <= set(cache.catalog.codes)
    ):
        raise ConfigError("prediction codes must be known, unique and non-empty")
    ensemble = PSNetEnsemble.load(checkpoint.parent / bundle["ensemble"], device)
    source = make_source(cache, **asdict(ensemble.config.source))
    result = ensemble.predict(requested, source)
    weight = float(bundle["weight"])
    if weight != 1:
        baseline = BaselineModel.load(checkpoint.parent / bundle["baseline"])
        other = baseline.predict(requested, make_source(cache, **bundle["baseline_source"]))
        result = PattyPredictions(
            result.codes,
            weight * result.type_proba + (1 - weight) * other.type_proba,
            weight * result.level_by_protein + (1 - weight) * other.level_by_protein,
            result.n_instances,
        )
    run = RunWriter(create_run_dir(paths.runs_dir, "selected-method", "predict"))
    run.write_csv("predictions.csv", result.decisions())
    run.write_json(
        "environment.json", {"bundle": str(checkpoint.resolve()), "performance_estimate": False}
    )
    run.mark_done()
    return run.path
