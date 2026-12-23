"""One-factor sensitivity on inner validation only, with bounded data access."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.config import PathsConfig, PSNetConfig, TrainingConfig, from_mapping
from data_in_beef.data.cache import open_cache
from data_in_beef.data.sources import InstanceSource, SourceKind, make_source
from data_in_beef.errors import ConfigError, LeakageError
from data_in_beef.evaluation.reporting import SENSITIVITY_NOTE, summarise_sensitivity
from data_in_beef.models.psnet import PSNet, resolve_device
from data_in_beef.splits import folds_digest, load_folds, make_folds, save_folds
from data_in_beef.training.trainer import train_fold
from data_in_beef.training.validation import validation_components
from data_in_beef.utils.runs import RunWriter, capture_environment, create_run_dir
from data_in_beef.utils.seeding import derive_seed


@dataclass(frozen=True)
class InnerSource:
    """Reject every request for a patty outside the supplied inner split."""

    source: InstanceSource
    allowed: frozenset[str]

    @property
    def name(self) -> SourceKind:
        """Return the underlying representation name."""
        return self.source.name

    @property
    def wavelengths_nm(self) -> NDArray[np.float64]:
        """Return wavelengths, independent of patty measurements."""
        return self.source.wavelengths_nm

    def instances(self, code: str) -> NDArray[np.float32]:
        """Read an inner-training or validation patty; reject all others."""
        if code not in self.allowed:
            raise LeakageError(f"sensitivity cannot access outer-test patty {code}")
        return self.source.instances(code)

    def coords(self, code: str) -> None:
        """Sensitivity does not require spatial coordinates."""
        if code not in self.allowed:
            raise LeakageError(f"sensitivity cannot access outer-test patty {code}")


def sensitivity_configs(config: PSNetConfig) -> dict[str, PSNetConfig]:
    """Return the default and every predeclared one-at-a-time HSI setting."""
    if config.training.task != "multitask" or config.training.representation != "instances":
        raise ConfigError("S1 requires the primary multitask instance model")
    if config.training.level_output != "regression":
        raise ConfigError("S1 is defined for the level-regression PSNet (ADR-0018)")
    ranges = {
        "pixels_per_patty": (128, 512),
        "lr": (0.001, 0.004),
        "weight_decay": (0.00001, 0.001),
        "dropout": (0.1, 0.5),
        "label_smoothing": (0.0, 0.1),
        "level_loss_weight": (0.25, 1.0),
        "width_multiplier": (0.5, 2.0),
    }
    variants = {"default": config}
    for name, values in ranges.items():
        for value in values:
            variants[f"{name}={value}"] = replace(
                config,
                training=from_mapping(TrainingConfig, {**asdict(config.training), name: value}),
            )
    for window in (11, 21):
        variants[f"sg_window={window}"] = replace(
            config, preprocess=replace(config.preprocess, sg_window=window)
        )
    return variants


def run_sensitivity(paths: PathsConfig, config: PSNetConfig, device: str = "auto") -> Path:
    """Fit all S1 configurations on P1 repeat-zero inner folds without test inference."""
    selected_device = str(resolve_device(device))
    variants = sensitivity_configs(config)
    cache = open_cache(paths.cache_dir)
    source = make_source(cache, **asdict(config.source))
    folds = load_folds(paths.runs_dir / "splits/p1.json", cache.catalog)
    if folds_digest(folds) != folds_digest(make_folds(cache.catalog, "p1", config.evaluation)):
        raise ConfigError("S1 saved folds do not match the requested configuration")
    folds = [f for f in folds if f.repeat == 0]
    run = RunWriter(create_run_dir(paths.runs_dir, "sensitivity", "s1"))
    run.write_json("config.json", {name: asdict(value) for name, value in variants.items()})
    run.write_json(
        "environment.json",
        capture_environment(
            {
                "selected_device": selected_device,
                "cache_digest": cache.digest,
                "catalog_digest": cache.catalog.digest(),
            }
        ),
    )
    save_folds(run.file("splits.json"), folds, cache.catalog)
    rows = []
    for name, variant in variants.items():
        for fold in folds:
            bounded = InnerSource(source, frozenset(fold.train + fold.val))
            model = PSNet(variant, selected_device, train_fold)
            seed = derive_seed(config.evaluation.base_seed, fold.repeat, fold.fold)
            report = model.fit(fold, bounded, cache.catalog, seed)
            run.write_json(f"fit_details/{name}/{fold.key}.json", report.details)
            if report.log is not None:
                run.write_csv(f"logs/{name}/{fold.key}.csv", report.log)
            rows.append(
                {
                    "setting": name,
                    "fold": fold.fold,
                    "seed": seed,
                    "best_epoch": report.best_epoch,
                    "validation_loss": report.details["best_val_loss"],
                    **(
                        validation_components(
                            report.val_predictions, cache.catalog, variant.training.huber_delta
                        )
                        if report.val_predictions is not None
                        else {}
                    ),
                    "fit_seconds": report.seconds,
                }
            )
            run.write_csv("validation.csv", pd.DataFrame(rows))
    run.write_csv("summary.csv", summarise_sensitivity(pd.DataFrame(rows)))
    run.write_text(
        "README.md",
        "# Inner-validation sensitivity\n\n"
        "All predeclared settings use P1 repeat 0. No outer-test spectra or predictions "
        "were accessed. Scores describe inner-validation sensitivity; they are not "
        "independent performance estimates. Primary settings remain unchanged.\n\n"
        f"{SENSITIVITY_NOTE}\n",
    )
    run.mark_done()
    return run.path
