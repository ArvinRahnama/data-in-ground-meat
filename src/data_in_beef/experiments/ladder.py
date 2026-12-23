"""Ordered improvement-rung evaluation and fresh confirmation split generation."""

from __future__ import annotations

import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

from data_in_beef.config import PathsConfig, Protocol, PSNetConfig
from data_in_beef.data.cache import open_cache
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource, make_source
from data_in_beef.errors import ConfigError, LeakageError
from data_in_beef.experiments.evaluate import ModelFactory, run_evaluation
from data_in_beef.models.base import FitReport
from data_in_beef.models.psnet import resolve_device
from data_in_beef.models.psnet_ensemble import PSNetEnsemble
from data_in_beef.models.psnet_mil import PSNetMIL
from data_in_beef.splits import (
    Fold,
    folds_digest,
    load_folds,
    make_confirmation_folds,
    make_folds,
    save_folds,
)
from data_in_beef.training.mil import train_attention
from data_in_beef.training.trainer import train_fold
from data_in_beef.utils.logging_setup import configure_logging
from data_in_beef.utils.parallel import resolve_workers
from data_in_beef.utils.runs import RunWriter, create_run_dir, read_run_json


def confirmation_folds(catalog: Catalog, config: PSNetConfig, protocol: Protocol) -> list[Fold]:
    """Generate P1 repeats 5–9 or P2 seeds 10–19 without changing the original design."""
    if protocol not in ("p1", "p2"):
        raise ConfigError("confirmation is defined for P1 and P2")
    return make_confirmation_folds(catalog, protocol, config.evaluation)


class _RungReplay(PSNetEnsemble):
    """Restore the R1 ensemble; R2 adds binned inference, R3 an attention member.

    ``binned`` comes from the rung's setup (ADR-0014): R2 always bins, and R3 bins only
    when its base configuration (the better of R1 and R2 on inner validation) does.
    """

    def __init__(
        self, config: PSNetConfig, device: str, reference: Path, rung: str, binned: bool
    ) -> None:
        super().__init__(config, device)
        self.reference, self.rung, self.binned_setup = reference, rung, binned

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        started = time.perf_counter()
        previous = PSNetEnsemble.load(
            self.reference / f"models/r{fold.repeat}_f{fold.fold}.pt", self.device
        )
        if previous.provenance.get("fold") != fold.to_dict() or previous.config != self.config:
            raise LeakageError(
                "ladder checkpoint fold/configuration differs from the requested run"
            )
        self.members = previous.members
        self.provenance = dict(previous.provenance)
        self.binned = self.binned_setup
        log, best_epoch = None, None
        if self.rung == "R3":
            attention = PSNetMIL(self.members[0])
            report = train_attention(attention, fold, source, catalog, seed + 30_000)
            self.members[0] = attention
            log, best_epoch = report.log, report.best_epoch
        self.provenance.update(
            {
                "rung": self.rung,
                "binned": self.binned,
                "reference": str(self.reference.resolve()),
                "members": [m.provenance for m in self.members],
            }
        )
        return FitReport(
            time.perf_counter() - started,
            self.predict(fold.val, source),
            best_epoch,
            log,
            self.provenance,
        )


def run_ladder_rung(  # noqa: PLR0912, PLR0913 - explicit frozen rung specification
    paths: PathsConfig,
    config: PSNetConfig,
    protocol: Protocol,
    rung: str,
    *,
    trigger: dict[str, Any],
    reference: Path | None = None,
    binned: bool = True,
    confirmation: bool = False,
    device: str = "auto",
    workers: int | str = 1,
) -> Path:
    """Run R1–R3 only after a recorded missed target; R4 uses inner-weight fusion."""
    if rung not in ("R1", "R2", "R3") or not trigger.get("missed"):
        raise ConfigError("a supported rung and recorded missed targets are required")
    if config.training.level_output != "regression":
        raise ConfigError("the ladder is defined for the level-regression PSNet (ADR-0018)")
    selected_device = str(resolve_device(device))
    cache = open_cache(paths.cache_dir)
    source = make_source(cache, **asdict(config.source))
    if confirmation:
        folds = confirmation_folds(cache.catalog, config, protocol)
        split_path = paths.runs_dir / "splits" / f"confirmation-{protocol}.json"
    else:
        folds = make_folds(cache.catalog, protocol, config.evaluation)
        split_path = paths.runs_dir / "splits" / f"{protocol}.json"
    if split_path.exists():
        saved = load_folds(split_path, cache.catalog)
        if folds_digest(saved) != folds_digest(folds):
            raise ConfigError("ladder split configuration disagrees with saved folds")
        folds = saved
    else:
        save_folds(split_path, folds, cache.catalog)
    factory: ModelFactory
    if rung != "R1":
        if reference is None:
            raise ConfigError("R2/R3 replay the completed R1 ensemble of the same folds")
        previous = read_run_json(reference, "config.json")
        if previous.get("rung") != "R1" or bool(previous.get("confirmation")) != confirmation:
            raise ConfigError("R2/R3 must replay an R1 run of the same confirmation phase")
        if rung == "R2" and not binned:
            raise ConfigError("R2 is defined as binned test-time inference")
        if folds_digest(load_folds(reference / "splits.json", cache.catalog)) != folds_digest(
            folds
        ):
            raise ConfigError("ladder reference splits differ")
        factory = partial(_RungReplay, config, selected_device, reference, rung, binned)
    else:
        factory = partial(PSNetEnsemble, config, selected_device, train_fold)
    name = f"ladder-{rung.lower()}-{source.name}" + ("-confirmation" if confirmation else "")
    run = RunWriter(create_run_dir(paths.runs_dir, name, protocol))
    configure_logging("INFO", run.file("run.log"))
    snapshot = {
        **asdict(config),
        "model": "psnet_ensemble",
        "rung": rung,
        "binned": rung != "R1" and binned,
        "confirmation": confirmation,
        "trigger": trigger,
        "permutation_control": False,
    }
    try:
        run_evaluation(
            factory,
            source,
            cache.catalog,
            folds,
            run,
            base_seed=config.evaluation.base_seed,
            config=snapshot,
            n_boot=config.n_boot,
            save_models=True,
            workers=resolve_workers(workers, len(folds), gpu=selected_device.startswith("cuda")),
            extra_environment={
                "cache_digest": cache.digest,
                "selected_device": selected_device,
                "split_source": str(split_path),
            },
        )
    finally:
        configure_logging("INFO")
    return run.path
