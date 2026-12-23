"""PSNet training on disjoint inner folds with fixed patty-level validation (04 section 6)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource, SourceKind
from data_in_beef.errors import LeakageError
from data_in_beef.models.base import FitReport
from data_in_beef.models.psnet import PSNet
from data_in_beef.spectra.augment import AugmentSettings, augment_batch
from data_in_beef.splits import Fold, validate_fold
from data_in_beef.training.losses import loss_terms
from data_in_beef.training.sampling import (
    EpochSpectra,
    sample_epoch,
    sample_mean_epoch,
    validation_indices,
)
from data_in_beef.training.state import EarlyStopping, fit_standardisation, learning_rate
from data_in_beef.training.validation import validation_scores
from data_in_beef.utils.seeding import seed_everything

__all__ = ["train_final", "train_fold"]

logger = logging.getLogger(__name__)


@dataclass
class _TrainingSource:
    """A bounded view containing only the already authorised training patties."""

    arrays: dict[str, NDArray[np.float32]]
    wavelengths_nm: NDArray[np.float64]
    name: SourceKind

    def instances(self, code: str) -> NDArray[np.float32]:
        return self.arrays[code]

    def coords(self, code: str) -> None:
        return None


def _train_epoch(
    model: PSNet,
    epoch: EpochSpectra,
    catalog: Catalog,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
) -> dict[str, float]:
    """Run one epoch; return the mean training loss and its type and level parts."""
    module = model.fitted_module()
    module.train()
    config = model.config.training
    proteins = np.asarray([int(catalog.patty(c).protein) for c in epoch.codes])
    levels = np.asarray([catalog.patty(c).level for c in epoch.codes], dtype=np.float32)
    losses = torch.zeros(3, device=model.device)
    for start in range(0, len(epoch.spectra), config.batch_size):
        stop = start + config.batch_size
        membership = epoch.patty_index[start:stop]
        batch = torch.from_numpy(epoch.spectra[start:stop])
        if model.device.type == "cuda":
            batch = batch.pin_memory()
        batch = batch.to(model.device, non_blocking=True)
        protein = torch.as_tensor(proteins[membership], dtype=torch.long, device=model.device)
        level = torch.as_tensor(levels[membership], device=model.device)
        if config.augment:
            batch = augment_batch(batch, AugmentSettings(), generator)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"
        ):
            logits, predicted = module(batch)
            terms = loss_terms(logits.float(), predicted.float(), protein, level, config)
        terms.total.backward()  # type: ignore[no-untyped-call]  # torch's backward is untyped
        optimizer.step()
        parts = torch.stack([terms.total, terms.type, terms.level]).detach()
        losses += parts * len(batch)
    total, type_loss, level_loss = (losses / len(epoch.spectra)).tolist()
    if not np.isfinite(total):
        raise RuntimeError("non-finite training loss")
    return {"train_loss": total, "train_type_loss": type_loss, "train_level_loss": level_loss}


def train_fold(
    model: PSNet, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int
) -> FitReport:
    """Fit only inner-training patties and restore the best validation epoch.

    Test spectra are never read. Independent seeded streams draw statistics,
    validation subsets and epoch pixels; torch augmentation has its own stream.
    Training labels always come from the supplied catalogue, including E7.
    """
    started = time.perf_counter()
    validate_fold(fold, catalog)
    if not fold.train or not fold.val:
        raise LeakageError("PSNet requires non-empty inner training and validation sets")
    seed_everything(seed)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    config = model.config.training
    training = _TrainingSource(
        {c: source.instances(c) for c in fold.train}, source.wavelengths_nm, source.name
    )
    statistics = training.arrays
    if config.representation == "patty_mean":
        statistics = {
            c: a.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            for c, a in statistics.items()
        }
    mean, scale, n_statistics = fit_standardisation(
        statistics, model.config.preprocess, streams[0], config.statistics_pixels
    )
    model.initialise(source, mean, scale)
    indices = validation_indices(source, fold.val, streams[1], max_pixels=config.validation_pixels)
    if config.representation == "patty_mean":
        indices = {c: np.arange(len(source.instances(c)), dtype=np.int64) for c in fold.val}
    validation = {c: source.instances(c)[indices[c]] for c in fold.val}
    module = model.fitted_module()
    optimizer = torch.optim.AdamW(
        module.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device=model.device).manual_seed(seed)
    stopper = EarlyStopping(config.patience)
    rows = []
    for epoch in range(config.max_epochs):
        epoch_started = time.perf_counter()
        lr = learning_rate(epoch, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        draw = (
            sample_mean_epoch(training, fold.train, streams[2], draws=config.mean_draws)
            if config.representation == "patty_mean"
            else sample_epoch(
                training,
                fold.train,
                streams[2],
                pixels_per_patty=config.pixels_per_patty,
                binning_p=config.binning_p if config.augment else 0,
                binning_sizes=config.binning_sizes,
                replace=config.sample_with_replacement,
            )
        )
        loss = _train_epoch(model, draw, catalog, optimizer, generator)
        scores = validation_scores(model.predict_arrays(validation), catalog, model)
        stop = stopper.update(epoch + 1, scores["val_loss"], module)
        rows.append(
            {
                "epoch": epoch + 1,
                "lr": lr,
                **loss,
                **scores,
                "seconds": time.perf_counter() - epoch_started,
            }
        )
        logger.info(
            "%s epoch %d: train %.4f, validation %.4f",
            fold.key,
            epoch + 1,
            loss["train_loss"],
            scores["val_loss"],
        )
        if stop:
            break
    stopper.restore(module)
    predictions = model.predict_arrays(validation)
    model.provenance = {
        "seed": seed,
        "fold": fold.to_dict(),
        "best_epoch": stopper.best_epoch,
        "best_val_loss": stopper.best_loss,
        "statistics_pixels": n_statistics,
        "statistics_codes": list(fold.train),
        "validation_indices": {c: v.tolist() for c, v in indices.items()},
        "device": str(model.device),
        "precision": "bf16" if model.device.type == "cuda" else "fp32",
    }
    return FitReport(
        time.perf_counter() - started,
        predictions,
        stopper.best_epoch,
        pd.DataFrame(rows),
        dict(model.provenance),
    )


def train_final(
    model: PSNet, source: InstanceSource, catalog: Catalog, seed: int, epochs: int
) -> FitReport:
    """Fit all patties for a previously selected epoch count, with no validation.

    Keep the original learning-rate schedule and truncate it at ``epochs``.
    This model has no independent performance estimate; use the reference P1 run.
    """
    started = time.perf_counter()
    config = model.config.training
    if not 1 <= epochs <= config.max_epochs:
        raise ValueError("final epoch count must be within the original schedule")
    seed_everything(seed)
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    training = _TrainingSource(
        {c: source.instances(c) for c in catalog.codes}, source.wavelengths_nm, source.name
    )
    statistics = training.arrays
    if config.representation == "patty_mean":
        statistics = {
            c: a.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
            for c, a in statistics.items()
        }
    mean, scale, n_statistics = fit_standardisation(
        statistics, model.config.preprocess, streams[0], config.statistics_pixels
    )
    model.initialise(source, mean, scale)
    module = model.fitted_module()
    optimizer = torch.optim.AdamW(
        module.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    generator = torch.Generator(device=model.device).manual_seed(seed)
    rows = []
    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        lr = learning_rate(epoch, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        draw = (
            sample_mean_epoch(training, catalog.codes, streams[2], draws=config.mean_draws)
            if config.representation == "patty_mean"
            else sample_epoch(
                training,
                catalog.codes,
                streams[2],
                pixels_per_patty=config.pixels_per_patty,
                binning_p=config.binning_p if config.augment else 0,
                binning_sizes=config.binning_sizes,
                replace=config.sample_with_replacement,
            )
        )
        loss = _train_epoch(model, draw, catalog, optimizer, generator)
        rows.append(
            {
                "epoch": epoch + 1,
                "lr": lr,
                **loss,
                "seconds": time.perf_counter() - epoch_started,
            }
        )
        logger.info("final epoch %d/%d: train %.4f", epoch + 1, epochs, loss["train_loss"])
    module.eval()
    model.provenance = {
        "final_model": True,
        "epochs": epochs,
        "seed": seed,
        "statistics_pixels": n_statistics,
        "statistics_codes": list(catalog.codes),
        "catalog_digest": catalog.digest(),
        "device": str(model.device),
        "precision": "bf16" if model.device.type == "cuda" else "fp32",
    }
    return FitReport(
        time.perf_counter() - started,
        best_epoch=epochs,
        log=pd.DataFrame(rows),
        details=dict(model.provenance),
    )
