"""Patty-level inner-validation loss and scores of a PSNet (04 sections 6 and 16)."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from data_in_beef.config import TrainingConfig
from data_in_beef.data.catalog import Catalog
from data_in_beef.domain import LEVELS, Protein
from data_in_beef.models.base import PattyPredictions
from data_in_beef.models.psnet import PSNet
from data_in_beef.training.losses import level_targets, masked_huber_loss

__all__ = ["validation_components", "validation_loss", "validation_scores"]

_FLOOR = 1e-12


def _level_term(
    predictions: PattyPredictions, protein: Tensor, levels: Tensor, config: TrainingConfig
) -> Tensor:
    if predictions.level_proba is None:
        target, mask = level_targets(protein, levels)
        predicted = torch.from_numpy(predictions.level_by_protein)
        return masked_huber_loss(predicted, target, mask, delta=config.huber_delta)
    # Level classes: -log p(level | true protein), plus the weighted cumulative distance;
    # controls count as zero (ADR-0018, ADR-0019).
    rows = np.flatnonzero(protein.numpy() != int(Protein.CONTROL))
    columns = protein.numpy()[rows] - 1
    classes = levels.numpy()[rows].astype(np.int64) - 1
    proba = np.clip(predictions.level_proba[rows, columns, classes], _FLOOR, None)
    loss = float(-np.log(proba).sum() / len(protein))
    if config.level_distance_weight > 0:
        cumulative = predictions.level_proba[rows, columns].cumsum(axis=1)
        reached = np.arange(len(LEVELS)) >= classes[:, None]
        distance = float(np.square(cumulative - reached).sum() / len(protein))
        loss += config.level_distance_weight * distance
    return torch.tensor(loss, dtype=torch.float64)


def _terms(
    predictions: PattyPredictions, catalog: Catalog, config: TrainingConfig
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the total, type and level validation losses, without label smoothing."""
    protein = torch.tensor([int(catalog.patty(c).protein) for c in predictions.codes])
    levels = torch.tensor([float(catalog.patty(c).level) for c in predictions.codes])
    proba = torch.from_numpy(predictions.type_proba)
    type_loss = F.nll_loss(proba.clamp_min(_FLOOR).log(), protein)
    level_loss = _level_term(predictions, protein, levels, config)
    total = (
        type_loss
        if config.task == "type"
        else level_loss
        if config.task == "level"
        else type_loss + config.level_loss_weight * level_loss
    )
    return total, type_loss, level_loss


def validation_loss(predictions: PattyPredictions, catalog: Catalog, model: PSNet) -> float:
    """Patty-averaged type NLL plus the weighted level loss, without label smoothing."""
    return float(_terms(predictions, catalog, model.config.training)[0])


def _mean_recall(true: NDArray[np.int64], correct: NDArray[np.bool_]) -> float:
    return float(np.mean([float(correct[true == k].mean()) for k in np.unique(true)]))


def validation_scores(
    predictions: PattyPredictions, catalog: Catalog, model: PSNet
) -> dict[str, float]:
    """Return the validation columns of the training log for one epoch.

    ``val_loss`` drives early stopping; the other columns only describe the epoch:

    * ``val_type_loss``, ``val_level_loss``: the two parts of ``val_loss``;
    * ``val_type_accuracy``: balanced accuracy of the protein type;
    * ``val_level_accuracy``: share of protein patties whose level class (1-6 %) is right,
      read from the output of their true protein, so typing errors do not count;
    * ``val_cell_accuracy``: balanced accuracy of type and level class together.

    Regression levels are rounded to the nearest class. Columns of an absent head are NaN.
    """
    config = model.config.training
    total, type_loss, level_loss = _terms(predictions, catalog, config)
    protein = np.asarray([int(catalog.patty(c).protein) for c in predictions.codes], dtype=np.int64)
    level = np.asarray([catalog.patty(c).level for c in predictions.codes], dtype=np.int64)
    type_correct = predictions.type_proba.argmax(axis=1) == protein
    control = protein == int(Protein.CONTROL)
    own = predictions.level_by_protein[np.arange(len(protein)), np.maximum(protein - 1, 0)]
    level_correct = np.clip(np.rint(own), LEVELS[0], LEVELS[-1]) == level
    cell = protein * (len(LEVELS) + 1) + level
    absent = float("nan")
    has_type, has_level = config.task != "level", config.task != "type"
    return {
        "val_loss": float(total),
        "val_type_loss": float(type_loss) if has_type else absent,
        "val_level_loss": float(level_loss) if has_level else absent,
        "val_type_accuracy": _mean_recall(protein, type_correct) if has_type else absent,
        "val_level_accuracy": (
            float(level_correct[~control].mean()) if has_level and (~control).any() else absent
        ),
        "val_cell_accuracy": (
            _mean_recall(cell, type_correct & (control | level_correct))
            if has_type and has_level
            else absent
        ),
    }


def validation_components(
    predictions: PattyPredictions, catalog: Catalog, huber_delta: float
) -> dict[str, float]:
    """Return λ-independent inner-validation scores of one fitted model."""
    protein = np.asarray([int(catalog.patty(c).protein) for c in predictions.codes], dtype=np.int64)
    levels = torch.tensor([float(catalog.patty(c).level) for c in predictions.codes])
    target, mask = level_targets(torch.from_numpy(protein), levels)
    proba = np.clip(predictions.type_proba[np.arange(len(protein)), protein], _FLOOR, None)
    huber = masked_huber_loss(
        torch.from_numpy(predictions.level_by_protein), target, mask, delta=huber_delta
    )
    return {
        "type_nll": float(-np.log(proba).mean()),
        "level_huber": float(huber),
        "t1_balanced_accuracy": _mean_recall(
            protein, predictions.type_proba.argmax(axis=1) == protein
        ),
    }
