"""Protein-masked level losses and the PSNet objectives (04 sections 5 and 16)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from data_in_beef.config import TrainingConfig
from data_in_beef.domain import LEVEL_PROTEINS, LEVELS, PROTEINS, Protein

__all__ = [
    "LossTerms",
    "level_class_loss",
    "level_distance_loss",
    "level_targets",
    "loss_terms",
    "masked_huber_loss",
    "multitask_loss",
]


def level_targets(protein: Tensor, level_pct: Tensor) -> tuple[Tensor, Tensor]:
    """Construct level targets and supervision masks on the input device.

    Parameters
    ----------
    protein : (batch,) int64 tensor
        Class indices in the order C, PP, SP, CP.
    level_pct : (batch,) floating-point tensor
        Patty inclusion levels, percent w/w.

    Returns
    -------
    target : (batch, 3) floating-point tensor
        Zero on controls; the true level on the matching protein output.
    mask : (batch, 3) bool tensor
        All outputs on controls, only the matching output on protein patties.
    """
    if protein.ndim != 1 or level_pct.shape != protein.shape or protein.numel() == 0:
        raise ValueError("protein and level_pct must have matching non-empty (batch,) shapes")
    if protein.dtype != torch.long or not level_pct.is_floating_point():
        raise ValueError("protein must be int64 and level_pct must be floating point")
    if protein.device != level_pct.device:
        raise ValueError("protein and level_pct must be on the same device")
    onehot = F.one_hot(protein, num_classes=len(PROTEINS))[:, 1:].bool()
    controls = protein == int(Protein.CONTROL)
    mask = onehot | controls.unsqueeze(-1)
    target = onehot.to(level_pct.dtype) * level_pct.unsqueeze(-1)
    return target, mask


def masked_huber_loss(
    predicted: Tensor, target: Tensor, mask: Tensor, *, delta: float = 1.0
) -> Tensor:
    """Average Huber loss over supervised entries across the whole batch.

    ``predicted`` and ``target`` are floating-point (batch, 3) levels in percent
    w/w, and ``mask`` is bool with the same shape. Controls contribute three
    entries; protein patties contribute one. The result is a scalar tensor.
    """
    if predicted.ndim != 2 or predicted.shape[1] != len(LEVEL_PROTEINS):  # noqa: PLR2004
        raise ValueError("level predictions must have shape (batch, 3)")
    if target.shape != predicted.shape or mask.shape != predicted.shape:
        raise ValueError("level prediction, target and mask shapes must match")
    if mask.dtype != torch.bool or not bool(mask.any()):
        raise ValueError("mask must be boolean and contain at least one supervised entry")
    # Select first: unsupervised outputs must never contribute to the objective.
    return F.huber_loss(predicted[mask], target[mask], reduction="mean", delta=delta)


def multitask_loss(  # noqa: PLR0913 - explicit outputs, labels and objective settings
    type_logits: Tensor,
    level_by_protein: Tensor,
    protein: Tensor,
    level_pct: Tensor,
    *,
    label_smoothing: float = 0.05,
    level_loss_weight: float = 0.5,
    huber_delta: float = 1.0,
) -> Tensor:
    """Return smoothed type CE plus weighted, masked level Huber loss.

    Logits are floating-point (batch, 4), levels are floating-point (batch, 3)
    in percent w/w, and labels follow :func:`level_targets`. Returns a scalar
    tensor; no softmax or level clipping is applied before the loss.
    """
    target, mask = level_targets(protein, level_pct)
    if type_logits.shape != (protein.numel(), len(PROTEINS)):
        raise ValueError("type logits must have shape (batch, 4)")
    if not 0 <= label_smoothing <= 1 or level_loss_weight < 0 or huber_delta <= 0:
        raise ValueError("invalid label smoothing, level loss weight or Huber delta")
    classification = F.cross_entropy(type_logits, protein, label_smoothing=label_smoothing)
    regression = masked_huber_loss(level_by_protein, target, mask, delta=huber_delta)
    return classification + level_loss_weight * regression


def level_class_loss(
    level_logits: Tensor, protein: Tensor, level_pct: Tensor, *, label_smoothing: float = 0.0
) -> Tensor:
    """Cross-entropy of the level class of the true protein, averaged over the batch.

    Controls have no level class and contribute zero, but they still count in the average.
    With equal weights, type plus level cross-entropy is therefore the negative
    log-likelihood of the cell: ``-log p(type) - log p(level | type)`` (ADR-0018).

    Parameters
    ----------
    level_logits : (batch, 3, 6) floating-point tensor
        Logits of the levels 1-6 % for PP, SP and CP.
    protein : (batch,) int64 tensor
        Class indices in the order C, PP, SP, CP.
    level_pct : (batch,) floating-point tensor
        Formulated levels, percent w/w: 0 for controls, 1-6 for protein patties.
    label_smoothing : float, default 0
        Smoothing over the six level classes.
    """
    if level_logits.shape != (protein.numel(), len(LEVEL_PROTEINS), len(LEVELS)):
        raise ValueError("level logits must have shape (batch, 3, 6)")
    onehot = F.one_hot(protein, num_classes=len(PROTEINS))[:, 1:].to(level_logits.dtype)
    adulterated = onehot.sum(dim=1)
    classes = level_pct.round().long()
    valid = torch.where(adulterated > 0, (classes >= 1) & (classes <= len(LEVELS)), classes == 0)
    if not bool(valid.all()):
        raise ValueError("levels must be 1-6 for protein patties and 0 for controls")
    # Selecting by a product keeps the backward pass deterministic on CUDA.
    selected = (level_logits * onehot.unsqueeze(-1)).sum(dim=1)
    losses = F.cross_entropy(
        selected, (classes - 1).clamp_min(0), reduction="none", label_smoothing=label_smoothing
    )
    return (losses * adulterated).sum() / len(protein)


def level_distance_loss(level_logits: Tensor, protein: Tensor, level_pct: Tensor) -> Tensor:
    """Squared distance between predicted and true cumulative level probabilities.

    For the true protein's level output this is ``sum_k (F_k - [k >= y])^2``, the squared
    earth mover's distance: a confident mistake of ``d`` levels costs ``d``. Controls
    contribute zero but count in the batch average, as in :func:`level_class_loss`, which
    also checks the arguments (same shapes and units).
    """
    n_levels = len(LEVELS)
    onehot = F.one_hot(protein, num_classes=len(PROTEINS))[:, 1:].to(level_logits.dtype)
    selected = (level_logits * onehot.unsqueeze(-1)).sum(dim=1)
    # A triangular product replaces cumsum, which is not deterministic on CUDA.
    ones = torch.ones(n_levels, n_levels, dtype=selected.dtype, device=selected.device)
    predicted = selected.softmax(dim=-1) @ ones.triu()
    levels = torch.arange(1, n_levels + 1, device=selected.device)
    reached = (levels >= level_pct.round().unsqueeze(-1)).to(selected.dtype)
    distance = (predicted - reached).square().sum(dim=-1)
    return (distance * onehot.sum(dim=1)).sum() / len(protein)


@dataclass(frozen=True)
class LossTerms:
    """The optimised loss and its two parts; the part of an absent head is NaN."""

    total: Tensor
    type: Tensor
    level: Tensor


def loss_terms(
    type_logits: Tensor, levels: Tensor, protein: Tensor, level_pct: Tensor, config: TrainingConfig
) -> LossTerms:
    """Return the training objective of ``config`` and its type and level parts.

    ``levels`` has shape (batch, 3) for level regression and (batch, 3, 6) for level
    classes; the other arguments follow :func:`multitask_loss`.
    """
    absent = torch.full((), float("nan"), device=type_logits.device)
    type_loss = level_loss = absent
    if config.task != "level":
        type_loss = F.cross_entropy(type_logits, protein, label_smoothing=config.label_smoothing)
    if config.level_output == "classes":
        level_loss = level_class_loss(
            levels, protein, level_pct, label_smoothing=config.label_smoothing
        )
        if config.level_distance_weight > 0:
            distance = level_distance_loss(levels, protein, level_pct)
            level_loss = level_loss + config.level_distance_weight * distance
    elif config.task != "type":
        target, mask = level_targets(protein, level_pct)
        level_loss = masked_huber_loss(levels, target, mask, delta=config.huber_delta)
    if config.task == "type":
        total = type_loss
    elif config.task == "level":
        total = level_loss
    else:
        total = type_loss + config.level_loss_weight * level_loss
    return LossTerms(total, type_loss, level_loss)
