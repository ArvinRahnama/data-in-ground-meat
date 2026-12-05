"""Protein-masked level regression and the PSNet multi-task objective (04 section 5)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from data_in_beef.domain import LEVEL_PROTEINS, PROTEINS, Protein

__all__ = ["level_targets", "masked_huber_loss", "multitask_loss"]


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
