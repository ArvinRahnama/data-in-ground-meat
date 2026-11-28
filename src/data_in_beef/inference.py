"""Instance-to-patty aggregation (04 section 7) and its variants for ablation A5."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from data_in_beef.models.base import InstanceOutputs, PattyPredictions

__all__ = ["AGGREGATIONS", "Aggregation", "aggregate", "aggregate_outputs"]

Aggregation = Literal["mean", "vote", "logit"]
AGGREGATIONS: tuple[Aggregation, ...] = ("mean", "vote", "logit")
_EPS = 1e-12


def aggregate(
    type_proba: NDArray[np.floating],
    level_by_protein: NDArray[np.floating],
    method: Aggregation = "mean",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Aggregate the outputs of all instances of one patty.

    Parameters
    ----------
    type_proba : (n_instances, 4) float
        Per-instance type probabilities.
    level_by_protein : (n_instances, 3) float
        Per-instance protein-specific levels.
    method : {"mean", "vote", "logit"}, default "mean"
        ``"mean"`` averages probabilities (the PSNet rule); ``"vote"`` returns the share of
        instances whose argmax is each class; ``"logit"`` averages log-probabilities and
        renormalises. Levels are always the per-protein median.

    Returns
    -------
    type_proba : (4,) float64
    level_by_protein : (3,) float64
    """
    proba = np.asarray(type_proba, dtype=np.float64)
    if proba.ndim != 2 or proba.shape[0] == 0:  # noqa: PLR2004 - (instances, classes)
        raise ValueError(
            f"expected (n_instances, n_classes) with n_instances > 0, got {proba.shape}"
        )
    if method == "mean":
        patty = proba.mean(axis=0)
    elif method == "vote":
        patty = np.bincount(proba.argmax(axis=1), minlength=proba.shape[1]) / proba.shape[0]
    elif method == "logit":
        log_mean = np.log(np.clip(proba, _EPS, 1.0)).mean(axis=0)
        patty = np.exp(log_mean - log_mean.max())
        patty = patty / patty.sum()
    else:
        raise ValueError(f"unknown aggregation {method!r}; expected one of {AGGREGATIONS}")
    levels = np.median(np.asarray(level_by_protein, dtype=np.float64), axis=0)
    return patty.astype(np.float64), levels


def aggregate_outputs(
    outputs: Sequence[InstanceOutputs], method: Aggregation = "mean"
) -> PattyPredictions:
    """Aggregate per-instance outputs of several patties into patty predictions."""
    probas, levels = [], []
    for item in outputs:
        proba, level = aggregate(item.type_proba, item.level_by_protein, method)
        probas.append(proba)
        levels.append(level)
    return PattyPredictions(
        codes=tuple(o.code for o in outputs),
        type_proba=np.vstack(probas) if probas else np.zeros((0, 4)),
        level_by_protein=np.vstack(levels) if levels else np.zeros((0, 3)),
        n_instances=np.asarray([o.type_proba.shape[0] for o in outputs], dtype=np.int32),
    )
