"""Instance-to-patty aggregation (04 section 7) and its variants for ablation A5."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from data_in_beef.models.base import InstanceOutputs, PattyPredictions

__all__ = ["AGGREGATIONS", "Aggregation", "aggregate", "aggregate_outputs", "aggregate_variants"]

Aggregation = Literal["mean", "vote", "logit"]
AGGREGATIONS: tuple[Aggregation, ...] = ("mean", "vote", "logit")
_EPS = 1e-12


def aggregate(
    type_proba: NDArray[np.floating],
    level_by_protein: NDArray[np.floating],
    method: Aggregation = "mean",
    *,
    type_logits: NDArray[np.floating] | None = None,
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
    type_logits : (n_instances, 4) float, optional
        With ``method="logit"``, average these raw logits and apply softmax.
        Without them, the log-probability approximation uses a probability floor.
        A5 supplies raw logits to avoid clipping or saved-probability rounding.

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
        if type_logits is not None:
            logits = np.asarray(type_logits, dtype=np.float64)
            if logits.shape != proba.shape or not np.isfinite(logits).all():
                raise ValueError("type logits must be finite and match probability shape")
            log_mean = logits.mean(axis=0)
        else:
            log_mean = np.log(np.clip(proba, _EPS, 1.0)).mean(axis=0)
        patty = np.exp(log_mean - log_mean.max())
        patty = patty / patty.sum()
    else:
        raise ValueError(f"unknown aggregation {method!r}; expected one of {AGGREGATIONS}")
    levels = np.median(np.asarray(level_by_protein, dtype=np.float64), axis=0)
    return patty.astype(np.float64), levels


def aggregate_outputs(
    outputs: Sequence[InstanceOutputs],
    method: Aggregation = "mean",
    *,
    type_logits: Sequence[NDArray[np.floating]] | None = None,
) -> PattyPredictions:
    """Aggregate outputs, optionally using matching per-patty raw logits for A5."""
    if type_logits is not None and len(type_logits) != len(outputs):
        raise ValueError("one logit array is required per patty")
    probas, levels = [], []
    for i, item in enumerate(outputs):
        proba, level = aggregate(
            item.type_proba,
            item.level_by_protein,
            method,
            type_logits=type_logits[i] if type_logits is not None else None,
        )
        probas.append(proba)
        levels.append(level)
    return PattyPredictions(
        codes=tuple(o.code for o in outputs),
        type_proba=np.vstack(probas) if probas else np.zeros((0, 4)),
        level_by_protein=np.vstack(levels) if levels else np.zeros((0, 3)),
        n_instances=np.asarray([o.type_proba.shape[0] for o in outputs], dtype=np.int32),
    )


def aggregate_variants(
    codes: Sequence[str],
    counts: NDArray[np.int32],
    type_proba: NDArray[np.float32],
    level_by_protein: NDArray[np.float32],
    type_logits: NDArray[np.float32],
) -> dict[Aggregation, PattyPredictions]:
    """Apply all three A5 rules to the same concatenated per-instance predictions.

    ``counts`` is (n_patties,); probabilities/logits are (sum(counts),4), and
    levels are (sum(counts),3) in % w/w. Each patty occupies consecutive rows.
    """
    n = int(counts.sum())
    if (
        not codes
        or len(set(codes)) != len(codes)
        or counts.shape != (len(codes),)
        or (counts <= 0).any()
    ):
        raise ValueError("aggregation needs unique codes and positive instance counts")
    if (
        type_proba.shape != (n, 4)
        or type_logits.shape != (n, 4)
        or level_by_protein.shape != (n, 3)
    ):
        raise ValueError("prediction arrays do not match instance counts")
    if not all(np.isfinite(a).all() for a in (type_proba, level_by_protein, type_logits)):
        raise ValueError("instance outputs must be finite")
    offsets = np.concatenate(([0], np.cumsum(counts)))
    outputs = [
        InstanceOutputs(
            code,
            type_proba[offsets[i] : offsets[i + 1]],
            level_by_protein[offsets[i] : offsets[i + 1]],
        )
        for i, code in enumerate(codes)
    ]
    logits = [type_logits[offsets[i] : offsets[i + 1]] for i in range(len(codes))]
    return {
        method: aggregate_outputs(outputs, method, type_logits=logits) for method in AGGREGATIONS
    }
