"""The common model interface: patty-level predictions and the ``PattyModel`` protocol.

PSNet and every baseline implement :class:`PattyModel`, so one evaluation loop serves them all
and guarantees identical splits and metrics (06 section 5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource
from data_in_beef.domain import (
    LEVEL_PROTEINS,
    LEVELS,
    MAX_LEVEL,
    PROTEINS,
    Protein,
    cell_label,
    decide_compliance,
)
from data_in_beef.splits import Fold

__all__ = [
    "LEVEL_COLUMNS",
    "LEVEL_PROBA_COLUMNS",
    "PROBA_COLUMNS",
    "FitReport",
    "InstanceOutputs",
    "PattyModel",
    "PattyPredictions",
]

PROBA_COLUMNS = tuple(f"p_{p.label}" for p in PROTEINS)
LEVEL_COLUMNS = tuple(f"lvl_{p.label}" for p in LEVEL_PROTEINS)
# Probability of each level class given the protein, e.g. ``plvl_PP_3`` (ADR-0018).
LEVEL_PROBA_COLUMNS = tuple(f"plvl_{p.label}_{level}" for p in LEVEL_PROTEINS for level in LEVELS)
_PROBA_TOLERANCE = 1e-4


@dataclass(frozen=True)
class PattyPredictions:
    """Model outputs for a set of patties, before decisions.

    Attributes
    ----------
    codes : tuple of str
        Patty codes.
    type_proba : (n, 4) float64
        Type probabilities in class order ``[C, PP, SP, CP]``; rows sum to 1.
    level_by_protein : (n, 3) float64
        Protein-specific levels in order ``[PP, SP, CP]``, % w/w.
    n_instances : (n,) int32
        Number of instances aggregated per patty.
    compliance_by_protein : (n, 3) bool, optional
        RH binary node decisions (True means >3%), in PP/SP/CP order. Overrides
        compliance decisions without changing the level regression outputs.
    level_proba : (n, 3, 6) float64, optional
        Level-class probabilities (1-6 %) given each protein, in PP/SP/CP order (PSNet-19).
        ``level_by_protein`` then holds the most probable class of each protein.
    """

    codes: tuple[str, ...]
    type_proba: NDArray[np.float64]
    level_by_protein: NDArray[np.float64]
    n_instances: NDArray[np.int32]
    compliance_by_protein: NDArray[np.bool_] | None = None
    level_proba: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        """Check shapes and that the probabilities form distributions."""
        n = len(self.codes)
        if self.type_proba.shape != (n, len(PROTEINS)):
            raise ValueError(f"type_proba must be ({n}, 4), got {self.type_proba.shape}")
        if self.level_by_protein.shape != (n, len(LEVEL_PROTEINS)):
            raise ValueError(
                f"level_by_protein must be ({n}, 3), got {self.level_by_protein.shape}"
            )
        if self.n_instances.shape != (n,):
            raise ValueError(f"n_instances must be ({n},), got {self.n_instances.shape}")
        if self.compliance_by_protein is not None and self.compliance_by_protein.shape != (n, 3):
            raise ValueError("compliance_by_protein must have shape (n, 3)")
        if self.level_proba is not None:
            if self.level_proba.shape != (n, len(LEVEL_PROTEINS), len(LEVELS)):
                raise ValueError("level_proba must have shape (n, 3, 6)")
            if n and not np.allclose(self.level_proba.sum(axis=2), 1.0, atol=_PROBA_TOLERANCE):
                raise ValueError("level_proba must hold a distribution per patty and protein")
        if n and (
            not np.allclose(self.type_proba.sum(axis=1), 1.0, atol=_PROBA_TOLERANCE)
            or self.type_proba.min() < -_PROBA_TOLERANCE
        ):
            raise ValueError("type_proba rows must be probability distributions")

    def decisions(self) -> pd.DataFrame:
        """Return one row per patty with the T1, T2 and T3 decisions (04 section 7).

        Columns: ``code``, ``pred_type`` (label), ``p_C … p_CP``, ``lvl_PP … lvl_CP``,
        ``pred_level`` (level of the predicted protein, clipped to 0–6; 0 for controls),
        ``pred_compliance`` and ``n_instances``. With level classes, ``pred_cell`` (e.g.
        ``PP-3``) and the 18 ``plvl_*`` probabilities are added.
        """
        predicted = self.type_proba.argmax(axis=1)
        levels = np.zeros(len(self.codes))
        for i, index in enumerate(predicted):
            if index != Protein.CONTROL:
                levels[i] = float(np.clip(self.level_by_protein[i, index - 1], 0.0, MAX_LEVEL))
        table = pd.DataFrame(
            {
                "code": list(self.codes),
                "pred_type": [Protein(int(i)).label for i in predicted],
                **{c: self.type_proba[:, j] for j, c in enumerate(PROBA_COLUMNS)},
                **{c: self.level_by_protein[:, j] for j, c in enumerate(LEVEL_COLUMNS)},
                "pred_level": levels,
                "pred_compliance": [
                    decide_compliance(Protein(int(i)), lvl).value
                    for i, lvl in zip(predicted, levels, strict=True)
                ],
                "n_instances": self.n_instances,
            }
        )
        if self.level_proba is not None:
            table["pred_cell"] = [
                cell_label(Protein(int(i)), int(level))
                for i, level in zip(predicted, levels, strict=True)
            ]
            flat = pd.DataFrame(
                self.level_proba.reshape(len(self.codes), -1), columns=list(LEVEL_PROBA_COLUMNS)
            )
            table = pd.concat([table, flat], axis=1)
        if self.compliance_by_protein is not None:
            for j, protein in enumerate(LEVEL_PROTEINS):
                table[f"illegal_{protein.label}"] = self.compliance_by_protein[:, j]
            table["pred_compliance"] = [
                "C" if index == 0 else ">3%" if self.compliance_by_protein[i, index - 1] else "<=3%"
                for i, index in enumerate(predicted)
            ]
        return table

    @classmethod
    def concat(cls, parts: Sequence[PattyPredictions]) -> PattyPredictions:
        """Concatenate predictions of disjoint patty sets."""
        return cls(
            codes=tuple(c for p in parts for c in p.codes),
            type_proba=np.vstack([p.type_proba for p in parts]),
            level_by_protein=np.vstack([p.level_by_protein for p in parts]),
            n_instances=np.concatenate([p.n_instances for p in parts]).astype(np.int32),
            compliance_by_protein=(
                np.vstack(
                    [p.compliance_by_protein for p in parts if p.compliance_by_protein is not None]
                )
                if all(p.compliance_by_protein is not None for p in parts)
                else None
            ),
            level_proba=(
                np.vstack([p.level_proba for p in parts if p.level_proba is not None])
                if all(p.level_proba is not None for p in parts)
                else None
            ),
        )


@dataclass(frozen=True)
class InstanceOutputs:
    """Per-instance outputs of one patty, used for chemical maps and aggregation ablations.

    Attributes
    ----------
    code : str
        Patty code.
    type_proba : (n_instances, 4) float32
        Per-instance type probabilities.
    level_by_protein : (n_instances, 3) float32
        Per-instance protein-specific levels.
    """

    code: str
    type_proba: NDArray[np.float32]
    level_by_protein: NDArray[np.float32]


@dataclass(frozen=True)
class FitReport:
    """What a model reports after fitting one fold.

    Attributes
    ----------
    seconds : float
        Wall-clock fitting time.
    val_predictions : PattyPredictions or None
        Predictions for the fold's inner-validation patties from a model fitted on the fold's
        ``train`` patties only (input to fusion and stacking weights).
    best_epoch : int or None
        Selected epoch (trained models only).
    log : DataFrame or None
        Training log, one row per epoch.
    details : dict
        Model-specific facts, e.g. the selected number of components.
    """

    seconds: float
    val_predictions: PattyPredictions | None = None
    best_epoch: int | None = None
    log: pd.DataFrame | None = None
    details: dict[str, Any] = field(default_factory=dict)


class PattyModel(Protocol):
    """A learnable model that predicts patties from their instances."""

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        """Fit on the fold's training patties; never touch its test patties."""
        ...

    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions:
        """Predict patties from all their instances."""
        ...

    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs | None:
        """Return per-instance outputs of a patty, or None if the model has none."""
        ...

    def save(self, path: Path) -> None:
        """Write the fitted model to ``path``."""
        ...
