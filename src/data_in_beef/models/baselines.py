"""B1/B2 classifiers, B3 level regression and the reference compliance hierarchy."""

from __future__ import annotations

import pickle
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray

from data_in_beef.config import BaselineConfig
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource
from data_in_beef.domain import LEGAL_LIMIT_PCT, LEVEL_PROTEINS
from data_in_beef.errors import DatasetLayoutError, LeakageError
from data_in_beef.models.base import FitReport, InstanceOutputs, PattyPredictions
from data_in_beef.models.chemometrics import SelectedPipeline, select_pipeline
from data_in_beef.splits import Fold

__all__ = ["BaselineModel", "PcaLda", "PlsDa", "PlsrLevel", "ReferenceHierarchy"]


def _means(codes: Sequence[str], source: InstanceSource) -> NDArray[np.float64]:
    rows = [source.instances(code) for code in codes]
    if any(len(row) != 1 for row in rows):
        raise DatasetLayoutError("M5 baselines require one mean spectrum per patty")
    return np.vstack(rows).astype(np.float64)


def _observations(
    codes: Sequence[str], source: InstanceSource
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Expand five-scan patties while retaining their grouping identifiers."""
    if source.name != "micronir_scans":
        return _means(codes, source), tuple(codes)
    arrays = [source.instances(c) for c in codes]
    if any(len(a) != 5 for a in arrays):  # noqa: PLR2004 - fixed acquisition design
        raise DatasetLayoutError("microNIR scan baselines require five scans per patty")
    return np.vstack(arrays).astype(np.float64), tuple(c for c in codes for _ in range(5))


class PlsrLevel:
    """B3: one level regressor per protein, fitted on that protein and controls."""

    def __init__(self, config: BaselineConfig) -> None:
        self.config = config
        self.models: list[SelectedPipeline] = []

    def fit(
        self, codes: tuple[str, ...], source: InstanceSource, catalog: Catalog, seed: int
    ) -> None:
        """Select and fit each regressor exclusively on the supplied training codes."""
        self.models = []
        for protein in LEVEL_PROTEINS:
            chosen = tuple(c for c in codes if catalog.patty(c).protein in (0, protein))
            spectra, expanded = _observations(chosen, source)
            patties = [catalog.patty(c) for c in expanded]
            self.models.append(
                select_pipeline(
                    spectra,
                    np.array([p.level for p in patties], dtype=np.float64),
                    (expanded, tuple(p.cell for p in patties)),
                    "level",
                    self.config,
                    seed,
                )
            )

    def predict(
        self, spectra: NDArray[np.float64], occlusion: tuple[int, int] | None = None
    ) -> NDArray[np.float64]:
        """Return (n, 3) float64 levels in percent for (n, bands) reflectance spectra."""
        return np.column_stack([model.predict(spectra, occlusion) for model in self.models])


class BaselineModel:
    """Common patty adapter for B1+B3, B2+B3 and RH+B3."""

    def __init__(self, kind: Literal["b1", "b2", "rh"], config: BaselineConfig) -> None:
        self.kind = kind
        self.config = config
        self.nodes: list[SelectedPipeline] = []
        self.selection: dict[str, Any] = {}
        self.occlusion: tuple[int, int] | None = None

    def _fit(
        self, codes: tuple[str, ...], source: InstanceSource, catalog: Catalog, seed: int
    ) -> None:
        spectra, expanded = _observations(codes, source)
        patties = [catalog.patty(c) for c in expanded]
        self.type_model = select_pipeline(
            spectra,
            np.array([p.protein for p in patties], dtype=np.float64),
            (expanded, tuple(p.cell for p in patties)),
            "b1" if self.kind == "b1" else "b2",
            self.config,
            seed,
        )
        self.level_model = PlsrLevel(self.config)
        self.level_model.fit(codes, source, catalog, seed)
        self.nodes = []
        if self.kind == "rh":
            for protein in LEVEL_PROTEINS:
                chosen = tuple(c for c in codes if catalog.patty(c).protein == protein)
                spectra, expanded = _observations(chosen, source)
                patties = [catalog.patty(c) for c in expanded]
                self.nodes.append(
                    select_pipeline(
                        spectra,
                        np.array([p.level > LEGAL_LIMIT_PCT for p in patties], dtype=np.float64),
                        (expanded, tuple(p.cell for p in patties)),
                        "binary",
                        self.config,
                        seed,
                    )
                )
        self.selection = {
            "type": self.type_model.details,
            "levels": [m.details for m in self.level_model.models],
            "nodes": [m.details for m in self.nodes],
        }

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        """Independently select/refit for validation, then for the outer test prediction."""
        sets = [set(fold.train), set(fold.val), set(fold.test)]
        if any(len(part) != len(set(part)) for part in (fold.train, fold.val, fold.test)):
            raise LeakageError("duplicate patty codes in baseline fold")
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise LeakageError("baseline train/validation/test patties overlap")
        started = time.perf_counter()
        validation, validation_selection = None, None
        if fold.val:
            self._fit(fold.train, source, catalog, seed)
            validation = self.predict(fold.val, source)
            validation_selection = self.selection
        self._fit(fold.outer_train, source, catalog, seed)
        return FitReport(
            time.perf_counter() - started,
            val_predictions=validation,
            details={
                "outer_selection": self.selection,
                "validation_selection": validation_selection,
            },
        )

    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions:
        """Return type probabilities, B3 levels and optional RH compliance decisions."""
        spectra, expanded = _observations(codes, source)
        count = len(expanded) // len(codes)
        occlusion = getattr(self, "occlusion", None)
        probabilities = (
            self.type_model.predict(spectra, occlusion).reshape(len(codes), count, 4).mean(axis=1)
        )
        levels = np.median(
            self.level_model.predict(spectra, occlusion).reshape(len(codes), count, 3), axis=1
        )
        compliance = (
            np.column_stack(
                [
                    m.predict(spectra).reshape(len(codes), count, 2).mean(axis=1).argmax(axis=1)
                    == 1
                    for m in self.nodes
                ]
            )
            if self.nodes
            else None
        )
        return PattyPredictions(
            tuple(codes),
            probabilities,
            levels,
            np.full(len(codes), count, dtype=np.int32),
            compliance,
        )

    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs | None:
        """Return None: M5 evaluates mean-spectrum predictions only."""
        return None

    def save(self, path: Path) -> None:
        """Save the fitted adapter; load only trusted local model files."""
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load a trusted local model and check its adapter class."""
        with path.open("rb") as handle:
            model = pickle.load(handle)
        if not isinstance(model, cls):
            raise TypeError(f"expected {cls.__name__}, found {type(model).__name__}")
        return model


def PlsDa(config: BaselineConfig) -> BaselineModel:
    """Construct the B1 PLS-DA adapter with B3 level outputs."""
    return BaselineModel("b1", config)


def PcaLda(config: BaselineConfig) -> BaselineModel:
    """Construct the B2 PCA-LDA adapter with B3 level outputs."""
    return BaselineModel("b2", config)


def ReferenceHierarchy(config: BaselineConfig) -> BaselineModel:
    """Construct the RH adapter with B2 type, binary compliance and B3 level outputs."""
    return BaselineModel("rh", config)
