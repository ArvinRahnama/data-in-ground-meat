"""Fold-fitted chemometric pipelines and component selection for B1–B3 and RH."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from data_in_beef.config import BaselineConfig
from data_in_beef.errors import DatasetLayoutError
from data_in_beef.spectra.transformers import make_steps

__all__ = ["SelectedPipeline", "select_pipeline"]

Task = Literal["b1", "b2", "level", "binary"]


def _pipeline(task: Task, components: int, window: int) -> Pipeline:
    steps = make_steps(("sg2", "snv", "mc") if task == "b1" else ("sg1", "mc"), window)
    if task == "b2":
        steps.extend(
            [
                ("pca", PCA(n_components=components, svd_solver="full")),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )
    else:
        steps.append(("pls", PLSRegression(n_components=components, scale=False)))
    return Pipeline(steps)


def _target(target: NDArray[np.float64], task: Task) -> NDArray[np.float64]:
    if task in ("b1", "binary"):
        classes = 4 if task == "b1" else 2
        return np.asarray(np.eye(classes)[target.astype(int)], dtype=np.float64)
    return target


@dataclass(frozen=True)
class SelectedPipeline:
    """A fitted pipeline plus its component-selection audit trail."""

    pipeline: Any
    task: Task
    details: dict[str, Any]
    temperature: float = 1.0

    def predict(
        self, spectra: NDArray[np.float64], occlusion: tuple[int, int] | None = None
    ) -> NDArray[np.float64]:
        """Return level estimates (n,) or class probabilities (n, classes).

        ``spectra`` is a float64 matrix of mean reflectance, shape (n, bands).
        """
        estimator = self.pipeline
        if occlusion is not None:
            if isinstance(estimator, DummyClassifier):
                raise ValueError("a constant model has no spectral importance")
            spectra = np.asarray(estimator[:-1].transform(spectra), dtype=np.float64)
            spectra[:, occlusion[0] : occlusion[1]] = 0
            estimator = estimator[-1]
        if self.task == "level":
            return np.asarray(estimator.predict(spectra), dtype=np.float64).reshape(-1)
        if self.task == "b2" or isinstance(estimator, DummyClassifier):
            values = np.asarray(estimator.predict_proba(spectra), dtype=np.float64)
            count = 4 if self.task == "b2" else 2
            aligned = np.zeros((len(spectra), count), dtype=np.float64)
            aligned[:, np.asarray(estimator.classes_, dtype=int)] = values
            return aligned
        # Checkpoints saved before ADR-0014 have no temperature field.
        temperature = getattr(self, "temperature", 1.0)
        scores = np.asarray(estimator.predict(spectra), dtype=np.float64)
        return np.asarray(softmax(scores / temperature, axis=1), dtype=np.float64)


_LOG_TEMPERATURE_BOUNDS = (-6.0, 3.0)  # temperatures from 0.0025 to 20


def fit_temperature(scores: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    """Return the softmax temperature that minimises the log-loss of out-of-fold scores."""
    labels = target.astype(int)

    def loss(log_temperature: float) -> float:
        logp = log_softmax(scores / np.exp(log_temperature), axis=1)
        return float(-logp[np.arange(len(labels)), labels].mean())

    result = minimize_scalar(loss, bounds=_LOG_TEMPERATURE_BOUNDS, method="bounded")
    return float(np.exp(result.x))


def _out_of_fold_scores(
    spectra: NDArray[np.float64],
    target: NDArray[np.float64],
    folds: list[tuple[NDArray[np.int64], NDArray[np.int64]]],
    components: int,
    window: int,
) -> NDArray[np.float64]:
    """Raw PLS-DA scores of every training row from the inner fold that held it out."""
    scores = np.empty((len(target), 4), dtype=np.float64)
    for train, test in folds:
        model = _pipeline("b1", components, window)
        model.fit(spectra[train], _target(target[train], "b1"))
        scores[test] = np.asarray(model.predict(spectra[test]), dtype=np.float64)
    return scores


def _inner_folds(
    cells: tuple[str, ...], target: NDArray[np.float64], splits: int, seed: int
) -> tuple[list[tuple[NDArray[np.int64], NDArray[np.int64]]], str]:
    n_splits = min(splits, len(target))
    if n_splits < 2:  # noqa: PLR2004 - CV requires two observations
        raise DatasetLayoutError("component selection requires at least two training patties")
    if min(Counter(cells).values()) >= n_splits:
        strata, strategy = np.asarray(cells), "cell"
    elif min(Counter(target).values()) >= n_splits:
        strata, strategy = target, "target"
    else:
        splitter = KFold(n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(target)), "kfold_sparse"
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(target, strata)), strategy


def _cv_score(  # noqa: PLR0913, PLR0917 - explicit data and model configuration
    spectra: NDArray[np.float64],
    target: NDArray[np.float64],
    task: Task,
    folds: list[tuple[NDArray[np.int64], NDArray[np.int64]]],
    components: int,
    window: int,
    codes: tuple[str, ...] | None = None,
) -> float:
    predictions = np.empty(len(target), dtype=np.float64)
    grouped_true, grouped_predicted = [], []
    for train, test in folds:
        if task == "binary" and np.unique(target[train]).size == 1:
            predictions[test] = target[train][0]
            if codes is not None:
                test_codes = np.asarray(codes)[test]
                for code in dict.fromkeys(test_codes):
                    grouped_true.append(target[test][test_codes == code][0])
                    grouped_predicted.append(float(target[train][0]))
            continue
        model = _pipeline(task, components, window)
        model.fit(spectra[train], _target(target[train], task))
        raw = np.asarray(model.predict(spectra[test]))
        predictions[test] = raw.argmax(axis=1) if task in ("b1", "binary") else raw.reshape(-1)
        if codes is not None:
            values = SelectedPipeline(model, task, {}).predict(spectra[test])
            test_codes = np.asarray(codes)[test]
            for code in dict.fromkeys(test_codes):
                mask = test_codes == code
                grouped_true.append(target[test][mask][0])
                grouped_predicted.append(
                    float(np.median(values[mask]))
                    if task == "level"
                    else float(values[mask].mean(axis=0).argmax())
                )
    if codes is not None:
        target = np.asarray(grouped_true)
        predictions = np.asarray(grouped_predicted)
    if task == "level":
        return -float(np.sqrt(np.mean((predictions - target) ** 2)))
    return float(balanced_accuracy_score(target, predictions))


def select_pipeline(  # noqa: PLR0913, PLR0917 - explicit data, provenance and configuration
    spectra: NDArray[np.float64],
    target: NDArray[np.float64],
    metadata: tuple[tuple[str, ...], tuple[str, ...]],
    task: Task,
    config: BaselineConfig,
    seed: int,
) -> SelectedPipeline:
    """Select components using only the supplied training patties and refit on them.

    Parameters
    ----------
    spectra : (n_patties, n_bands) float64
        Mean reflectance spectra, before fitted preprocessing.
    target : (n_patties,) float64
        Type index, binary compliance index or level in percent.
    metadata : tuple
        Aligned patty codes and cell labels, for stratification and provenance.
    task : {"b1", "b2", "level", "binary"}
        Fixed preprocessing/model and selection objective.
    config : BaselineConfig
        Maximum components, inner folds and SG window.
    seed : int
        Explicit inner-fold seed.
    """
    codes, cells = metadata
    if spectra.ndim != 2 or spectra.shape[0] != len(target) or len(codes) != len(target):  # noqa: PLR2004
        raise DatasetLayoutError("baseline spectra, targets and patty codes must align")
    if not np.isfinite(spectra).all() or not np.isfinite(target).all():
        raise DatasetLayoutError("baseline spectra and targets must be finite")
    if task == "binary" and np.unique(target).size == 1:
        constant = DummyClassifier(strategy="most_frequent").fit(spectra, target)
        return SelectedPipeline(
            constant, task, {"components": 0, "strategy": "constant", "training_codes": codes}
        )
    grouped = len(set(codes)) != len(codes)
    if grouped:
        unique = tuple(dict.fromkeys(codes))
        first = np.asarray([codes.index(c) for c in unique])
        inner, strategy = _inner_folds(
            tuple(cells[int(i)] for i in first), target[first], config.inner_splits, seed
        )
        indices = np.asarray(codes)
        folds = [
            (
                np.flatnonzero(np.isin(indices, np.asarray(unique)[train])),
                np.flatnonzero(np.isin(indices, np.asarray(unique)[test])),
            )
            for train, test in inner
        ]
        strategy = "patty_grouped_" + strategy
    else:
        folds, strategy = _inner_folds(cells, target, config.inner_splits, seed)
    ranks = []
    for train, _ in folds:
        transforms = Pipeline(
            _pipeline(task, 1, config.sg_window).steps[: -1 if task != "b2" else -2]
        )
        transformed = transforms.fit_transform(spectra[train])
        ranks.append(int(np.linalg.matrix_rank(transformed)))
    maximum = min(config.max_components, *ranks)
    if maximum < 1:
        raise DatasetLayoutError("training spectra have no variation after preprocessing")
    scores = [
        _cv_score(spectra, target, task, folds, k, config.sg_window, codes if grouped else None)
        for k in range(1, maximum + 1)
    ]
    best = int(np.argmax(scores)) + 1
    model = _pipeline(task, best, config.sg_window)
    model.fit(spectra, _target(target, task))
    temperature = 1.0
    if task == "b1" and config.calibration == "temperature":
        oof = _out_of_fold_scores(spectra, target, folds, best, config.sg_window)
        temperature = fit_temperature(oof, target)
    details = {
        "components": best,
        "strategy": strategy,
        "training_codes": codes,
        "objective": "negative_rmse" if task == "level" else "balanced_accuracy",
        "candidate_scores": scores,
        "inner_folds": [
            {"train": [codes[i] for i in train], "test": [codes[i] for i in test]}
            for train, test in folds
        ],
        "temperature": temperature,
    }
    return SelectedPipeline(model, task, details, temperature)
