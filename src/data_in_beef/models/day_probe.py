"""Fixed PLS day probe and descriptive PCA for the E0 confound audit (ADR-0008)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data_in_beef.config import AuditConfig
from data_in_beef.errors import DatasetLayoutError, LeakageError
from data_in_beef.spectra.preprocess import savgol, snv

__all__ = [
    "PREPROCESSINGS",
    "ProbeDesign",
    "ProbeResult",
    "describe_pca",
    "make_probe_design",
    "prepare_probe_spectra",
    "run_day_probe",
]

logger = logging.getLogger(__name__)
Preprocessing = Literal["raw", "b1"]
PREPROCESSINGS: tuple[Preprocessing, ...] = ("raw", "b1")
DAY_SCORE_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class ProbeDesign:
    """Saved observed/null labels and test-fold assignments, all in ``codes`` order.

    ``labels`` is (1 + permutations, patties) int64, with observed labels first.
    ``test_fold`` is (1 + permutations, repeats, patties) int64. A value f assigns that
    patty to test fold f and to the training set of every other fold of that repeat.
    """

    codes: tuple[str, ...]
    labels: NDArray[np.int64]
    test_fold: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Observed predictions, repeat scores, permutation scores and the accuracy p-value."""

    predictions: pd.DataFrame
    repeats: pd.DataFrame
    permutations: pd.DataFrame
    p_value: float


def make_probe_design(
    codes: tuple[str, ...], labels: NDArray[np.int64], config: AuditConfig
) -> ProbeDesign:
    """Precompute all randomisation before fitting either preprocessing variant.

    Parameters
    ----------
    codes : tuple of str
        Unique control-patty codes in spectrum order.
    labels : (n_patties,) int64
        Binary acquisition-day labels, with the second configured day encoded as 1.
    config : AuditConfig
        Repeats, folds, permutations and random seed.
    """
    if len(set(codes)) != len(codes) or labels.shape != (len(codes),):
        raise DatasetLayoutError("day probe requires unique codes aligned with labels")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise DatasetLayoutError("day probe requires both configured control days")
    if np.bincount(labels).min() < config.n_splits:
        raise DatasetLayoutError("day probe needs at least n_splits controls on each day")
    rng = np.random.default_rng(config.base_seed)
    all_labels = np.stack(
        [labels, *(rng.permutation(labels) for _ in range(config.n_permutations))]
    )
    assignments = np.empty((len(all_labels), config.n_repeats, len(codes)), dtype=np.int64)
    for permutation, targets in enumerate(all_labels):
        for repeat in range(config.n_repeats):
            splitter = StratifiedKFold(
                config.n_splits, shuffle=True, random_state=config.base_seed + repeat
            )
            for fold, (_, test) in enumerate(splitter.split(np.zeros(len(codes)), targets)):
                assignments[permutation, repeat, test] = fold
    return ProbeDesign(codes, all_labels, assignments)


def prepare_probe_spectra(
    spectra: NDArray[np.float64], preprocessing: Preprocessing, window: int
) -> NDArray[np.float64]:
    """Apply stateless row transforms; fitted mean centring remains inside each model fit.

    Parameters
    ----------
    spectra : (n_patties, n_bands) float64
        Reduced-band HSI mean reflectance spectra.
    preprocessing : {"raw", "b1"}
        Raw reflectance or SG second derivative followed by SNV.
    window : int
        SG window in bands; polynomial order is 2 and edge mode is interp.
    """
    if spectra.ndim != 2 or not np.isfinite(spectra).all():  # noqa: PLR2004 - matrix
        raise DatasetLayoutError("audit spectra must be a finite two-dimensional matrix")
    if preprocessing == "raw":
        return spectra.copy()
    if preprocessing != "b1":
        raise ValueError(f"unknown audit preprocessing: {preprocessing}")
    if window > spectra.shape[1]:
        raise DatasetLayoutError("audit SG window exceeds the number of spectral bands")
    return snv(savgol(spectra, window=window, polyorder=2, deriv=2))


def _validate_design(design: ProbeDesign, config: AuditConfig) -> None:
    shape = (config.n_permutations + 1, config.n_repeats, len(design.codes))
    if design.test_fold.shape != shape or design.labels.shape != (shape[0], shape[2]):
        raise LeakageError("day-probe design dimensions disagree with configuration")
    if len(set(design.codes)) != len(design.codes):
        raise LeakageError("duplicate patty code in day-probe design")
    for labels, repeats in zip(design.labels, design.test_fold, strict=True):
        if not np.array_equal(np.sort(labels), np.sort(design.labels[0])):
            raise LeakageError("permutation changed the day counts")
        for assignments in repeats:
            if not np.array_equal(np.unique(assignments), np.arange(config.n_splits)):
                raise LeakageError("day-probe design has missing or invalid fold assignments")
            for fold in range(config.n_splits):
                test = assignments == fold
                if len(np.unique(labels[test])) != 2 or len(np.unique(labels[~test])) != 2:  # noqa: PLR2004 - binary days
                    raise LeakageError("every day-probe train/test fold must contain both days")


def _predict_repeat(
    spectra: NDArray[np.float64],
    labels: NDArray[np.int64],
    assignments: NDArray[np.int64],
    config: AuditConfig,
) -> NDArray[np.float64]:
    scores = np.empty(len(labels), dtype=np.float64)
    for fold in range(config.n_splits):
        test = assignments == fold
        if config.n_components > min(int((~test).sum()) - 1, spectra.shape[1]):
            raise DatasetLayoutError("audit.n_components exceeds the training-fold rank bound")
        # scale=False still centres X and y on this fold's training patties.
        model = PLSRegression(n_components=config.n_components, scale=False)
        model.fit(spectra[~test], labels[~test])
        scores[test] = np.asarray(model.predict(spectra[test])).reshape(-1)
    return scores


def run_day_probe(
    spectra: NDArray[np.float64], design: ProbeDesign, config: AuditConfig
) -> ProbeResult:
    """Fit fresh PLS models on each saved fold and each null permutation.

    Parameters
    ----------
    spectra : (n_patties, n_bands) float64
        Raw or stateless B1-transformed spectra, aligned with ``design.codes``.
    design : ProbeDesign
        Precomputed patty-level randomisation; identical across preprocessing variants.
    config : AuditConfig
        Fixed component count and run dimensions.
    """
    _validate_design(design, config)
    if spectra.shape[0] != len(design.codes) or not np.isfinite(spectra).all():
        raise DatasetLayoutError("probe spectra must be finite and aligned with patty codes")
    predictions, repeat_rows, null_rows = [], [], []
    observed_accuracy = 0.0
    for permutation, labels in enumerate(design.labels):
        accuracies, aucs = [], []
        for repeat, assignments in enumerate(design.test_fold[permutation]):
            scores = _predict_repeat(spectra, labels, assignments, config)
            accuracy = float(np.mean((scores >= DAY_SCORE_THRESHOLD) == labels))
            auc = float(roc_auc_score(labels, scores))
            accuracies.append(accuracy)
            aucs.append(auc)
            if permutation == 0:
                predictions.append(
                    pd.DataFrame(
                        {
                            "code": design.codes,
                            "repeat": repeat,
                            "fold": assignments,
                            "true_day": labels,
                            "score": scores,
                            "pred_day": (scores >= DAY_SCORE_THRESHOLD).astype(int),
                        }
                    )
                )
                repeat_rows.append({"repeat": repeat, "accuracy": accuracy, "auc": auc})
        if permutation == 0:
            observed_accuracy = float(np.mean(accuracies))
        else:
            null_rows.append(
                {
                    "permutation": permutation,
                    "accuracy": float(np.mean(accuracies)),
                    "auc": float(np.mean(aucs)),
                }
            )
        if permutation % 100 == 0:
            logger.info("day probe: %d/%d permutations", permutation, config.n_permutations)
    null = pd.DataFrame(null_rows)
    p_value = (1 + int((null.accuracy >= observed_accuracy).sum())) / (config.n_permutations + 1)
    return ProbeResult(
        pd.concat(predictions, ignore_index=True), pd.DataFrame(repeat_rows), null, p_value
    )


def describe_pca(
    spectra: NDArray[np.float64], table: pd.DataFrame, config: AuditConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit descriptive two-component PCA separately per cell and preprocessing variant.

    Parameters
    ----------
    spectra : (n_patties, n_bands) float64
        Reduced mean reflectance spectra in ``table`` order.
    table : DataFrame
        Aligned catalogue with code, cell and day. PCA uses all patties of each selected
        cell for visualisation only; these fits never enter the predictive day probe.
    config : AuditConfig
        Cells and SG window.
    """
    scores, variance = [], []
    for preprocessing in PREPROCESSINGS:
        transformed = prepare_probe_spectra(spectra, preprocessing, config.sg_window)
        for cell in config.pca_cells:
            mask = table.cell.to_numpy() == cell
            subset = table.loc[mask, ["code", "cell", "day"]].copy()
            if len(subset) < 3 or subset.day.nunique() < 2:  # noqa: PLR2004 - PCA across days
                raise DatasetLayoutError(f"PCA cell {cell} needs >=3 patties across >=2 days")
            pca = PCA(n_components=2, svd_solver="full")
            coordinates = pca.fit_transform(transformed[mask])
            subset["preprocessing"] = preprocessing
            subset["pc1"], subset["pc2"] = coordinates[:, 0], coordinates[:, 1]
            scores.append(subset)
            variance.append(
                {
                    "cell": cell,
                    "preprocessing": preprocessing,
                    "pc1": float(pca.explained_variance_ratio_[0]),
                    "pc2": float(pca.explained_variance_ratio_[1]),
                }
            )
    return pd.concat(scores, ignore_index=True), pd.DataFrame(variance)
