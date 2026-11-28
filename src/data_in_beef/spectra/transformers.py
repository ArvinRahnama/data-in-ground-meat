"""scikit-learn-compatible spectral transformers for the baseline pipelines (05 section 6).

Pipelines are described by short step names, e.g. ``("sg2", "snv", "mc")`` for the reference
study's "2nd der + SNV + MC". Every step with fitted state is fitted on training patties only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from data_in_beef.spectra.preprocess import msc, savgol, snv

__all__ = ["MSC", "SNV", "STEP_NAMES", "SavitzkyGolay", "make_steps"]

STEP_NAMES = ("snv", "msc", "sg1", "sg2", "smooth", "mc")


class SNV(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Standard normal variate (stateless)."""

    def fit(self, X: NDArray[np.floating], y: Any = None) -> Self:
        """Do nothing; SNV has no fitted state."""
        return self

    def transform(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        """Apply SNV to every spectrum."""
        return snv(X)


class SavitzkyGolay(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Savitzky–Golay smoothing or derivative (stateless)."""

    def __init__(self, window: int = 15, polyorder: int = 2, deriv: int = 1) -> None:
        self.window = window
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X: NDArray[np.floating], y: Any = None) -> Self:
        """Do nothing; the filter has no fitted state."""
        return self

    def transform(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        """Filter every spectrum."""
        return savgol(X, self.window, self.polyorder, self.deriv)


class MSC(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Multiplicative scatter correction against the mean training spectrum."""

    def fit(self, X: NDArray[np.floating], y: Any = None) -> Self:
        """Store the mean training spectrum as the reference."""
        self.reference_ = np.asarray(X, dtype=np.float64).mean(axis=0)
        return self

    def transform(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        """Correct every spectrum against the stored reference."""
        return msc(X, self.reference_)


def make_steps(names: Sequence[str], window: int = 15, polyorder: int = 2) -> list[tuple[str, Any]]:
    """Return ``(name, transformer)`` pipeline steps for short step names.

    Parameters
    ----------
    names : sequence of str
        Any of ``STEP_NAMES``: ``snv``, ``msc``, ``sg1`` / ``sg2`` (Savitzky–Golay derivatives),
        ``smooth`` (Savitzky–Golay smoothing) and ``mc`` (mean centring).
    window, polyorder : int
        Savitzky–Golay parameters (the reference study used a 15-point window).
    """
    steps: list[tuple[str, Any]] = []
    for i, name in enumerate(names):
        if name == "snv":
            step: Any = SNV()
        elif name == "msc":
            step = MSC()
        elif name in ("sg1", "sg2", "smooth"):
            deriv = {"sg1": 1, "sg2": 2, "smooth": 0}[name]
            step = SavitzkyGolay(window, polyorder, deriv)
        elif name == "mc":
            step = StandardScaler(with_std=False)
        else:
            raise ValueError(f"unknown pre-processing step {name!r}; expected one of {STEP_NAMES}")
        steps.append((f"{i}_{name}", step))
    return steps
