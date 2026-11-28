"""Spectral pre-processing, NumPy reference implementation (04 section 3).

Every function is pure and works along the last axis (bands). The torch twin in
:mod:`data_in_beef.spectra.preprocess_torch` must agree with these functions to 1e-5.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import scipy.signal
from numpy.typing import NDArray

__all__ = [
    "CHANNELS",
    "input_channels",
    "msc",
    "savgol",
    "savgol_operator",
    "snv",
]

CHANNELS = ("snv", "sg1")
# Standard deviations below this are treated as 1 so flat spectra do not explode.
_MIN_STD = 1e-12


def snv(spectra: NDArray[np.floating]) -> NDArray[np.float64]:
    """Apply the standard normal variate (SNV) to every spectrum.

    Parameters
    ----------
    spectra : (..., n_bands) float
        Reflectance or absorbance spectra.

    Returns
    -------
    (..., n_bands) float64
        Each spectrum centred to mean 0 and scaled to unit (population) standard deviation.
    """
    x = np.asarray(spectra, dtype=np.float64)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / np.where(std < _MIN_STD, 1.0, std)


def savgol(
    spectra: NDArray[np.floating], window: int, polyorder: int, deriv: int = 0
) -> NDArray[np.float64]:
    """Savitzky–Golay smoothing or derivative along the bands (``mode="interp"``).

    Parameters
    ----------
    spectra : (..., n_bands) float
        Input spectra.
    window : int
        Odd window length in bands.
    polyorder : int
        Polynomial order, smaller than ``window``.
    deriv : int, default 0
        Derivative order (0 = smoothing). The derivative is per band, not per nanometre.
    """
    x = np.asarray(spectra, dtype=np.float64)
    return np.asarray(
        scipy.signal.savgol_filter(x, window, polyorder, deriv=deriv, axis=-1, mode="interp"),
        dtype=np.float64,
    )


@lru_cache(maxsize=32)
def _operator(n_bands: int, window: int, polyorder: int, deriv: int) -> NDArray[np.float64]:
    identity = np.eye(n_bands)
    operator = scipy.signal.savgol_filter(
        identity, window, polyorder, deriv=deriv, axis=-1, mode="interp"
    )
    operator.setflags(write=False)
    return np.asarray(operator, dtype=np.float64)


def savgol_operator(n_bands: int, window: int, polyorder: int, deriv: int) -> NDArray[np.float64]:
    """Return the matrix ``F`` with ``savgol(x) == x @ F`` for spectra of ``n_bands`` bands.

    The Savitzky–Golay filter with ``mode="interp"`` is linear, so applying it to the identity
    gives its exact operator, edges included. The torch twin multiplies by this matrix.

    Returns
    -------
    (n_bands, n_bands) float64, read-only
    """
    return _operator(n_bands, window, polyorder, deriv)


def msc(spectra: NDArray[np.floating], reference: NDArray[np.floating]) -> NDArray[np.float64]:
    """Multiplicative scatter correction against a reference spectrum.

    Each spectrum ``x`` is regressed on the reference, ``x ≈ a + b · ref``, and replaced by
    ``(x - a) / b``.

    Parameters
    ----------
    spectra : (n, n_bands) float
        Spectra to correct.
    reference : (n_bands,) float
        Reference spectrum, normally the mean training spectrum.
    """
    x = np.asarray(spectra, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    design = np.column_stack([np.ones_like(ref), ref])
    coefficients, *_ = np.linalg.lstsq(design, x.T, rcond=None)
    offset, slope = coefficients[0][:, None], coefficients[1][:, None]
    corrected = (x - offset) / np.where(np.abs(slope) < _MIN_STD, 1.0, slope)
    return np.asarray(corrected, dtype=np.float64)


def input_channels(
    spectra: NDArray[np.floating], channels: Sequence[str], window: int, polyorder: int
) -> NDArray[np.float32]:
    """Build the PSNet input channels of raw spectra (04 section 3, steps 2–4).

    ``"snv"`` is the SNV spectrum; ``"sg1"`` is the Savitzky–Golay first derivative of the SNV
    spectrum. Per-band standardisation (step 5) is fitted per fold and applied by the model.

    Parameters
    ----------
    spectra : (n, n_bands) float
        Band-selected raw spectra.
    channels : sequence of {"snv", "sg1"}
        Channels to stack, in order.
    window, polyorder : int
        Savitzky–Golay parameters.

    Returns
    -------
    (n, n_channels, n_bands) float32
    """
    unknown = set(channels) - set(CHANNELS)
    if unknown or not channels:
        raise ValueError(f"channels must be a non-empty subset of {CHANNELS}, got {list(channels)}")
    base = snv(spectra)
    built = {"snv": base}
    if "sg1" in channels:
        built["sg1"] = savgol(base, window, polyorder, deriv=1)
    return np.stack([built[c] for c in channels], axis=1).astype(np.float32)
