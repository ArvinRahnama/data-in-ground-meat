"""HSI readers: cubes, masks, unfolded matrices, mean spectra and references.

All readers validate shapes and variable names at the boundary and raise
:class:`DatasetLayoutError` with the offending path (02 sections 3 and 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
from numpy.typing import NDArray
from PIL import Image

from data_in_beef.errors import DatasetLayoutError

__all__ = [
    "BAND_REC_START",
    "HSI_DIR",
    "N_BANDS",
    "AllMean",
    "HsiPaths",
    "hsi_paths",
    "read_all_mean",
    "read_cube",
    "read_mask",
    "read_mean",
    "read_reference_profile",
    "read_unfolded",
    "unfolded_rows",
]

HSI_DIR = "HSI"
N_BANDS = 256
# The first 32 bands have low SNR; the reduced axis ``wvrec`` is ``wv[32:]`` (02 section 5).
BAND_REC_START = 32


@dataclass(frozen=True, slots=True)
class HsiPaths:
    """Paths of the HSI files of one patty."""

    raw_cube: Path
    cube: Path
    mask: Path
    unfolded: Path
    mean: Path


def hsi_paths(data_root: Path, code: str, day: str) -> HsiPaths:
    """Return the HSI file paths of a patty acquired on ``day``."""
    hsi = data_root / HSI_DIR
    return HsiPaths(
        raw_cube=hsi / day / f"{code}-fhs.mat",
        cube=hsi / "cubes" / f"{code}-nhs.mat",
        mask=hsi / "gtruth" / f"{code}-gtruth.png",
        unfolded=hsi / "unfolded" / f"{code}-2D.mat",
        mean=hsi / "meanSpectra" / f"{code}-mean.mat",
    )


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DatasetLayoutError(f"missing dataset file: {path}")
    try:
        return scipy.io.loadmat(path)  # type: ignore[no-any-return]
    except (ValueError, OSError) as err:
        raise DatasetLayoutError(f"{path}: not a readable MATLAB v5 file: {err}") from err


def _variable(mat: dict[str, Any], name: str, path: Path) -> NDArray[Any]:
    if name not in mat:
        found = sorted(k for k in mat if not k.startswith("__"))
        raise DatasetLayoutError(f"{path}: variable '{name}' not found (found {found})")
    return np.asarray(mat[name])


def read_cube(path: Path) -> NDArray[np.float32]:
    """Read a normalised (``-nhs``) or raw (``-fhs``) hypercube.

    Returns
    -------
    (n_rows, n_columns, 256) float32
        Reflectance cube; rows depend on the patty, columns on the camera (320).
    """
    cube = _variable(_load(path), "hsImage", path)
    if cube.ndim != 3 or cube.shape[2] != N_BANDS:  # noqa: PLR2004 - (rows, columns, bands)
        raise DatasetLayoutError(f"{path}: expected (rows, columns, {N_BANDS}), got {cube.shape}")
    return cube.astype(np.float32)


def read_mask(path: Path) -> NDArray[np.bool_]:
    """Read a ground-truth patty mask.

    Returns
    -------
    (n_rows, n_columns) bool
        True on patty pixels.
    """
    if not path.is_file():
        raise DatasetLayoutError(f"missing dataset file: {path}")
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2:  # noqa: PLR2004 - masks are single-channel images
        raise DatasetLayoutError(f"{path}: expected a single-channel mask, got shape {mask.shape}")
    return mask > 0


def read_unfolded(path: Path) -> NDArray[np.float32]:
    """Read an unfolded matrix of masked pixel spectra (with the authors' repairs).

    Returns
    -------
    (n_pixels, 256) float32
        One reflectance spectrum per masked pixel, in row-major mask order (02 section 6).
    """
    unfolded = _variable(_load(path), "unfoldedHypercube", path)
    if unfolded.ndim != 2 or unfolded.shape[1] != N_BANDS:  # noqa: PLR2004 - (pixels, bands)
        raise DatasetLayoutError(f"{path}: expected (n_pixels, {N_BANDS}), got {unfolded.shape}")
    return unfolded.astype(np.float32)


def unfolded_rows(path: Path) -> int:
    """Return the number of pixel rows of an unfolded file without loading its data."""
    if not path.is_file():
        raise DatasetLayoutError(f"missing dataset file: {path}")
    for name, shape, _ in scipy.io.whosmat(path):
        if name == "unfoldedHypercube":
            return int(shape[0])
    raise DatasetLayoutError(f"{path}: variable 'unfoldedHypercube' not found")


def read_mean(path: Path) -> NDArray[np.float32]:
    """Read a per-patty mean spectrum.

    Returns
    -------
    (256,) float32
    """
    mean = _variable(_load(path), "meanSpectra", path).reshape(-1)
    if mean.shape != (N_BANDS,):
        raise DatasetLayoutError(f"{path}: expected {N_BANDS} values, got {mean.shape}")
    return mean.astype(np.float32)


@dataclass(frozen=True, slots=True)
class AllMean:
    """Content of ``meanSpectra/All_mean.mat``.

    Attributes
    ----------
    codes : tuple of str
        Patty codes in file order.
    protein_file_codes : (n,) int64
        Dataset protein codes 1–4.
    levels : (n,) int64
        Inclusion levels in % w/w.
    spectra : (n, 256) float32
        Mean reflectance spectra (``hsAll``).
    wavelengths_nm : (256,) float64
        Band centres (``wv``).
    """

    codes: tuple[str, ...]
    protein_file_codes: NDArray[np.int64]
    levels: NDArray[np.int64]
    spectra: NDArray[np.float32]
    wavelengths_nm: NDArray[np.float64]


def read_all_mean(path: Path) -> AllMean:
    """Read ``All_mean.mat`` and check that its variables are mutually consistent."""
    mat = _load(path)
    labels = _variable(mat, "allLabels", path).reshape(-1)
    protein = _variable(mat, "protein", path).reshape(-1)
    percentage = _variable(mat, "percentage", path).reshape(-1)
    spectra = _variable(mat, "hsAll", path)
    wavelengths = _variable(mat, "wv", path).reshape(-1)
    n = labels.shape[0]
    if not (protein.shape[0] == percentage.shape[0] == spectra.shape[0] == n):
        raise DatasetLayoutError(
            f"{path}: allLabels, protein, percentage and hsAll differ in length"
        )
    if spectra.shape[1:] != (N_BANDS,) or wavelengths.shape != (N_BANDS,):
        raise DatasetLayoutError(f"{path}: expected {N_BANDS} bands in hsAll and wv")
    codes = tuple(f"{round(v):05d}" for v in labels)
    return AllMean(
        codes=codes,
        protein_file_codes=np.rint(protein).astype(np.int64),
        levels=np.rint(percentage).astype(np.int64),
        spectra=spectra.astype(np.float32),
        wavelengths_nm=wavelengths.astype(np.float64),
    )


def read_reference_profile(day_dir: Path, kind: str) -> NDArray[np.float64]:
    """Read the white or black reference profile of one acquisition day.

    Most days name the files ``White-profile.mat`` / ``Black-profile.mat``; day ``250205`` uses
    ``White01-profile.mat`` / ``Black01-profile.mat`` (02 section 3). Both are accepted.

    Parameters
    ----------
    day_dir : Path
        Acquisition-day folder, e.g. ``HSI/250124``.
    kind : {"white", "black"}
        Which reference to read.

    Returns
    -------
    (n_columns, 256) float64
        Average maximum (white) or minimum (black) signal per column and band.
    """
    names = {
        "white": (("White-profile.mat", "White01-profile.mat"), "perfilMaximos"),
        "black": (("Black-profile.mat", "Black01-profile.mat"), "perfilMinimos"),
    }
    if kind not in names:
        raise ValueError(f"kind must be 'white' or 'black', got {kind!r}")
    file_names, variable = names[kind]
    candidates = [day_dir / "references" / name for name in file_names]
    path = next((c for c in candidates if c.is_file()), candidates[0])
    profile = _variable(_load(path), variable, path)
    if profile.ndim != 2 or profile.shape[1] != N_BANDS:  # noqa: PLR2004 - (columns, bands)
        raise DatasetLayoutError(f"{path}: expected (columns, {N_BANDS}), got {profile.shape}")
    return profile.astype(np.float64)
