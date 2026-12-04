"""Instance sources: the spectra ("instances") of each patty for one instrument and representation.

Models read data only through :class:`InstanceSource`, so PSNet and the baselines, HSI and
microNIR, pixels and means all share one evaluation loop (06 section 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from data_in_beef.data.cache import DatasetCache
from data_in_beef.data.hsi_files import BAND_REC_START, N_BANDS

__all__ = [
    "SOURCE_KINDS",
    "HsiMeanSource",
    "HsiPixelSource",
    "InstanceSource",
    "MicroNirSource",
    "SourceKind",
    "make_source",
]

SourceKind = Literal["hsi_pixels", "hsi_mean", "micronir_scans", "micronir_mean"]
SOURCE_KINDS: tuple[SourceKind, ...] = ("hsi_pixels", "hsi_mean", "micronir_scans", "micronir_mean")


class InstanceSource(Protocol):
    """Spectra of each patty for one instrument and representation."""

    @property
    def name(self) -> SourceKind:
        """Return the source kind."""
        ...

    @property
    def wavelengths_nm(self) -> NDArray[np.float64]:
        """Return the band centres, shape (n_bands,)."""
        ...

    def instances(self, code: str) -> NDArray[np.float32]:
        """Return the spectra of a patty, shape (n_instances, n_bands)."""
        ...

    def coords(self, code: str) -> NDArray[np.int16] | None:
        """Return (row, column) of each instance in its cube, or None if not an image."""
        ...


def _check_bands(band_start: int, band_stop: int) -> None:
    if not 0 <= band_start < band_stop <= N_BANDS:
        raise ValueError(
            f"band range must satisfy 0 <= start < stop <= {N_BANDS}, got {band_start}:{band_stop}"
        )


@dataclass(frozen=True)
class HsiPixelSource:
    """Masked HSI pixel spectra; by default the 224 bands of ``wvrec`` (02 section 5)."""

    cache: DatasetCache
    band_start: int = BAND_REC_START
    band_stop: int = N_BANDS

    def __post_init__(self) -> None:
        """Validate the band range."""
        _check_bands(self.band_start, self.band_stop)

    @property
    def name(self) -> SourceKind:
        """Return ``"hsi_pixels"``."""
        return "hsi_pixels"

    @property
    def wavelengths_nm(self) -> NDArray[np.float64]:
        """Return the selected band centres."""
        return self.cache.hsi_wavelengths_nm[self.band_start : self.band_stop]

    def instances(self, code: str) -> NDArray[np.float32]:
        """Return the pixel spectra of a patty, shape (n_pixels, n_bands), as a copy."""
        start, stop = self.cache.pixel_ranges[code]
        return np.array(
            self.cache.pixels[start:stop, self.band_start : self.band_stop], dtype=np.float32
        )

    def coords(self, code: str) -> NDArray[np.int16]:
        """Return the (row, column) of every pixel, shape (n_pixels, 2)."""
        start, stop = self.cache.pixel_ranges[code]
        return np.array(self.cache.coords[start:stop], dtype=np.int16)


@dataclass(frozen=True)
class HsiMeanSource:
    """One mean HSI spectrum per patty (``hsAll``; ``hsAllrec`` with the default bands)."""

    cache: DatasetCache
    band_start: int = BAND_REC_START
    band_stop: int = N_BANDS

    def __post_init__(self) -> None:
        """Validate the band range."""
        _check_bands(self.band_start, self.band_stop)

    @property
    def name(self) -> SourceKind:
        """Return ``"hsi_mean"``."""
        return "hsi_mean"

    @property
    def wavelengths_nm(self) -> NDArray[np.float64]:
        """Return the selected band centres."""
        return self.cache.hsi_wavelengths_nm[self.band_start : self.band_stop]

    def instances(self, code: str) -> NDArray[np.float32]:
        """Return the mean spectrum of a patty, shape (1, n_bands)."""
        row = self.cache.catalog.position(code)
        return np.array(
            self.cache.means[row : row + 1, self.band_start : self.band_stop], dtype=np.float32
        )

    def coords(self, code: str) -> None:
        """Return None: a mean spectrum has no position."""
        return None


@dataclass(frozen=True)
class MicroNirSource:
    """microNIR scans of each patty (5 instances), or their average (1 instance)."""

    cache: DatasetCache
    average: bool = False

    @property
    def name(self) -> SourceKind:
        """Return ``"micronir_mean"`` or ``"micronir_scans"``."""
        return "micronir_mean" if self.average else "micronir_scans"

    @property
    def wavelengths_nm(self) -> NDArray[np.float64]:
        """Return the 125 microNIR band centres."""
        return self.cache.micronir_wavelengths_nm

    def instances(self, code: str) -> NDArray[np.float32]:
        """Return the scans (n_scans, 125) or their average (1, 125)."""
        start, stop = self.cache.micronir_ranges[code]
        scans = np.array(self.cache.micronir[start:stop], dtype=np.float32)
        return scans.mean(axis=0, keepdims=True, dtype=np.float32) if self.average else scans

    def coords(self, code: str) -> None:
        """Return None: scan positions were not recorded."""
        return None


def make_source(
    cache: DatasetCache,
    kind: SourceKind,
    band_start: int = BAND_REC_START,
    band_stop: int = N_BANDS,
) -> InstanceSource:
    """Return the source of ``kind``; the band range applies to HSI sources only."""
    if kind == "hsi_pixels":
        return HsiPixelSource(cache, band_start, band_stop)
    if kind == "hsi_mean":
        return HsiMeanSource(cache, band_start, band_stop)
    if kind == "micronir_scans":
        return MicroNirSource(cache, average=False)
    if kind == "micronir_mean":
        return MicroNirSource(cache, average=True)
    raise ValueError(f"unknown source kind {kind!r}; expected one of {SOURCE_KINDS}")
