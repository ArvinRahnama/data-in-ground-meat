"""Seeded, patty-balanced training draws and fixed validation subsets (04 section 6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from data_in_beef.data.sources import InstanceSource
from data_in_beef.spectra.augment import binned_indices

__all__ = ["EpochSpectra", "sample_epoch", "validation_indices"]


def sample_mean_epoch(
    source: InstanceSource,
    codes: Sequence[str],
    rng: np.random.Generator,
    *,
    draws: int = 16,
) -> EpochSpectra:
    """Draw one full mean and fresh half-pixel subset means per training patty.

    Each subset contains ceil(n_pixels/2) distinct pixels, chosen as the
    smallest of independent uniform keys (a uniform random subset). Means are
    computed before channel construction. All patties have equal weight,
    including when their masks contain different numbers of pixels.
    """
    _check_codes(codes)
    if draws < 1:
        raise ValueError("draws must be positive")
    batches = []
    for code in codes:
        raw = source.instances(code)
        if len(raw) == 0:
            raise ValueError("mean training requires non-empty patties")
        means = np.empty((draws, raw.shape[1]), dtype=np.float32)
        means[0] = raw.mean(axis=0, dtype=np.float64)
        if draws > 1:
            half = (len(raw) + 1) // 2
            keys = rng.random((draws - 1, len(raw)))
            chosen = np.argpartition(keys, half - 1, axis=1)[:, :half]
            weights = np.zeros((draws - 1, len(raw)), dtype=np.float32)
            np.put_along_axis(weights, chosen, np.float32(1 / half), axis=1)
            means[1:] = weights @ raw.astype(np.float32, copy=False)
        batches.append(means)
    membership = np.repeat(np.arange(len(codes), dtype=np.int64), draws)
    order = rng.permutation(len(membership))
    return EpochSpectra(tuple(codes), np.concatenate(batches)[order], membership[order])


@dataclass(frozen=True)
class EpochSpectra:
    """Shuffled raw spectra and their patty membership for a single epoch.

    Attributes
    ----------
    codes : tuple of str
        Explicitly supplied training patty codes, in caller order.
    spectra : (n_patties * pixels_per_patty, n_bands) float32
        Raw reflectance, optionally averaged within each patty. Batch-level
        spectral augmentation and preprocessing follow this sampling step.
    patty_index : (n_patties * pixels_per_patty,) int64
        Index into ``codes`` for every row, aligned after shuffling.
    """

    codes: tuple[str, ...]
    spectra: NDArray[np.float32]
    patty_index: NDArray[np.int64]


def _check_codes(codes: Sequence[str]) -> None:
    if not codes or len(codes) != len(set(codes)):
        raise ValueError("patty codes must be non-empty and unique")


def sample_epoch(  # noqa: PLR0913 - explicit sampler configuration and randomness
    source: InstanceSource,
    codes: Sequence[str],
    rng: np.random.Generator,
    *,
    pixels_per_patty: int = 256,
    binning_p: float = 0.5,
    binning_sizes: tuple[int, ...] = (2, 4),
    replace: bool = False,
) -> EpochSpectra:
    """Draw equally many pixels per patty, bin within patties, then shuffle.

    The anchor pixels are drawn without replacement and fresh on each call.
    Additional binning pixels may overlap other draws from the same patty.
    Undersized patties are rejected unless ``replace`` is set explicitly; then
    their anchors are drawn with replacement (microNIR, ADR-0012). Synthetic
    fixtures should otherwise request a smaller ``pixels_per_patty``.
    Only ``codes`` are accessed; their train/validation disjointness belongs to
    the trainer. Randomness comes exclusively from the supplied generator.
    """
    _check_codes(codes)
    if pixels_per_patty < 1 or not 0 <= binning_p <= 1:
        raise ValueError("pixels_per_patty must be positive and binning_p must be in [0, 1]")
    if not binning_sizes or min(binning_sizes) < 1:
        raise ValueError("binning_sizes must contain positive integers")
    batches = []
    for code in codes:
        spectra = source.instances(code)
        if spectra.ndim != 2 or len(spectra) == 0:  # noqa: PLR2004 - (instances, bands)
            raise ValueError(f"patty {code}: need a non-empty (instances, bands) array")
        if len(spectra) < pixels_per_patty and not replace:
            raise ValueError(f"patty {code}: need at least {pixels_per_patty} pixel spectra")
        indices, weights = binned_indices(
            spectra.shape[0], pixels_per_patty, binning_p, binning_sizes, rng
        )
        batches.append(np.sum(spectra[indices] * weights[:, :, None], axis=1))
    spectra = np.concatenate(batches).astype(np.float32)
    membership = np.repeat(np.arange(len(codes), dtype=np.int64), pixels_per_patty)
    order = rng.permutation(membership.size)
    return EpochSpectra(tuple(codes), spectra[order], membership[order])


def validation_indices(
    source: InstanceSource,
    codes: Sequence[str],
    rng: np.random.Generator,
    *,
    max_pixels: int = 1024,
) -> dict[str, NDArray[np.int64]]:
    """Select sorted, distinct pixel indices once for fixed validation inference.

    Returns an int64 index array per patty, length ``min(max_pixels, n_pixels)``.
    The trainer must retain these indices across epochs. Sorting preserves the
    source's pixel order, and all pixels are retained for undersized patties.
    """
    _check_codes(codes)
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    selected = {}
    for code in codes:
        n_pixels = source.instances(code).shape[0]
        if n_pixels == 0:
            raise ValueError(f"patty {code}: validation needs at least one pixel")
        indices = rng.choice(n_pixels, min(max_pixels, n_pixels), replace=False)
        selected[code] = np.sort(indices).astype(np.int64)
    return selected
