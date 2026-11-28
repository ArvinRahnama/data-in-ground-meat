"""Training augmentations of raw reflectance spectra (04 section 6).

Binning draws index groups within one patty (NumPy, used by the sampler); tilt, band shift and
noise act on a torch batch. No augmentation ever mixes spectra of different patties.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

__all__ = [
    "AugmentSettings",
    "augment_batch",
    "band_shift",
    "binned_indices",
    "gaussian_noise",
    "tilt",
]


@dataclass(frozen=True, slots=True)
class AugmentSettings:
    """Probabilities and strengths of the batch augmentations; ``p = 0`` disables one."""

    tilt_p: float = 0.5
    tilt_max_slope: float = 0.05
    shift_p: float = 0.3
    shift_max_bands: float = 1.0
    noise_p: float = 1.0
    noise_sigma: float = 0.002


def binned_indices(
    n_available: int,
    n_draws: int,
    p: float,
    sizes: Sequence[int],
    rng: np.random.Generator,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Draw instance indices of one patty, optionally binned (averaged) in small groups.

    Each of the ``n_draws`` samples is, with probability ``p``, the mean of ``b`` distinct
    instances (``b`` drawn uniformly from ``sizes``), otherwise a single instance. Samples are
    drawn without replacement across the patty when there are enough instances.

    Returns
    -------
    indices : (n_draws, max_size) int64
        Instance indices of each sample (unused slots repeat the first index).
    weights : (n_draws, max_size) float32
        Averaging weights; each row sums to 1.
    """
    if n_available < 1:
        raise ValueError("a patty needs at least one instance")
    width = max([1, *sizes])
    replace = n_available < n_draws
    first = rng.choice(n_available, size=n_draws, replace=replace)
    indices = np.repeat(first[:, None], width, axis=1).astype(np.int64)
    weights = np.zeros((n_draws, width), dtype=np.float32)
    weights[:, 0] = 1.0
    if p <= 0 or not sizes:
        return indices, weights
    binned = np.flatnonzero(rng.random(n_draws) < p)
    for row in binned:
        b = min(int(rng.choice(sizes)), n_available)
        if b <= 1:
            continue
        others = rng.choice(n_available, size=b, replace=False)
        others = others[others != first[row]][: b - 1]
        group = np.concatenate([[first[row]], others])
        indices[row, : group.size] = group
        weights[row] = 0.0
        weights[row, : group.size] = 1.0 / group.size
    return indices, weights


def _selected(batch: int, p: float, generator: torch.Generator, device: torch.device) -> Tensor:
    """Return a (batch, 1) float mask of rows selected with probability ``p``."""
    return (torch.rand(batch, 1, generator=generator, device=device) < p).to(torch.float32)


def tilt(x: Tensor, p: float, max_slope: float, generator: torch.Generator) -> Tensor:
    """Multiply by a random linear baseline tilt ``1 + s · t``, ``t ∈ [-0.5, 0.5]`` over bands."""
    if p <= 0:
        return x
    batch, n_bands = x.shape
    t = torch.linspace(-0.5, 0.5, n_bands, device=x.device)
    slope = (torch.rand(batch, 1, generator=generator, device=x.device) * 2 - 1) * max_slope
    slope = slope * _selected(batch, p, generator, x.device)
    return x * (1 + slope * t)


def band_shift(x: Tensor, p: float, max_bands: float, generator: torch.Generator) -> Tensor:
    """Shift spectra by a random fraction of bands ``u ~ U(-m, m)`` with linear interpolation."""
    if p <= 0:
        return x
    batch, n_bands = x.shape
    shift = (torch.rand(batch, 1, generator=generator, device=x.device) * 2 - 1) * max_bands
    shift = shift * _selected(batch, p, generator, x.device)
    position = torch.arange(n_bands, device=x.device, dtype=x.dtype).expand(batch, -1) - shift
    position = position.clamp(0, n_bands - 1)
    low = position.floor().long()
    high = (low + 1).clamp(max=n_bands - 1)
    frac = position - low.to(x.dtype)
    return torch.gather(x, 1, low) * (1 - frac) + torch.gather(x, 1, high) * frac


def gaussian_noise(x: Tensor, p: float, sigma: float, generator: torch.Generator) -> Tensor:
    """Add Gaussian noise of standard deviation ``sigma`` to selected spectra."""
    if p <= 0 or sigma <= 0:
        return x
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype) * sigma
    return x + noise * _selected(x.shape[0], p, generator, x.device)


def augment_batch(x: Tensor, settings: AugmentSettings, generator: torch.Generator) -> Tensor:
    """Apply tilt, band shift and noise, in that order, to a batch (B, L) of raw spectra."""
    x = tilt(x, settings.tilt_p, settings.tilt_max_slope, generator)
    x = band_shift(x, settings.shift_p, settings.shift_max_bands, generator)
    return gaussian_noise(x, settings.noise_p, settings.noise_sigma, generator)
