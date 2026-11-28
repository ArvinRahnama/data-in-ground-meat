"""Spectral pre-processing as batched torch operations, the GPU twin of ``preprocess``.

The Savitzky–Golay filter is applied as a matrix product with the exact operator computed by
:func:`data_in_beef.spectra.preprocess.savgol_operator`, so edges match ``mode="interp"``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from data_in_beef.spectra.preprocess import CHANNELS, savgol_operator

__all__ = ["ChannelBuilder", "snv"]

_MIN_STD = 1e-12


def snv(spectra: Tensor) -> Tensor:
    """Apply SNV along the last dimension (population standard deviation)."""
    mean = spectra.mean(dim=-1, keepdim=True)
    std = spectra.std(dim=-1, keepdim=True, correction=0)
    return (spectra - mean) / torch.where(std < _MIN_STD, torch.ones_like(std), std)


class ChannelBuilder(nn.Module):
    """Turn raw spectra (B, L) into stacked input channels (B, C, L) on any device.

    Parameters
    ----------
    n_bands : int
        Number of bands L.
    channels : sequence of {"snv", "sg1"}
        Channels to stack, in order (04 section 3).
    window, polyorder : int
        Savitzky–Golay parameters of the ``"sg1"`` channel.
    """

    sg1_operator: Tensor

    def __init__(self, n_bands: int, channels: Sequence[str], window: int, polyorder: int) -> None:
        super().__init__()
        unknown = set(channels) - set(CHANNELS)
        if unknown or not channels:
            raise ValueError(
                f"channels must be a non-empty subset of {CHANNELS}, got {list(channels)}"
            )
        self.channels = tuple(channels)
        # Copy: the cached operator is read-only and torch tensors must own writable memory.
        operator = torch.tensor(savgol_operator(n_bands, window, polyorder, 1), dtype=torch.float32)
        self.register_buffer("sg1_operator", operator, persistent=False)

    def forward(self, spectra: Tensor) -> Tensor:
        """Return the input channels of a batch of raw spectra.

        Parameters
        ----------
        spectra : (B, L) float32
            Band-selected raw spectra.

        Returns
        -------
        (B, C, L) float32
        """
        base = snv(spectra)
        built = {"snv": base}
        if "sg1" in self.channels:
            built["sg1"] = base @ self.sg1_operator
        return torch.stack([built[c] for c in self.channels], dim=1)
