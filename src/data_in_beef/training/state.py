"""Training-only channel statistics, learning-rate schedule and best-weight restoration."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from torch import Tensor, nn

from data_in_beef.config import PreprocessConfig, TrainingConfig
from data_in_beef.spectra.preprocess import input_channels

__all__ = ["EarlyStopping", "fit_standardisation", "learning_rate"]

_MIN_SCALE = 1e-12


def fit_standardisation(
    arrays: Mapping[str, NDArray[np.float32]],
    config: PreprocessConfig,
    rng: np.random.Generator,
    limit: int = 200_000,
) -> tuple[NDArray[np.float32], NDArray[np.float32], int]:
    """Fit (n_channels, bands) means/scales on a uniform subset of training pixels only.

    Arrays contain raw (pixels, bands) float32 reflectance by patty. Draw at most
    ``limit`` distinct pixels globally, then accumulate channel moments in float64
    batches. Returns float32 means/scales and the number of fitted pixels.
    """
    if not arrays or limit < 1 or any(len(a) == 0 for a in arrays.values()):
        raise ValueError("statistics require non-empty training patties and a positive limit")
    counts = np.asarray([len(a) for a in arrays.values()], dtype=np.int64)
    n = min(limit, int(counts.sum()))
    selected = np.sort(rng.choice(int(counts.sum()), n, replace=False))
    shape = (len(config.channels), next(iter(arrays.values())).shape[1])
    total, squares = np.zeros(shape), np.zeros(shape)
    offset = 0
    for array in arrays.values():
        indices = selected[(selected >= offset) & (selected < offset + len(array))] - offset
        for start in range(0, len(indices), 2048):
            channels = input_channels(
                array[indices[start : start + 2048]],
                config.channels,
                config.sg_window,
                config.sg_polyorder,
            ).astype(np.float64)
            total += channels.sum(axis=0)
            squares += np.square(channels).sum(axis=0)
        offset += len(array)
    mean = total / n
    scale = np.sqrt(np.maximum(squares / n - mean**2, 0))
    scale = np.where(scale < _MIN_SCALE, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32), n


def learning_rate(epoch: int, config: TrainingConfig) -> float:
    """Return the learning rate of a zero-based epoch: linear warmup then cosine."""
    if not 0 <= epoch < config.max_epochs:
        raise ValueError("epoch outside configured training schedule")
    if epoch < config.warmup_epochs:
        return config.lr * (epoch + 1) / config.warmup_epochs
    progress = (epoch - config.warmup_epochs) / max(1, config.max_epochs - config.warmup_epochs - 1)
    return config.min_lr + (config.lr - config.min_lr) * (1 + math.cos(math.pi * progress)) / 2


@dataclass
class EarlyStopping:
    """Keep CPU copies of the strict best validation epoch; ties consume patience."""

    patience: int
    best_loss: float = math.inf
    best_epoch: int = 0
    stale_epochs: int = 0
    weights: dict[str, Tensor] = field(default_factory=dict)

    def update(self, epoch: int, loss: float, module: nn.Module) -> bool:
        """Record an epoch (one-based) and return whether training should stop."""
        if not math.isfinite(loss):
            raise RuntimeError("non-finite validation loss")
        if loss < self.best_loss:
            self.best_loss, self.best_epoch, self.stale_epochs = loss, epoch, 0
            self.weights = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
        else:
            self.stale_epochs += 1
        return self.stale_epochs >= self.patience

    def restore(self, module: nn.Module) -> None:
        """Restore all parameters and buffers, including batch-normalisation statistics."""
        if not self.weights:
            raise RuntimeError("no best epoch has been recorded")
        module.load_state_dict(self.weights)
        module.eval()
