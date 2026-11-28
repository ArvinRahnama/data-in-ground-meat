"""Seed derivation and global seeding for reproducible runs (07 section 6)."""

from __future__ import annotations

import os
import random

import numpy as np

__all__ = ["MAX_FOLDS_PER_REPEAT", "derive_seed", "make_rng", "seed_everything"]

# Seed stride between repeats; the folds of one repeat must stay below it.
MAX_FOLDS_PER_REPEAT = 1000


def derive_seed(base_seed: int, repeat: int, fold: int) -> int:
    """Return the seed of one fold, ``base_seed + 1000 * repeat + fold``.

    Parameters
    ----------
    base_seed : int
        Experiment base seed (``evaluation.base_seed`` in the configuration).
    repeat : int
        Repeat index of the split protocol.
    fold : int
        Fold index within the repeat.

    Returns
    -------
    int
        Seed that is unique for every (repeat, fold) pair of an experiment.

    Raises
    ------
    ValueError
        If an argument is negative, or ``fold`` is not below ``MAX_FOLDS_PER_REPEAT``.
    """
    if min(base_seed, repeat, fold) < 0:
        raise ValueError(
            "seed components must be non-negative, got "
            f"base_seed={base_seed}, repeat={repeat}, fold={fold}"
        )
    if fold >= MAX_FOLDS_PER_REPEAT:
        raise ValueError(
            f"seed components allow at most {MAX_FOLDS_PER_REPEAT} folds per repeat, "
            f"got fold={fold}"
        )
    return base_seed + MAX_FOLDS_PER_REPEAT * repeat + fold


def make_rng(seed: int) -> np.random.Generator:
    """Return a NumPy random generator for ``seed``.

    Every stochastic function in the package receives a generator or a seed explicitly; this is
    the one place where generators are created.
    """
    return np.random.default_rng(seed)


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch, and optionally request deterministic torch kernels.

    Call it once per fold, before any model or CUDA work: cuBLAS reads its workspace setting
    when CUDA is initialised. Global seeding is only a safety net for third-party code; project
    code still passes explicit generators or seeds.

    Parameters
    ----------
    seed : int
        Seed, typically from :func:`derive_seed`. Must be in ``[0, 2**32)``.
    deterministic : bool, default True
        Request deterministic algorithms (warning only where none exists) and disable cuDNN
        autotuning.
    """
    # torch is imported here so that seed derivation (used by the splits) never loads it.
    import torch  # noqa: PLC0415

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - safety net for third-party code on the legacy global RNG
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
