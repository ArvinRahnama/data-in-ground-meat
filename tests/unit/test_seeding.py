from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from data_in_beef.utils.seeding import MAX_FOLDS_PER_REPEAT, derive_seed, make_rng, seed_everything


@pytest.mark.parametrize(
    ("base_seed", "repeat", "fold", "expected"),
    [(0, 0, 0, 0), (0, 2, 3, 2003), (7, 1, 4, 1011)],
)
def test_derive_seed_formula(base_seed: int, repeat: int, fold: int, expected: int) -> None:
    assert derive_seed(base_seed, repeat, fold) == expected


@pytest.mark.parametrize(
    ("base_seed", "repeat", "fold"),
    [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 0, MAX_FOLDS_PER_REPEAT)],
)
def test_derive_seed_rejects_invalid_components(base_seed: int, repeat: int, fold: int) -> None:
    with pytest.raises(ValueError, match="seed components"):
        derive_seed(base_seed, repeat, fold)


def test_derived_seeds_are_unique_within_an_experiment() -> None:
    seeds = {derive_seed(0, repeat, fold) for repeat in range(20) for fold in range(25)}
    assert len(seeds) == 20 * 25


def test_make_rng_is_reproducible() -> None:
    np.testing.assert_array_equal(make_rng(5).random(4), make_rng(5).random(4))


def test_seed_everything_reproduces_python_numpy_and_torch() -> None:
    def draw() -> tuple[float, float, torch.Tensor]:
        # The legacy global NumPy RNG is exactly what seed_everything protects.
        return random.random(), np.random.random(), torch.rand(3)  # noqa: NPY002

    seed_everything(123)
    first = draw()
    seed_everything(123)
    second = draw()
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
