from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from data_in_beef.training.sampling import sample_epoch, validation_indices


@dataclass
class MemorySource:
    spectra: dict[str, np.ndarray]
    accessed: list[str] = field(default_factory=list)

    def instances(self, code):
        self.accessed.append(code)
        return self.spectra[code].copy()


@pytest.fixture
def source():
    return MemorySource(
        {
            "10101": np.repeat(np.arange(32, dtype=np.float32)[:, None], 16, axis=1),
            "20101": np.repeat(np.arange(100, 164, dtype=np.float32)[:, None], 16, axis=1),
        }
    )


def test_balanced_unique_anchors_and_fresh_seeded_epochs(source):
    codes = tuple(source.spectra)
    rng = np.random.default_rng(42)
    first = sample_epoch(source, codes, rng, pixels_per_patty=16, binning_p=0)
    second = sample_epoch(source, codes, rng, pixels_per_patty=16, binning_p=0)
    replay = sample_epoch(
        source, codes, np.random.default_rng(42), pixels_per_patty=16, binning_p=0
    )
    np.testing.assert_array_equal(first.spectra, replay.spectra)
    np.testing.assert_array_equal(first.patty_index, replay.patty_index)
    assert not np.array_equal(first.spectra, second.spectra)
    assert first.spectra.shape == (32, 16)
    assert first.spectra.dtype == np.float32
    assert first.patty_index.dtype == np.int64
    for index, code in enumerate(codes):
        rows = first.spectra[first.patty_index == index, 0]
        assert len(rows) == len(np.unique(rows)) == 16
        assert np.isin(rows, source.spectra[code][:, 0]).all()


def test_binning_never_crosses_patty_boundary(source):
    source.spectra["10101"].fill(10)
    source.spectra["20101"].fill(100)
    result = sample_epoch(
        source, tuple(source.spectra), np.random.default_rng(4), pixels_per_patty=16, binning_p=1
    )
    for index, value in enumerate([10, 100]):
        assert np.all(result.spectra[result.patty_index == index] == value)


def test_sampling_accesses_only_requested_patties(source):
    sample_epoch(source, ["10101"], np.random.default_rng(4), pixels_per_patty=16)
    assert source.accessed == ["10101"]


def test_validation_subset_is_fixed_sorted_and_capped(source):
    codes = tuple(source.spectra)
    first = validation_indices(source, codes, np.random.default_rng(1), max_pixels=40)
    replay = validation_indices(source, codes, np.random.default_rng(1), max_pixels=40)
    np.testing.assert_array_equal(first["10101"], np.arange(32))
    assert len(first["20101"]) == 40
    assert np.all(np.diff(first["20101"]) > 0)
    for code in codes:
        np.testing.assert_array_equal(first[code], replay[code])


@pytest.mark.parametrize("codes", [[], ["10101", "10101"]])
def test_reject_invalid_codes(source, codes):
    with pytest.raises(ValueError, match="codes"):
        sample_epoch(source, codes, np.random.default_rng(1))
    with pytest.raises(ValueError, match="codes"):
        validation_indices(source, codes, np.random.default_rng(1))


@pytest.mark.parametrize(
    "settings",
    [{"pixels_per_patty": 0}, {"binning_p": 2}, {"binning_sizes": ()}, {"binning_sizes": (0,)}],
)
def test_reject_invalid_sampling_settings(source, settings):
    with pytest.raises(ValueError, match=r"positive|binning"):
        sample_epoch(source, ["10101"], np.random.default_rng(1), **settings)


def test_reject_insufficient_or_empty_pixels(source):
    with pytest.raises(ValueError, match="at least 256"):
        sample_epoch(source, ["10101"], np.random.default_rng(1))
    with pytest.raises(ValueError, match="positive"):
        validation_indices(source, ["10101"], np.random.default_rng(1), max_pixels=0)
    source.spectra["10101"] = np.empty((0, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="at least one"):
        validation_indices(source, ["10101"], np.random.default_rng(1))
