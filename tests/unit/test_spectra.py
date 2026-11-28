from __future__ import annotations

import numpy as np
import pytest
import scipy.signal
import torch
from sklearn.pipeline import Pipeline

from data_in_beef.spectra.augment import (
    AugmentSettings,
    augment_batch,
    band_shift,
    binned_indices,
    gaussian_noise,
    tilt,
)
from data_in_beef.spectra.preprocess import input_channels, msc, savgol, savgol_operator, snv
from data_in_beef.spectra.preprocess_torch import ChannelBuilder
from data_in_beef.spectra.preprocess_torch import snv as snv_torch
from data_in_beef.spectra.transformers import MSC, SNV, SavitzkyGolay, make_steps


@pytest.fixture
def spectra() -> np.ndarray:
    rng = np.random.default_rng(0)
    base = 0.3 + 0.1 * np.sin(np.linspace(0, 4 * np.pi, 224))
    return (base * rng.uniform(0.8, 1.2, (16, 1)) + rng.normal(0, 0.01, (16, 224))).astype(
        np.float32
    )


def test_snv_rows_have_zero_mean_and_unit_std(spectra: np.ndarray) -> None:
    out = snv(spectra)
    np.testing.assert_allclose(out.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(out.std(axis=1), 1.0, atol=1e-12)


def test_snv_of_a_flat_spectrum_is_zero() -> None:
    np.testing.assert_array_equal(snv(np.full((1, 10), 0.5)), np.zeros((1, 10)))


@pytest.mark.parametrize("deriv", [0, 1, 2])
def test_savgol_matches_scipy(spectra: np.ndarray, deriv: int) -> None:
    expected = scipy.signal.savgol_filter(
        spectra.astype(np.float64), 15, 2, deriv=deriv, mode="interp"
    )
    np.testing.assert_allclose(savgol(spectra, 15, 2, deriv), expected, atol=1e-12)


def test_savgol_operator_reproduces_the_filter_including_edges(spectra: np.ndarray) -> None:
    operator = savgol_operator(224, 15, 2, 1)
    np.testing.assert_allclose(spectra @ operator, savgol(spectra, 15, 2, 1), atol=1e-6)


def test_msc_removes_offset_and_gain(spectra: np.ndarray) -> None:
    reference = spectra.mean(axis=0)
    distorted = 0.05 + 1.3 * reference[None, :]
    np.testing.assert_allclose(msc(distorted, reference), reference[None, :], atol=1e-9)


def test_input_channels_shape_and_content(spectra: np.ndarray) -> None:
    channels = input_channels(spectra, ("snv", "sg1"), 15, 2)
    assert channels.shape == (16, 2, 224)
    assert channels.dtype == np.float32
    np.testing.assert_allclose(channels[:, 1], savgol(snv(spectra), 15, 2, 1), atol=1e-5)
    assert input_channels(spectra, ("sg1",), 15, 2).shape == (16, 1, 224)
    with pytest.raises(ValueError, match="channels"):
        input_channels(spectra, ("sg2",), 15, 2)


def test_numpy_and_torch_preprocessing_agree(spectra: np.ndarray) -> None:
    builder = ChannelBuilder(224, ("snv", "sg1"), 15, 2)
    out = builder(torch.from_numpy(spectra)).numpy()
    np.testing.assert_allclose(out, input_channels(spectra, ("snv", "sg1"), 15, 2), atol=1e-5)
    np.testing.assert_allclose(
        snv_torch(torch.from_numpy(spectra)).numpy(), snv(spectra), atol=1e-5
    )


def test_sklearn_transformers_in_a_pipeline(spectra: np.ndarray) -> None:
    pipeline = Pipeline(make_steps(("sg2", "snv", "mc")))
    out = pipeline.fit(spectra).transform(spectra)
    np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=1e-9)
    assert SNV().fit(spectra).transform(spectra).shape == spectra.shape
    assert SavitzkyGolay(15, 2, 1).fit_transform(spectra).shape == spectra.shape
    np.testing.assert_allclose(MSC().fit(spectra).reference_, spectra.mean(axis=0), rtol=1e-6)
    with pytest.raises(ValueError, match="unknown pre-processing step"):
        make_steps(("snv", "wavelet"))


def test_binned_indices_stay_within_the_patty_and_average() -> None:
    rng = np.random.default_rng(1)
    indices, weights = binned_indices(50, 200, p=0.5, sizes=(2, 4), rng=rng)
    assert indices.shape == weights.shape == (200, 4)
    assert indices.min() >= 0
    assert indices.max() < 50
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=1e-6)
    binned = (weights[:, 1] > 0).mean()
    assert 0.35 < binned < 0.65
    for row in np.flatnonzero(weights[:, 1] > 0):
        used = indices[row, weights[row] > 0]
        assert len(set(used.tolist())) == used.size  # distinct pixels inside a bin


def test_binned_indices_without_binning() -> None:
    indices, weights = binned_indices(10, 4, p=0.0, sizes=(2, 4), rng=np.random.default_rng(0))
    assert len(set(indices[:, 0].tolist())) == 4  # without replacement when possible
    np.testing.assert_array_equal(weights[:, 0], 1.0)


def test_batch_augmentations_are_seeded_and_bounded(spectra: np.ndarray) -> None:
    x = torch.from_numpy(spectra)
    settings = AugmentSettings()
    a = augment_batch(x, settings, torch.Generator().manual_seed(3))
    b = augment_batch(x, settings, torch.Generator().manual_seed(3))
    torch.testing.assert_close(a, b)
    assert a.shape == x.shape
    assert (a - x).abs().max() < 0.1
    gen = torch.Generator().manual_seed(0)
    torch.testing.assert_close(tilt(x, 0.0, 0.05, gen), x)
    torch.testing.assert_close(gaussian_noise(x, 0.0, 0.01, gen), x)
    torch.testing.assert_close(band_shift(x, 0.0, 1.0, gen), x)


def test_band_shift_by_a_whole_band_moves_the_spectrum() -> None:
    x = torch.arange(10, dtype=torch.float32).repeat(2, 1)
    shifted = band_shift(x, 1.0, 1e-9, torch.Generator().manual_seed(0))
    torch.testing.assert_close(shifted, x, atol=1e-6, rtol=0)
