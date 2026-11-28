"""Checks of the verified facts of the real dataset (02 sections 5–7); run with DIB_DATA_ROOT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from data_in_beef.data.cache import open_cache
from data_in_beef.data.catalog import build_catalog, validate_real_dataset
from data_in_beef.data.hsi_files import hsi_paths, read_cube, read_mask, read_unfolded

pytestmark = pytest.mark.realdata


def test_real_catalog_matches_the_documented_facts(real_data_root: Path) -> None:
    catalog = build_catalog(real_data_root)
    validate_real_dataset(catalog)
    assert sum(catalog.n_pixels) == 559_855
    assert min(catalog.n_pixels) == 1_796
    assert max(catalog.n_pixels) == 3_033


@pytest.mark.parametrize(("code", "day"), [("10101", "250131_01"), ("30305", "250128")])
def test_unfolded_rows_are_the_cube_in_row_major_mask_order(
    real_data_root: Path, code: str, day: str
) -> None:
    paths = hsi_paths(real_data_root, code, day)
    cube, mask = read_cube(paths.cube), read_mask(paths.mask)
    unfolded = read_unfolded(paths.unfolded)
    identical = np.all(np.isclose(cube[mask], unfolded), axis=1).mean()
    assert identical >= 0.99


def test_reduced_band_axis_drops_the_first_32_bands(real_data_root: Path) -> None:
    mat = scipy.io.loadmat(real_data_root / "HSI" / "meanSpectra" / "All_mean.mat")
    np.testing.assert_array_equal(mat["hsAllrec"], mat["hsAll"][:, 32:])


def test_real_cache(real_cache_dir: Path) -> None:
    cache = open_cache(real_cache_dir)
    assert cache.pixels.shape == (559_855, 256)
    assert cache.micronir.shape == (1_200, 125)
    validate_real_dataset(cache.catalog)
