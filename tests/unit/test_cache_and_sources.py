from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from data_in_beef.data.cache import MANIFEST_FILE, PIXELS_FILE, build_cache, open_cache
from data_in_beef.data.hsi_files import hsi_paths, read_all_mean, read_cube, read_mask
from data_in_beef.data.micronir_files import read_micronir_csv
from data_in_beef.data.sources import (
    HsiMeanSource,
    HsiPixelSource,
    MicroNirSource,
    make_source,
)
from data_in_beef.errors import CacheIntegrityError


def test_cache_content(synthetic_root: Path, synthetic_cache_dir: Path) -> None:
    cache = open_cache(synthetic_cache_dir)
    assert cache.manifest["n_patties"] == 38
    assert cache.pixels.shape == (sum(cache.catalog.n_pixels), 256)
    assert cache.micronir.shape == (190, 125)
    patty = cache.catalog.patty("30401")
    start, stop = cache.pixel_ranges["30401"]
    paths = hsi_paths(synthetic_root, patty.code, patty.day)
    cube, mask = read_cube(paths.cube), read_mask(paths.mask)
    np.testing.assert_allclose(cache.pixels[start:stop], cube[mask], rtol=1e-6)
    np.testing.assert_array_equal(cache.coords[start:stop], np.argwhere(mask))


def test_pixel_source(synthetic_cache_dir: Path) -> None:
    cache = open_cache(synthetic_cache_dir)
    source = HsiPixelSource(cache)
    spectra = source.instances("20302")
    assert spectra.dtype == np.float32
    assert spectra.shape[1] == 224
    assert source.wavelengths_nm.shape == (224,)
    assert source.wavelengths_nm[0] == pytest.approx(cache.hsi_wavelengths_nm[32])
    assert source.coords("20302").shape == (spectra.shape[0], 2)
    spectra[0, 0] = -1.0  # instances are copies, the cache is untouched
    assert source.instances("20302")[0, 0] != -1.0


def test_mean_and_micronir_sources(synthetic_root: Path, synthetic_cache_dir: Path) -> None:
    cache = open_cache(synthetic_cache_dir)
    all_mean = read_all_mean(synthetic_root / "HSI" / "meanSpectra" / "All_mean.mat")
    mean = HsiMeanSource(cache).instances("40602")
    np.testing.assert_allclose(mean[0], all_mean.spectra[all_mean.codes.index("40602"), 32:])
    assert HsiMeanSource(cache).coords("40602") is None
    scans = MicroNirSource(cache).instances("40602")
    averaged = MicroNirSource(cache, average=True).instances("40602")
    table = read_micronir_csv(synthetic_root / "microNIR" / "All_data.csv")
    rows = [i for i, c in enumerate(table.codes) if c == "40602"]
    np.testing.assert_allclose(scans, table.spectra[rows])
    np.testing.assert_allclose(averaged[0], scans.mean(axis=0), rtol=1e-6)
    assert make_source(cache, "micronir_mean").name == "micronir_mean"


def test_invalid_band_range_is_rejected(synthetic_cache_dir: Path) -> None:
    cache = open_cache(synthetic_cache_dir)
    with pytest.raises(ValueError, match="band range"):
        HsiPixelSource(cache, 100, 50)


def test_up_to_date_cache_is_reused(synthetic_root: Path, synthetic_cache_dir: Path) -> None:
    before = json.loads((synthetic_cache_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    build_cache(synthetic_root, synthetic_cache_dir)
    after = json.loads((synthetic_cache_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert before["created_utc"] == after["created_utc"]


def test_tampered_cache_is_detected(synthetic_cache_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "cache"
    shutil.copytree(synthetic_cache_dir, copy)
    data = bytearray((copy / PIXELS_FILE).read_bytes())
    data[-1] ^= 0xFF
    (copy / PIXELS_FILE).write_bytes(bytes(data))
    with pytest.raises(CacheIntegrityError, match="modified"):
        open_cache(copy)


def test_missing_manifest_and_forced_rebuild(synthetic_root: Path, tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    with pytest.raises(CacheIntegrityError, match="no cache manifest"):
        open_cache(cache_dir)
    first_digest = build_cache(synthetic_root, cache_dir).digest
    gc.collect()  # release the memory maps before rebuilding (required on Windows)
    assert build_cache(synthetic_root, cache_dir, force=True).digest == first_digest
