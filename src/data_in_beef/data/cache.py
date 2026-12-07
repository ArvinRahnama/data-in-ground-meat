"""Build, verify and open the dataset caches (06 section 10, ADR-0005).

The HSI pixels of all patties are stored in one memory-mapped float32 array, grouped by patty
in catalogue order, with a row-range index and row-major mask coordinates. Mean spectra and
microNIR scans are stored alongside. A manifest with SHA-256 digests is written last, so a
partially built cache is never considered valid.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.data.catalog import Catalog, build_catalog
from data_in_beef.data.hsi_files import (
    HSI_DIR,
    N_BANDS,
    hsi_paths,
    read_all_mean,
    read_mask,
    read_unfolded,
)
from data_in_beef.data.micronir_files import MICRONIR_CSV, read_micronir_csv
from data_in_beef.errors import CacheIntegrityError, DatasetLayoutError

__all__ = [
    "CACHE_VERSION",
    "CATALOG_FILE",
    "MANIFEST_FILE",
    "DatasetCache",
    "build_cache",
    "open_cache",
]

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
PIXELS_FILE = "hsi_pixels_f32.npy"
PIXEL_INDEX_FILE = "hsi_pixel_index.csv"
COORDS_FILE = "hsi_pixel_coords_i16.npy"
MEANS_FILE = "hsi_means_f32.npy"
MICRONIR_FILE = "micronir_f32.npy"
MICRONIR_INDEX_FILE = "micronir_index.csv"
CATALOG_FILE = "catalog.csv"
MANIFEST_FILE = "manifest.json"
_DATA_FILES = (
    PIXELS_FILE,
    PIXEL_INDEX_FILE,
    COORDS_FILE,
    MEANS_FILE,
    MICRONIR_FILE,
    MICRONIR_INDEX_FILE,
    CATALOG_FILE,
)
_REBUILD_HINT = "run 'python -m data_in_beef cache --force'"


@dataclass(frozen=True)
class DatasetCache:
    """An opened, verified cache.

    Attributes
    ----------
    root : Path
        Cache directory.
    catalog : Catalog
        The catalogue the cache was built from.
    pixels : (n_pixels_total, 256) float32, memory-mapped
        HSI pixel reflectance spectra, grouped by patty in catalogue order.
    pixel_ranges : dict
        Patty code -> (start, stop) row range into ``pixels`` and ``coords``.
    coords : (n_pixels_total, 2) int16, memory-mapped
        (row, column) of every pixel in its cube, in row-major mask order.
    means : (n_patties, 256) float32
        Mean spectra from ``All_mean.mat``, in catalogue order.
    hsi_wavelengths_nm : (256,) float64
        HSI band centres.
    micronir : (n_scans, 125) float32
        microNIR absorbance scans, grouped by patty in catalogue order.
    micronir_ranges : dict
        Patty code -> (start, stop) row range into ``micronir``.
    micronir_index : DataFrame
        One row per scan: code, scan, timestamp, temperature.
    micronir_wavelengths_nm : (125,) float64
        microNIR band centres.
    manifest : dict
        Content of ``manifest.json``.
    """

    root: Path
    catalog: Catalog
    pixels: NDArray[np.float32]
    pixel_ranges: dict[str, tuple[int, int]]
    coords: NDArray[np.int16]
    means: NDArray[np.float32]
    hsi_wavelengths_nm: NDArray[np.float64]
    micronir: NDArray[np.float32]
    micronir_ranges: dict[str, tuple[int, int]]
    micronir_index: pd.DataFrame
    micronir_wavelengths_nm: NDArray[np.float64]
    manifest: dict[str, Any]

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        """Pickle as "reopen this directory", so worker processes share the memory maps.

        Copying the arrays would send the whole pixel cache to every worker. The parent
        already verified the cache, so workers reopen it without hashing it again.
        """
        return (_reopen_verified, (str(self.root),))

    @property
    def digest(self) -> str:
        """Return a digest identifying the cache content (hash of the manifest file digests)."""
        files = self.manifest["files"]
        joined = ",".join(f"{name}:{files[name]['sha256']}" for name in sorted(files))
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint(data_root: Path, catalog: Catalog) -> str:
    """Hash the sizes and modification times of every source file the cache reads."""
    files = [data_root / HSI_DIR / "meanSpectra" / "All_mean.mat", data_root / MICRONIR_CSV]
    for patty in catalog.patties:
        paths = hsi_paths(data_root, patty.code, patty.day)
        files.extend((paths.unfolded, paths.mask))
    entries = [
        f"{f.relative_to(data_root).as_posix()}:{f.stat().st_size}:{f.stat().st_mtime_ns}"
        for f in files
    ]
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def _save_array(path: Path, array: NDArray[np.generic]) -> None:
    """Save an array in .npy format at exactly ``path``.

    Writing through a file handle stops ``np.save`` from appending ``.npy`` to temporary names.
    """
    with path.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)


def _ranges(codes: tuple[str, ...], counts: list[int]) -> list[tuple[str, int, int]]:
    rows, start = [], 0
    for code, count in zip(codes, counts, strict=True):
        rows.append((code, start, start + count))
        start += count
    return rows


def build_cache(data_root: Path, cache_dir: Path, *, force: bool = False) -> DatasetCache:
    """Build (or reuse) the caches of a dataset.

    An existing cache is reused when it verifies and was built from the same catalogue and the
    same source files; ``force`` always rebuilds.

    On Windows, no other object may hold the cache in this directory open (memory-mapped)
    while it is rebuilt.

    Parameters
    ----------
    data_root : Path
        Root of the dataset.
    cache_dir : Path
        Output directory; created if needed.
    force : bool, default False
        Rebuild even if a valid, up-to-date cache exists.

    Returns
    -------
    DatasetCache
        The opened cache.
    """
    catalog = build_catalog(data_root)
    fingerprint = _source_fingerprint(data_root, catalog)
    if not force and (cache_dir / MANIFEST_FILE).is_file():
        try:
            existing = open_cache(cache_dir)
        except CacheIntegrityError as err:
            logger.warning("existing cache is invalid (%s); rebuilding", err)
        else:
            if (
                existing.manifest.get("source_fingerprint") == fingerprint
                and existing.catalog.digest() == catalog.digest()
            ):
                logger.info("cache in %s is up to date", cache_dir)
                return existing
            # Release the memory maps: Windows cannot replace a file that is mapped.
            del existing
            gc.collect()
            logger.info("dataset changed since the cache was built; rebuilding")

    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / MANIFEST_FILE).unlink(missing_ok=True)
    tmp = {name: cache_dir / f"{name}.tmp" for name in _DATA_FILES}

    pixel_rows = _ranges(catalog.codes, list(catalog.n_pixels))
    total = sum(catalog.n_pixels)
    pixels = np.lib.format.open_memmap(
        tmp[PIXELS_FILE], mode="w+", dtype=np.float32, shape=(total, N_BANDS)
    )
    coords = np.lib.format.open_memmap(
        tmp[COORDS_FILE], mode="w+", dtype=np.int16, shape=(total, 2)
    )
    for i, (patty, (code, start, stop)) in enumerate(zip(catalog.patties, pixel_rows, strict=True)):
        paths = hsi_paths(data_root, code, patty.day)
        spectra = read_unfolded(paths.unfolded)
        mask = read_mask(paths.mask)
        if spectra.shape[0] != stop - start or int(mask.sum()) != stop - start:
            raise DatasetLayoutError(f"patty {code}: pixel count changed while building the cache")
        pixels[start:stop] = spectra
        coords[start:stop] = np.argwhere(mask).astype(np.int16)
        if (i + 1) % 40 == 0:
            logger.info("cached %d/%d patties", i + 1, len(catalog))
    pixels.flush()
    coords.flush()
    del pixels, coords
    pd.DataFrame(pixel_rows, columns=["code", "start", "stop"]).to_csv(
        tmp[PIXEL_INDEX_FILE], index=False
    )

    all_mean = read_all_mean(data_root / HSI_DIR / "meanSpectra" / "All_mean.mat")
    order = [all_mean.codes.index(code) for code in catalog.codes]
    _save_array(tmp[MEANS_FILE], all_mean.spectra[order].astype(np.float32))

    table = read_micronir_csv(data_root / MICRONIR_CSV)
    _save_array(tmp[MICRONIR_FILE], table.spectra.astype(np.float32))
    pd.DataFrame(
        {
            "code": table.codes,
            "scan": table.scans,
            "timestamp": table.timestamps,
            "temperature": table.temperatures,
        }
    ).to_csv(tmp[MICRONIR_INDEX_FILE], index=False)
    tmp[CATALOG_FILE].write_text(catalog.to_csv_text(), encoding="utf-8")

    for name, path in tmp.items():
        os.replace(path, cache_dir / name)
    manifest = {
        "version": CACHE_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "catalog_digest": catalog.digest(),
        "source_fingerprint": fingerprint,
        "n_patties": len(catalog),
        "n_pixels": total,
        "n_scans": len(table.codes),
        "hsi_wavelengths_nm": all_mean.wavelengths_nm.tolist(),
        "micronir_wavelengths_nm": table.wavelengths_nm.tolist(),
        "files": {
            name: {"sha256": _sha256(cache_dir / name), "bytes": (cache_dir / name).stat().st_size}
            for name in _DATA_FILES
        },
    }
    (cache_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "cache built in %s: %d patties, %d pixels, %d scans",
        cache_dir,
        len(catalog),
        total,
        len(table.codes),
    )
    return open_cache(cache_dir)


def _read_ranges(path: Path) -> dict[str, tuple[int, int]]:
    table = pd.read_csv(path, dtype={"code": str})
    return {
        str(c): (int(a), int(b))
        for c, a, b in zip(table["code"], table["start"], table["stop"], strict=True)
    }


def _reopen_verified(root: str) -> DatasetCache:
    """Reopen a cache that the parent process has already verified."""
    return open_cache(Path(root), verify=False)


def open_cache(cache_dir: Path, *, verify: bool = True) -> DatasetCache:
    """Open a cache, verifying its manifest, digests and shapes.

    Parameters
    ----------
    cache_dir : Path
        Cache directory.
    verify : bool, default True
        Recompute the SHA-256 digest of every file (about a second for the full dataset).

    Raises
    ------
    CacheIntegrityError
        If the manifest is missing or of another version, a file is missing or differs from its
        digest, or the shapes disagree with the catalogue.
    """
    manifest_path = cache_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise CacheIntegrityError(f"no cache manifest in {cache_dir}; {_REBUILD_HINT}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != CACHE_VERSION:
        raise CacheIntegrityError(
            f"cache version {manifest.get('version')} != {CACHE_VERSION}; {_REBUILD_HINT}"
        )
    for name in _DATA_FILES:
        path = cache_dir / name
        if not path.is_file():
            raise CacheIntegrityError(f"cache file missing: {path}; {_REBUILD_HINT}")
        if verify and _sha256(path) != manifest["files"][name]["sha256"]:
            raise CacheIntegrityError(f"cache file modified: {path}; {_REBUILD_HINT}")

    try:
        catalog = Catalog.load(cache_dir / CATALOG_FILE)
    except DatasetLayoutError as err:
        raise CacheIntegrityError(f"cache catalogue unreadable: {err}; {_REBUILD_HINT}") from err
    if catalog.digest() != manifest["catalog_digest"]:
        raise CacheIntegrityError(f"cache catalogue does not match its manifest; {_REBUILD_HINT}")

    pixels = np.load(cache_dir / PIXELS_FILE, mmap_mode="r")
    coords = np.load(cache_dir / COORDS_FILE, mmap_mode="r")
    means = np.load(cache_dir / MEANS_FILE)
    micronir = np.load(cache_dir / MICRONIR_FILE)
    pixel_ranges = _read_ranges(cache_dir / PIXEL_INDEX_FILE)
    micronir_index = pd.read_csv(cache_dir / MICRONIR_INDEX_FILE, dtype={"code": str})
    micronir_ranges: dict[str, tuple[int, int]] = {}
    for code, group in micronir_index.groupby("code", sort=False):
        micronir_ranges[str(code)] = (int(group.index.min()), int(group.index.max()) + 1)

    expected = {
        "pixels": (manifest["n_pixels"], N_BANDS),
        "coords": (manifest["n_pixels"], 2),
        "means": (len(catalog), N_BANDS),
        "micronir": (manifest["n_scans"], len(manifest["micronir_wavelengths_nm"])),
    }
    actual = {
        "pixels": pixels.shape,
        "coords": coords.shape,
        "means": means.shape,
        "micronir": micronir.shape,
    }
    if any(tuple(actual[k]) != tuple(v) for k, v in expected.items()) or list(pixel_ranges) != list(
        catalog.codes
    ):
        raise CacheIntegrityError(f"cache shapes disagree with its manifest; {_REBUILD_HINT}")
    if sum(catalog.n_pixels) != manifest["n_pixels"] or list(micronir_ranges) != list(
        catalog.codes
    ):
        raise CacheIntegrityError(f"cache index disagrees with its catalogue; {_REBUILD_HINT}")

    return DatasetCache(
        root=cache_dir,
        catalog=catalog,
        pixels=pixels,
        pixel_ranges=pixel_ranges,
        coords=coords,
        means=means,
        hsi_wavelengths_nm=np.asarray(manifest["hsi_wavelengths_nm"], dtype=np.float64),
        micronir=micronir,
        micronir_ranges=micronir_ranges,
        micronir_index=micronir_index,
        micronir_wavelengths_nm=np.asarray(manifest["micronir_wavelengths_nm"], dtype=np.float64),
        manifest=manifest,
    )
