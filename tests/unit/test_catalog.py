from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from data_in_beef.data.catalog import (
    EXPECTED_DAY_CELLS,
    Catalog,
    build_catalog,
    validate_real_dataset,
)
from data_in_beef.domain import ALL_CELLS, Patty, Protein
from data_in_beef.errors import DatasetLayoutError


def test_build_catalog_on_synthetic_data(synthetic_root: Path) -> None:
    catalog = build_catalog(synthetic_root)
    assert len(catalog) == 38
    assert Counter(p.cell for p in catalog.patties) == dict.fromkeys(ALL_CELLS, 2)
    assert catalog.patty("20302").day == "250124"
    assert catalog.patty("10101").day == "250131_01"
    assert all(n in (42, 48) for n in catalog.n_pixels)


def test_catalog_round_trip_and_digest(synthetic_root: Path, tmp_path: Path) -> None:
    catalog = build_catalog(synthetic_root)
    path = tmp_path / "catalog.csv"
    catalog.save(path)
    loaded = Catalog.load(path)
    assert loaded == catalog
    assert loaded.digest() == catalog.digest()


def test_catalog_load_rejects_contradicting_rows(synthetic_root: Path, tmp_path: Path) -> None:
    path = tmp_path / "catalog.csv"
    build_catalog(synthetic_root).save(path)
    text = path.read_text(encoding="utf-8").replace("20302,PP,3,2", "20302,SP,3,2")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DatasetLayoutError, match="contradicts its code"):
        Catalog.load(path)


def test_synthetic_data_fails_the_real_dataset_checks(synthetic_root: Path) -> None:
    with pytest.raises(DatasetLayoutError, match="expected 240 patties"):
        validate_real_dataset(build_catalog(synthetic_root))


def _copy(synthetic_root: Path, tmp_path: Path) -> Path:
    target = tmp_path / "dataset"
    shutil.copytree(synthetic_root, target)
    return target


def test_missing_mask_is_reported(synthetic_root: Path, tmp_path: Path) -> None:
    root = _copy(synthetic_root, tmp_path)
    (root / "HSI" / "gtruth" / "20302-gtruth.png").unlink()
    with pytest.raises(DatasetLayoutError, match=r"20302-gtruth\.png"):
        build_catalog(root)


def test_all_mean_disagreement_is_reported(synthetic_root: Path, tmp_path: Path) -> None:
    root = _copy(synthetic_root, tmp_path)
    path = root / "HSI" / "meanSpectra" / "All_mean.mat"
    mat = scipy.io.loadmat(path)
    mat["percentage"] = np.where(mat["percentage"] == 3, 4, mat["percentage"])
    scipy.io.savemat(path, {k: v for k, v in mat.items() if not k.startswith("__")})
    with pytest.raises(DatasetLayoutError, match="contradict its code"):
        build_catalog(root)


def test_duplicate_raw_cube_is_reported(synthetic_root: Path, tmp_path: Path) -> None:
    root = _copy(synthetic_root, tmp_path)
    shutil.copy(
        root / "HSI" / "250124" / "20302-fhs.mat", root / "HSI" / "250122" / "20302-fhs.mat"
    )
    with pytest.raises(DatasetLayoutError, match="raw cubes in both"):
        build_catalog(root)


def _documented_catalog() -> Catalog:
    """A catalogue with exactly the documented cell x day composition of the real dataset."""
    patties, next_replicate = [], Counter[str]()
    for day, cells in EXPECTED_DAY_CELLS.items():
        for cell, count in cells.items():
            label, level = cell.split("-")
            protein = Protein.from_label(label)
            for _ in range(count):
                next_replicate[cell] += 1
                rep = next_replicate[cell]
                code = (
                    f"101{rep:02d}"
                    if protein is Protein.CONTROL
                    else f"{protein.file_code}{int(level):02d}{rep:02d}"
                )
                patties.append(Patty(code, protein, int(level), rep, day))
    patties.sort(key=lambda p: p.code)
    return Catalog(tuple(patties), tuple(2000 for _ in patties))


def test_documented_composition_passes_the_real_dataset_checks() -> None:
    catalog = _documented_catalog()
    assert len(catalog) == 240
    validate_real_dataset(catalog)


def test_real_dataset_checks_tell_chickpea_from_control() -> None:
    catalog = _documented_catalog()
    patties = list(catalog.patties)
    i = next(i for i, p in enumerate(patties) if p.cell == "CP-1" and p.day == "250130")
    patties[i] = Patty(patties[i].code, patties[i].protein, 1, patties[i].replicate, "250204")
    with pytest.raises(DatasetLayoutError, match="day 250130"):
        validate_real_dataset(Catalog(tuple(patties), catalog.n_pixels))
