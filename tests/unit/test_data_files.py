from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from data_in_beef.data.hsi_files import (
    hsi_paths,
    read_all_mean,
    read_cube,
    read_mask,
    read_mean,
    read_reference_profile,
    read_unfolded,
    unfolded_rows,
)
from data_in_beef.data.micronir_files import read_micronir_csv
from data_in_beef.errors import DatasetLayoutError


def test_hsi_readers(synthetic_root: Path) -> None:
    paths = hsi_paths(synthetic_root, "20302", "250124")
    cube = read_cube(paths.cube)
    mask = read_mask(paths.mask)
    unfolded = read_unfolded(paths.unfolded)
    assert cube.dtype == np.float32
    assert cube.shape[2] == 256
    assert mask.shape == cube.shape[:2]
    assert unfolded.shape == (int(mask.sum()), 256)
    assert unfolded_rows(paths.unfolded) == unfolded.shape[0]
    # Row-major mask order (02 section 6).
    np.testing.assert_allclose(unfolded, cube[mask], rtol=1e-6)
    np.testing.assert_allclose(read_mean(paths.mean), unfolded.mean(axis=0), rtol=1e-5)
    assert read_cube(paths.raw_cube).shape == cube.shape


def test_all_mean(synthetic_root: Path) -> None:
    all_mean = read_all_mean(synthetic_root / "HSI" / "meanSpectra" / "All_mean.mat")
    assert len(all_mean.codes) == 38
    assert all_mean.spectra.shape == (38, 256)
    assert all_mean.wavelengths_nm[0] == pytest.approx(900.0)
    assert all_mean.codes[0] == "10101"


def test_reference_profiles(synthetic_root: Path) -> None:
    day = synthetic_root / "HSI" / "250124"
    assert read_reference_profile(day, "white").shape[1] == 256
    assert read_reference_profile(day, "black").shape[1] == 256
    with pytest.raises(ValueError, match="white"):
        read_reference_profile(day, "grey")


def test_missing_file_and_wrong_variable(tmp_path: Path) -> None:
    with pytest.raises(DatasetLayoutError, match="missing dataset file"):
        read_cube(tmp_path / "nothing.mat")
    path = tmp_path / "wrong.mat"
    scipy.io.savemat(path, {"somethingElse": np.zeros((2, 256))})
    with pytest.raises(DatasetLayoutError, match="'unfoldedHypercube' not found"):
        read_unfolded(path)
    scipy.io.savemat(path, {"unfoldedHypercube": np.zeros((2, 100))})
    with pytest.raises(DatasetLayoutError, match="expected"):
        read_unfolded(path)


def test_micronir_reader(synthetic_root: Path) -> None:
    table = read_micronir_csv(synthetic_root / "microNIR" / "All_data.csv")
    # 38 patties x 5 scans; the 5 trailing empty rows are dropped.
    assert table.spectra.shape == (190, 125)
    assert table.codes[:5] == ("10101",) * 5
    assert list(table.scans[:5]) == [1, 2, 3, 4, 5]
    assert table.wavelengths_nm[0] == pytest.approx(908.1)
    assert table.wavelengths_nm[-1] == pytest.approx(1676.2)
    assert table.temperatures[0] == pytest.approx(26.6)


def test_micronir_reader_rejects_contradicting_labels(synthetic_root: Path, tmp_path: Path) -> None:
    source = synthetic_root / "microNIR" / "All_data.csv"
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    lines[1] = "3" + lines[1][1:]  # control scan relabelled as soybean
    bad = tmp_path / "All_data.csv"
    bad.write_text("\n".join(lines), encoding="utf-8-sig")
    with pytest.raises(DatasetLayoutError, match="labelled protein"):
        read_micronir_csv(bad)


def test_micronir_reader_rejects_other_layouts(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("a;b;c\n1;2;3\n", encoding="utf-8")
    with pytest.raises(DatasetLayoutError, match="unexpected columns"):
        read_micronir_csv(path)
