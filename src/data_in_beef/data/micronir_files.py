"""Reader for the microNIR table ``microNIR/All_data.csv`` (02 section 8)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.domain import parse_code
from data_in_beef.errors import DatasetLayoutError

__all__ = ["MICRONIR_CSV", "N_MICRONIR_BANDS", "MicroNirTable", "read_micronir_csv"]

MICRONIR_CSV = "microNIR/All_data.csv"
N_MICRONIR_BANDS = 125
_LABEL_COLUMNS = ("sample_protein", "sample_percentage", "sample_code")
_META_COLUMNS = (
    "Instrument Serial Number",
    "Temperature",
    "Notes",
    "Timestamp",
    "Integration Time",
)
_SCAN_CODE = re.compile(r"^(\d{5})-(\d+)\.sam$")


@dataclass(frozen=True, slots=True)
class MicroNirTable:
    """All microNIR scans, sorted by patty code and scan number.

    Attributes
    ----------
    codes : tuple of str
        Patty code of each scan.
    scans : (n_scans,) int16
        Scan number within the patty (1–5).
    spectra : (n_scans, 125) float32
        Absorbance spectra, normalised 0–1 by the instrument.
    wavelengths_nm : (125,) float64
        Band centres, 908.1–1676.2 nm.
    timestamps : tuple of str
        Acquisition timestamp of each scan (``DD/MM/YYYY hh:mm``).
    temperatures : (n_scans,) float64
        Sensor temperature of each scan in °C.
    """

    codes: tuple[str, ...]
    scans: NDArray[np.int16]
    spectra: NDArray[np.float32]
    wavelengths_nm: NDArray[np.float64]
    timestamps: tuple[str, ...]
    temperatures: NDArray[np.float64]


def read_micronir_csv(path: Path) -> MicroNirTable:
    """Read and validate ``All_data.csv``.

    The file is semicolon-separated with decimal commas and a UTF-8 BOM; its trailing empty rows
    are dropped. Each scan's protein and level columns are checked against its sample code.

    Raises
    ------
    DatasetLayoutError
        If the file is missing, its columns differ from the documented layout, or a scan's
        labels contradict its code.
    """
    if not path.is_file():
        raise DatasetLayoutError(f"missing dataset file: {path}")
    table = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    table = table.dropna(subset=["sample_code"]) if "sample_code" in table else table
    columns = tuple(str(c) for c in table.columns)
    if columns[:3] != _LABEL_COLUMNS or columns[-5:] != _META_COLUMNS:
        raise DatasetLayoutError(f"{path}: unexpected columns {columns[:3]} ... {columns[-5:]}")
    band_columns = columns[3:-5]
    if len(band_columns) != N_MICRONIR_BANDS:
        raise DatasetLayoutError(
            f"{path}: expected {N_MICRONIR_BANDS} wavelength columns, got {len(band_columns)}"
        )
    wavelengths = np.array([float(c.replace(",", ".")) for c in band_columns], dtype=np.float64)

    codes, scans = [], []
    for raw_code, protein_code, level in zip(
        table["sample_code"], table["sample_protein"], table["sample_percentage"], strict=True
    ):
        match = _SCAN_CODE.match(str(raw_code))
        if match is None:
            raise DatasetLayoutError(f"{path}: sample code {raw_code!r} is not 'XXXXX-r.sam'")
        code = match.group(1)
        protein, expected_level, _ = parse_code(code)
        if protein.file_code != int(protein_code) or expected_level != int(level):
            raise DatasetLayoutError(
                f"{path}: scan {raw_code!r} is labelled protein {protein_code}, level {level}"
            )
        codes.append(code)
        scans.append(int(match.group(2)))

    order = sorted(range(len(codes)), key=lambda i: (codes[i], scans[i]))
    spectra = np.column_stack([_numeric(table[c], path) for c in band_columns]).astype(np.float32)
    return MicroNirTable(
        codes=tuple(codes[i] for i in order),
        scans=np.asarray([scans[i] for i in order], dtype=np.int16),
        spectra=spectra[order],
        wavelengths_nm=wavelengths,
        timestamps=tuple(str(table["Timestamp"].iloc[i]) for i in order),
        temperatures=_numeric(table["Temperature"], path)[order],
    )


def _numeric(column: pd.Series, path: Path) -> NDArray[np.float64]:
    """Return a column as float64, converting decimal commas pandas left as text.

    In the real file one trailing empty row holds a single space in one band column, so pandas
    reads that whole column as text and skips the decimal-comma conversion (02 section 8).
    """
    if pd.api.types.is_numeric_dtype(column):
        return column.to_numpy(dtype=np.float64)
    try:
        return pd.to_numeric(column.astype(str).str.strip().str.replace(",", ".")).to_numpy(
            dtype=np.float64
        )
    except ValueError as err:
        raise DatasetLayoutError(f"{path}: column {column.name!r} is not numeric: {err}") from err
