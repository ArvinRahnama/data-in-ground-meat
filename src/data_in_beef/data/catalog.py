"""The patty catalogue: one row per patty, built from the dataset layout and cross-checked.

The catalogue is the single source of patty identity, labels and acquisition day. Splits are
generated from it (``splits``), and its digest is recorded in every run (06 section 7).
"""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from data_in_beef.data.hsi_files import HSI_DIR, hsi_paths, read_all_mean, read_mask, unfolded_rows
from data_in_beef.data.micronir_files import MICRONIR_CSV, read_micronir_csv
from data_in_beef.domain import (
    ALL_CELLS,
    MAX_REPLICATES_PER_CELL,
    N_CONTROLS,
    N_PATTIES,
    Patty,
    Protein,
    cell_label,
    parse_code,
)
from data_in_beef.errors import DatasetLayoutError

__all__ = [
    "CATALOG_COLUMNS",
    "EXPECTED_DAY_CELLS",
    "Catalog",
    "build_catalog",
    "validate_real_dataset",
]

CATALOG_COLUMNS = ("code", "protein", "level", "replicate", "cell", "day", "n_pixels")
CONTROL_CELL = cell_label(Protein.CONTROL, 0)
_DAY_DIR = re.compile(r"^\d{6}(_\d{2})?$")
_RAW_CUBE = re.compile(r"^(\d{5})-fhs\.mat$")

# Verified composition of every acquisition day of the real dataset (02 section 7).
EXPECTED_DAY_CELLS: dict[str, dict[str, int]] = {
    "250122": {"PP-1": 10, "PP-2": 10, "PP-3": 9},
    "250124": {"PP-3": 1, "PP-4": 10, "PP-5": 10, "PP-6": 10},
    "250128": {"SP-1": 10, "SP-2": 10, "SP-3": 10, "SP-4": 4},
    "250130": {"SP-4": 6, "SP-5": 10, "SP-6": 10, "CP-1": 3},
    "250131_01": {"C-0": 29},
    "250131_02": {"CP-4": 10, "CP-5": 10, "CP-6": 9},
    "250204": {"C-0": 2, "CP-1": 7, "CP-2": 10, "CP-3": 10, "CP-6": 1},
    "250205": {"C-0": 29},
}


@dataclass(frozen=True)
class Catalog:
    """All patties of a dataset, sorted by code.

    Attributes
    ----------
    patties : tuple of Patty
        One entry per patty, sorted by code.
    n_pixels : tuple of int
        Number of masked HSI pixels of each patty, aligned with ``patties``.
    """

    patties: tuple[Patty, ...]
    n_pixels: tuple[int, ...]
    _by_code: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Check alignment, uniqueness and order of the patties."""
        if len(self.patties) != len(self.n_pixels):
            raise DatasetLayoutError("catalog: patties and pixel counts differ in length")
        codes = [p.code for p in self.patties]
        if codes != sorted(set(codes)):
            raise DatasetLayoutError("catalog: patty codes must be unique and sorted")
        object.__setattr__(self, "_by_code", {code: i for i, code in enumerate(codes)})

    def __len__(self) -> int:
        """Return the number of patties."""
        return len(self.patties)

    @property
    def codes(self) -> tuple[str, ...]:
        """Return all patty codes in catalogue order."""
        return tuple(p.code for p in self.patties)

    def patty(self, code: str) -> Patty:
        """Return the patty with ``code``.

        Raises
        ------
        KeyError
            If the code is not in the catalogue.
        """
        return self.patties[self._by_code[code]]

    def position(self, code: str) -> int:
        """Return the catalogue position of ``code``."""
        return self._by_code[code]

    def table(self) -> pd.DataFrame:
        """Return the catalogue as a table with the columns of ``CATALOG_COLUMNS``."""
        rows = [
            (p.code, p.protein.label, p.level, p.replicate, p.cell, p.day, n)
            for p, n in zip(self.patties, self.n_pixels, strict=True)
        ]
        return pd.DataFrame(rows, columns=list(CATALOG_COLUMNS))

    def to_csv_text(self) -> str:
        """Return the canonical CSV text of the catalogue."""
        buffer = io.StringIO()
        self.table().to_csv(buffer, index=False, lineterminator="\n")
        return buffer.getvalue()

    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical CSV text."""
        return hashlib.sha256(self.to_csv_text().encode("utf-8")).hexdigest()

    def save(self, path: Path) -> None:
        """Write the catalogue as CSV."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_csv_text(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Catalog:
        """Read a catalogue written by :meth:`save`, re-checking every code against its labels.

        Raises
        ------
        DatasetLayoutError
            If the file is missing or its rows contradict their codes.
        """
        if not path.is_file():
            raise DatasetLayoutError(
                f"catalogue not found: {path}; run 'python -m data_in_beef catalog'"
            )
        table = pd.read_csv(path, dtype={"code": str, "day": str})
        if tuple(table.columns) != CATALOG_COLUMNS:
            raise DatasetLayoutError(f"{path}: expected columns {CATALOG_COLUMNS}")
        patties, n_pixels = [], []
        columns = zip(
            table["code"].astype(str).tolist(),
            table["protein"].astype(str).tolist(),
            table["level"].astype(int).tolist(),
            table["replicate"].astype(int).tolist(),
            table["day"].astype(str).tolist(),
            table["n_pixels"].astype(int).tolist(),
            strict=True,
        )
        for code, label, level, replicate, day, count in columns:
            patty = _make_patty(code, day)
            if (patty.protein.label, patty.level, patty.replicate) != (label, level, replicate):
                raise DatasetLayoutError(f"{path}: row of {code} contradicts its code")
            patties.append(patty)
            n_pixels.append(count)
        return cls(tuple(patties), tuple(n_pixels))


def _make_patty(code: str, day: str) -> Patty:
    protein, level, replicate = parse_code(code)
    return Patty(code=code, protein=protein, level=level, replicate=replicate, day=day)


def _scan_days(hsi_dir: Path) -> dict[str, str]:
    """Map every patty code to the acquisition-day folder holding its raw cube."""
    if not hsi_dir.is_dir():
        raise DatasetLayoutError(f"HSI folder not found: {hsi_dir}")
    days: dict[str, str] = {}
    for day_dir in sorted(p for p in hsi_dir.iterdir() if p.is_dir() and _DAY_DIR.match(p.name)):
        for file in day_dir.iterdir():
            match = _RAW_CUBE.match(file.name)
            if match is None:
                continue
            code = match.group(1)
            if code in days:
                raise DatasetLayoutError(
                    f"patty {code} has raw cubes in both {days[code]} and {day_dir.name}"
                )
            days[code] = day_dir.name
    if not days:
        raise DatasetLayoutError(f"no acquisition-day folders with raw cubes in {hsi_dir}")
    return days


def build_catalog(data_root: Path) -> Catalog:
    """Build the catalogue from the dataset files and cross-check every source.

    Checks: each patty has a cube, mask, unfolded matrix and mean spectrum; the unfolded row
    count equals the mask pixel count; ``All_mean.mat`` and the microNIR table hold exactly the
    same patties with the same labels, and every patty has the same number of microNIR scans.

    Raises
    ------
    DatasetLayoutError
        On any missing file or inconsistency.
    """
    days = _scan_days(data_root / HSI_DIR)
    patties = [_make_patty(code, days[code]) for code in sorted(days)]
    n_pixels = []
    for patty in patties:
        paths = hsi_paths(data_root, patty.code, patty.day)
        for path in (paths.cube, paths.mean):
            if not path.is_file():
                raise DatasetLayoutError(f"missing dataset file: {path}")
        count = int(read_mask(paths.mask).sum())
        rows = unfolded_rows(paths.unfolded)
        if rows != count:
            raise DatasetLayoutError(
                f"patty {patty.code}: unfolded matrix has {rows} rows "
                f"but the mask has {count} pixels"
            )
        n_pixels.append(count)
    catalog = Catalog(tuple(patties), tuple(n_pixels))
    _check_all_mean(catalog, data_root / HSI_DIR / "meanSpectra" / "All_mean.mat")
    _check_micronir(catalog, data_root / MICRONIR_CSV)
    return catalog


def _check_all_mean(catalog: Catalog, path: Path) -> None:
    all_mean = read_all_mean(path)
    if sorted(all_mean.codes) != list(catalog.codes):
        missing = sorted(set(catalog.codes) - set(all_mean.codes))
        extra = sorted(set(all_mean.codes) - set(catalog.codes))
        raise DatasetLayoutError(f"{path}: patties differ (missing {missing}, extra {extra})")
    for code, protein_code, level in zip(
        all_mean.codes, all_mean.protein_file_codes, all_mean.levels, strict=True
    ):
        patty = catalog.patty(code)
        if (patty.protein.file_code, patty.level) != (int(protein_code), int(level)):
            raise DatasetLayoutError(f"{path}: labels of {code} contradict its code")


def _check_micronir(catalog: Catalog, path: Path) -> None:
    table = read_micronir_csv(path)
    counts = Counter(table.codes)
    if sorted(counts) != list(catalog.codes):
        missing = sorted(set(catalog.codes) - set(counts))
        extra = sorted(set(counts) - set(catalog.codes))
        raise DatasetLayoutError(f"{path}: patties differ (missing {missing}, extra {extra})")
    if len(set(counts.values())) != 1:
        raise DatasetLayoutError(f"{path}: patties have different numbers of scans")


def validate_real_dataset(catalog: Catalog) -> None:
    """Check the catalogue against the verified facts of the real dataset (02 sections 1, 7).

    Raises
    ------
    DatasetLayoutError
        Listing every difference: patty counts, per-cell counts, or the cell × day table.
    """
    problems = []
    if len(catalog) != N_PATTIES:
        problems.append(f"expected {N_PATTIES} patties, found {len(catalog)}")
    cells = Counter(p.cell for p in catalog.patties)
    for cell in ALL_CELLS:
        expected = N_CONTROLS if cell == CONTROL_CELL else MAX_REPLICATES_PER_CELL
        if cells.get(cell, 0) != expected:
            problems.append(f"cell {cell}: expected {expected} patties, found {cells.get(cell, 0)}")
    found: dict[str, Counter[str]] = {}
    for patty in catalog.patties:
        found.setdefault(patty.day, Counter())[patty.cell] += 1
    for day in sorted(set(found) | set(EXPECTED_DAY_CELLS)):
        if dict(found.get(day, Counter())) != EXPECTED_DAY_CELLS.get(day, {}):
            problems.append(
                f"day {day}: expected {EXPECTED_DAY_CELLS.get(day, {})}, "
                f"found {dict(found.get(day, {}))}"
            )
    if problems:
        raise DatasetLayoutError("dataset does not match 02-dataset.md: " + "; ".join(problems))
