"""Shared fixtures: a synthetic mini-dataset with the real file layout (06 section 11).

Two patties per cell (38 patties), small cubes, and a separable spectral bump per protein whose
height grows with the level, so models can be tested for learning something real.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from PIL import Image

from data_in_beef.data.cache import build_cache
from data_in_beef.domain import LEVEL_PROTEINS, LEVELS, Protein

N_BANDS = 256
N_MICRONIR = 125
SYN_REPLICATES = 2
SYN_ROWS, SYN_COLS = 10, 12
# Each class is acquired on two days, so leave-one-day-out keeps every class in training.
SYN_DAYS = {
    Protein.CONTROL: ("250131_01", "250205"),
    Protein.PEA: ("250122", "250124"),
    Protein.SOY: ("250128", "250130"),
    Protein.CHICKPEA: ("250131_02", "250204"),
}
BUMP_BAND = {Protein.PEA: 90, Protein.SOY: 150, Protein.CHICKPEA: 210}
SCANS_PER_PATTY = 5


@dataclass(frozen=True)
class SyntheticPatty:
    code: str
    protein: Protein
    level: int
    replicate: int
    day: str


def synthetic_patties(
    replicates: int = SYN_REPLICATES, control_replicates: int | None = None
) -> list[SyntheticPatty]:
    patties = []
    for rep in range(1, (control_replicates or replicates) + 1):
        day = SYN_DAYS[Protein.CONTROL][(rep - 1) % 2]
        patties.append(SyntheticPatty(f"101{rep:02d}", Protein.CONTROL, 0, rep, day))
    for protein in LEVEL_PROTEINS:
        for level in LEVELS:
            for rep in range(1, replicates + 1):
                day = SYN_DAYS[protein][(rep - 1) % 2]
                code = f"{protein.file_code}{level:02d}{rep:02d}"
                patties.append(SyntheticPatty(code, protein, level, rep, day))
    return sorted(patties, key=lambda p: p.code)


def _bump(center: float, n: int, width: float) -> np.ndarray:
    x = np.arange(n)
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def _comma(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}".rstrip("0").rstrip(".").replace(".", ",")


def make_synthetic_dataset(
    root: Path,
    seed: int = 0,
    replicates: int = SYN_REPLICATES,
    control_replicates: int | None = None,
) -> Path:
    """Write the synthetic dataset under ``root`` and return ``root``."""
    rng = np.random.default_rng(seed)
    hsi = root / "HSI"
    for sub in ("cubes", "gtruth", "unfolded", "meanSpectra"):
        (hsi / sub).mkdir(parents=True, exist_ok=True)
    days = sorted({d for pair in SYN_DAYS.values() for d in pair})
    for index, day in enumerate(days):
        (hsi / day / "references").mkdir(parents=True, exist_ok=True)
        white = np.full((SYN_COLS, N_BANDS), 1000.0 + 10.0 * index)
        scipy.io.savemat(hsi / day / "references" / "White-profile.mat", {"perfilMaximos": white})
        scipy.io.savemat(
            hsi / day / "references" / "Black-profile.mat", {"perfilMinimos": white * 0.01}
        )

    wavelengths = np.linspace(900.0, 1700.0, N_BANDS)
    base = 0.35 + 0.08 * np.sin(np.linspace(0.0, 3.0 * np.pi, N_BANDS))
    patties = synthetic_patties(replicates, control_replicates)
    means = []
    for patty in patties:
        mask = np.zeros((SYN_ROWS, SYN_COLS), dtype=bool)
        mask[2:8, 2 : 8 + patty.replicate] = True
        signal = base.copy()
        if not patty.protein.is_control:
            signal = signal + 0.012 * patty.level * _bump(BUMP_BAND[patty.protein], N_BANDS, 6.0)
        cube = 0.05 + 0.01 * rng.random((SYN_ROWS, SYN_COLS, N_BANDS))
        cube[mask] = signal + rng.normal(0.0, 0.003, (int(mask.sum()), N_BANDS))
        unfolded = cube[mask]
        scipy.io.savemat(hsi / "cubes" / f"{patty.code}-nhs.mat", {"hsImage": cube})
        scipy.io.savemat(hsi / patty.day / f"{patty.code}-fhs.mat", {"hsImage": cube * 4000.0})
        Image.fromarray(mask.astype(np.uint8) * 255).save(
            hsi / "gtruth" / f"{patty.code}-gtruth.png"
        )
        scipy.io.savemat(hsi / "unfolded" / f"{patty.code}-2D.mat", {"unfoldedHypercube": unfolded})
        mean = unfolded.mean(axis=0)
        scipy.io.savemat(
            hsi / "meanSpectra" / f"{patty.code}-mean.mat", {"meanSpectra": mean[None, :]}
        )
        means.append(mean)
    hs_all = np.vstack(means)
    scipy.io.savemat(
        hsi / "meanSpectra" / "All_mean.mat",
        {
            "allLabels": np.array([[float(p.code)] for p in patties]),
            "protein": np.array([[float(p.protein.file_code)] for p in patties]),
            "percentage": np.array([[float(p.level)] for p in patties]),
            "hsAll": hs_all,
            "hsAllrec": hs_all[:, 32:],
            "wv": wavelengths[None, :],
            "wvrec": wavelengths[None, 32:],
        },
    )
    _write_micronir(root, patties, rng)
    return root


def _write_micronir(root: Path, patties: list[SyntheticPatty], rng: np.random.Generator) -> None:
    wavelengths = np.linspace(908.1, 1676.2, N_MICRONIR)
    header = ["sample_protein", "sample_percentage", "sample_code"]
    header += [_comma(w, 3) for w in wavelengths]
    header += ["Instrument Serial Number", "Temperature", "Notes", "Timestamp", "Integration Time"]
    base = 0.8 - 0.2 * np.sin(np.linspace(0.0, 2.0 * np.pi, N_MICRONIR))
    lines = [";".join(header)]
    for patty in patties:
        signal = base.copy()
        if not patty.protein.is_control:
            center = BUMP_BAND[patty.protein] * N_MICRONIR / N_BANDS
            signal = signal - 0.01 * patty.level * _bump(center, N_MICRONIR, 3.0)
        for scan in range(1, SCANS_PER_PATTY + 1):
            values = signal + rng.normal(0.0, 0.002, N_MICRONIR)
            row = [str(patty.protein.file_code), str(patty.level), f"{patty.code}-{scan}.sam"]
            row += [_comma(v) for v in values]
            row += ["M1-0001", _comma(26.5 + 0.1 * scan, 2), "", "22/01/2025 10:00", "10,3"]
            lines.append(";".join(row))
    # Five trailing empty rows; like the real file, one holds a single space in a band column.
    quirk = [""] * len(header)
    quirk[4] = " "
    lines.append(";".join(quirk))
    lines.extend([";" * (len(header) - 1)] * 4)
    (root / "microNIR").mkdir(parents=True, exist_ok=True)
    (root / "microNIR" / "All_data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic dataset shared by the whole test session (read-only by convention)."""
    return make_synthetic_dataset(tmp_path_factory.mktemp("synthetic_dataset"))


@pytest.fixture(scope="session")
def synthetic_cache_dir(synthetic_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The cache of the synthetic dataset, built once per session."""
    cache_dir = tmp_path_factory.mktemp("synthetic_cache")
    build_cache(synthetic_root, cache_dir)
    return cache_dir


@pytest.fixture(scope="session")
def real_data_root() -> Path:
    """The real dataset, from DIB_DATA_ROOT; tests using it carry the realdata marker."""
    value = os.environ.get("DIB_DATA_ROOT")
    if not value or not Path(value).is_dir():
        pytest.skip("set DIB_DATA_ROOT to run tests against the real dataset")
    return Path(value)


@pytest.fixture(scope="session")
def real_cache_dir() -> Path:
    """The cache of the real dataset, from DIB_CACHE_DIR."""
    value = os.environ.get("DIB_CACHE_DIR")
    if not value or not (Path(value) / "manifest.json").is_file():
        pytest.skip("set DIB_CACHE_DIR to a built real-data cache to run this test")
    return Path(value)
