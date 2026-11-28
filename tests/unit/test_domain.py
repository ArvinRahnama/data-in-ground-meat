from __future__ import annotations

import pytest

from data_in_beef.domain import (
    ALL_CELLS,
    LEVEL_PROTEINS,
    PROTEINS,
    Compliance,
    Patty,
    Protein,
    decide_compliance,
    parse_code,
    true_compliance,
)
from data_in_beef.errors import DatasetLayoutError


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("20304", (Protein.PEA, 3, 4)),
        ("30610", (Protein.SOY, 6, 10)),
        ("40101", (Protein.CHICKPEA, 1, 1)),
        ("10101", (Protein.CONTROL, 0, 1)),
        ("10160", (Protein.CONTROL, 0, 60)),
        ("10130", (Protein.CONTROL, 0, 30)),
    ],
)
def test_parse_code(code: str, expected: tuple[Protein, int, int]) -> None:
    assert parse_code(code) == expected


@pytest.mark.parametrize(
    "code",
    ["2030", "203041", "2030a", "50101", "20704", "20311", "20300", "10161", "10201", "10100"],
)
def test_parse_code_rejects_invalid_codes(code: str) -> None:
    with pytest.raises(DatasetLayoutError):
        parse_code(code)


def test_class_and_level_orders() -> None:
    assert [p.label for p in PROTEINS] == ["C", "PP", "SP", "CP"]
    assert [p.label for p in LEVEL_PROTEINS] == ["PP", "SP", "CP"]
    assert [int(p) for p in PROTEINS] == [0, 1, 2, 3]


@pytest.mark.parametrize("protein", list(Protein))
def test_protein_codes_round_trip(protein: Protein) -> None:
    assert Protein.from_file_code(protein.file_code) is protein
    assert Protein.from_label(protein.label) is protein


def test_unknown_protein_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown protein label"):
        Protein.from_label("XX")


def test_cells() -> None:
    assert len(ALL_CELLS) == 19
    assert ALL_CELLS[0] == "C-0"
    assert "CP-6" in ALL_CELLS


@pytest.mark.parametrize(
    ("protein", "level", "expected"),
    [
        (Protein.CONTROL, 0, Compliance.CONTROL),
        (Protein.PEA, 3, Compliance.COMPLIANT),
        (Protein.PEA, 4, Compliance.NON_COMPLIANT),
        (Protein.CHICKPEA, 1, Compliance.COMPLIANT),
    ],
)
def test_true_compliance(protein: Protein, level: int, expected: Compliance) -> None:
    assert true_compliance(protein, level) is expected


@pytest.mark.parametrize(
    ("protein", "level", "expected"),
    [
        (Protein.SOY, 3.49, Compliance.COMPLIANT),
        (Protein.SOY, 3.5, Compliance.COMPLIANT),
        (Protein.SOY, 3.51, Compliance.NON_COMPLIANT),
        (Protein.CONTROL, 5.0, Compliance.CONTROL),
    ],
)
def test_decide_compliance_threshold(protein: Protein, level: float, expected: Compliance) -> None:
    assert decide_compliance(protein, level) is expected


def test_patty_properties() -> None:
    patty = Patty("20304", Protein.PEA, 3, 4, "250122")
    assert patty.cell == "PP-3"
    assert patty.compliance is Compliance.COMPLIANT
    control = Patty("10101", Protein.CONTROL, 0, 1, "250131_01")
    assert control.cell == "C-0"
    assert control.compliance is Compliance.CONTROL
