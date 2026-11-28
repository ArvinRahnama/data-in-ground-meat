"""Domain vocabulary: proteins, compliance classes, patties, sample codes and decision rules.

Everything here is pure and shared by all packages (06 section 4). The class order
``[C, PP, SP, CP]`` and the order of the protein-specific level outputs ``[PP, SP, CP]`` are
defined once, in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum

from data_in_beef.errors import DatasetLayoutError

__all__ = [
    "ALL_CELLS",
    "LEGAL_LIMIT_PCT",
    "LEVELS",
    "LEVEL_PROTEINS",
    "LEVEL_THRESHOLD",
    "MAX_LEVEL",
    "MAX_REPLICATES_PER_CELL",
    "N_CONTROLS",
    "N_PATTIES",
    "PROTEINS",
    "Compliance",
    "Patty",
    "Protein",
    "cell_label",
    "decide_compliance",
    "parse_code",
    "true_compliance",
]

N_PATTIES = 240
N_CONTROLS = 60
MAX_REPLICATES_PER_CELL = 10
LEVELS = (1, 2, 3, 4, 5, 6)
MAX_LEVEL = 6
# Spanish Royal Decree 474/2014: at most 3 % w/w added plant protein.
LEGAL_LIMIT_PCT = 3
# Formulated levels are integers: 3 % is the highest legal one, 4 % the lowest illegal one.
LEVEL_THRESHOLD = 3.5


class Protein(IntEnum):
    """Protein type; the value is the model class index, the dataset code is ``value + 1``."""

    CONTROL = 0
    PEA = 1
    SOY = 2
    CHICKPEA = 3

    @property
    def label(self) -> str:
        """Return the short label used in the reference study (C, PP, SP, CP)."""
        return _LABELS[self]

    @property
    def file_code(self) -> int:
        """Return the first digit of the dataset sample code (1–4)."""
        return int(self) + 1

    @property
    def is_control(self) -> bool:
        """Return whether this is pure beef."""
        return self is Protein.CONTROL

    @classmethod
    def from_file_code(cls, digit: int) -> Protein:
        """Return the protein of a dataset code digit (1 = C, 2 = PP, 3 = SP, 4 = CP).

        Raises
        ------
        DatasetLayoutError
            If ``digit`` is not 1–4.
        """
        if digit not in (1, 2, 3, 4):
            raise DatasetLayoutError(f"protein code must be 1-4, got {digit}")
        return cls(digit - 1)

    @classmethod
    def from_label(cls, label: str) -> Protein:
        """Return the protein of a short label (C, PP, SP, CP).

        Raises
        ------
        ValueError
            If ``label`` is not one of the four labels.
        """
        for protein, known in _LABELS.items():
            if known == label:
                return protein
        raise ValueError(
            f"unknown protein label {label!r}; expected one of {list(_LABELS.values())}"
        )


_LABELS = {
    Protein.CONTROL: "C",
    Protein.PEA: "PP",
    Protein.SOY: "SP",
    Protein.CHICKPEA: "CP",
}

PROTEINS: tuple[Protein, ...] = tuple(Protein)
LEVEL_PROTEINS: tuple[Protein, ...] = (Protein.PEA, Protein.SOY, Protein.CHICKPEA)


class Compliance(StrEnum):
    """Legal compliance class of a patty (task T3)."""

    CONTROL = "C"
    COMPLIANT = "<=3%"
    NON_COMPLIANT = ">3%"


def cell_label(protein: Protein, level: int) -> str:
    """Return the cell label of a protein and level, e.g. ``"PP-3"`` or ``"C-0"``."""
    return f"{protein.label}-{level}"


ALL_CELLS: tuple[str, ...] = (
    cell_label(Protein.CONTROL, 0),
    *(cell_label(protein, level) for protein in LEVEL_PROTEINS for level in LEVELS),
)


def true_compliance(protein: Protein, level: int) -> Compliance:
    """Return the reference compliance class of a formulated patty."""
    if protein.is_control:
        return Compliance.CONTROL
    return Compliance.COMPLIANT if level <= LEGAL_LIMIT_PCT else Compliance.NON_COMPLIANT


def decide_compliance(
    protein: Protein, level: float, threshold: float = LEVEL_THRESHOLD
) -> Compliance:
    """Return the predicted compliance class from a predicted type and level (04 section 7).

    Parameters
    ----------
    protein : Protein
        Predicted protein type.
    level : float
        Predicted inclusion level in % w/w (ignored for controls).
    threshold : float, default 3.5
        Levels up to and including the threshold are compliant.
    """
    if protein.is_control:
        return Compliance.CONTROL
    return Compliance.COMPLIANT if level <= threshold else Compliance.NON_COMPLIANT


@dataclass(frozen=True, slots=True)
class Patty:
    """One physical patty: the unit of analysis (ADR-0002).

    Attributes
    ----------
    code : str
        Five-digit sample code, e.g. ``"20304"``.
    protein : Protein
        Added protein, or ``CONTROL``.
    level : int
        Inclusion level in % w/w; 0 for controls.
    replicate : int
        Replicate number; 1–10 for protein cells, 1–60 for controls.
    day : str
        HSI acquisition-day folder, e.g. ``"250124"``.
    """

    code: str
    protein: Protein
    level: int
    replicate: int
    day: str

    @property
    def cell(self) -> str:
        """Return the cell label, e.g. ``"PP-3"``."""
        return cell_label(self.protein, self.level)

    @property
    def compliance(self) -> Compliance:
        """Return the reference compliance class."""
        return true_compliance(self.protein, self.level)


def parse_code(code: str) -> tuple[Protein, int, int]:
    """Parse a five-digit sample code into (protein, level, replicate).

    Protein codes are ``P LL RR`` (protein, level 01–06, replicate 01–10). Controls are the
    exception (02 section 4): ``10101``–``10160`` are a running number, so their level is 0 and
    their replicate is the last two digits.

    Raises
    ------
    DatasetLayoutError
        If the code does not follow this scheme.
    """
    if len(code) != 5 or not code.isdigit():  # noqa: PLR2004 - codes have five digits
        raise DatasetLayoutError(f"sample code must have five digits, got {code!r}")
    protein = Protein.from_file_code(int(code[0]))
    if protein.is_control:
        replicate = int(code[3:])
        if code[1:3] != "01" or not 1 <= replicate <= N_CONTROLS:
            raise DatasetLayoutError(f"control codes run from 10101 to 10160, got {code!r}")
        return protein, 0, replicate
    level, replicate = int(code[1:3]), int(code[3:])
    if level not in LEVELS or not 1 <= replicate <= MAX_REPLICATES_PER_CELL:
        raise DatasetLayoutError(
            f"code {code!r}: level must be 1-6 and replicate 1-{MAX_REPLICATES_PER_CELL}"
        )
    return protein, level, replicate
