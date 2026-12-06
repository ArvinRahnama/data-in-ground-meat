"""Fold generation for the split protocols P1, P2 and P3, with validation and JSON I/O.

Folds are lists of patty codes, never row indices (07 section 5). Every model run loads the
same saved folds, so PSNet and the baselines are evaluated on identical splits (05 section 4).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from data_in_beef.config import EvaluationConfig, InnerValConfig, Protocol
from data_in_beef.data.catalog import Catalog
from data_in_beef.domain import Protein, cell_label
from data_in_beef.errors import LeakageError
from data_in_beef.utils.seeding import derive_seed, make_rng

__all__ = [
    "Fold",
    "folds_digest",
    "inner_split",
    "load_folds",
    "make_folds",
    "make_p1",
    "make_p2",
    "make_p3",
    "save_folds",
    "validate_fold",
    "validate_folds",
]

CONTROL_CELL = cell_label(Protein.CONTROL, 0)
# Offset that separates inner-split seeds from outer-split seeds.
_INNER_SEED_OFFSET = 500_000


@dataclass(frozen=True, slots=True)
class Fold:
    """One fold of a protocol.

    Attributes
    ----------
    protocol : {"p1", "p2", "p3"}
        Split protocol.
    repeat : int
        Repeat (P1), seed (P2) or 0 (P3).
    fold : int
        Fold within the repeat; the day index for P3.
    train : tuple of str
        Inner-training patties. The outer training set is ``train`` plus ``val``.
    val : tuple of str
        Inner-validation patties; they depend only on the fold, never on the instrument.
    test : tuple of str
        Test patties, predicted once after training.
    """

    protocol: Protocol
    repeat: int
    fold: int
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    @property
    def outer_train(self) -> tuple[str, ...]:
        """Return all training patties, inner-train and inner-validation, sorted."""
        return tuple(sorted(self.train + self.val))

    @property
    def key(self) -> str:
        """Return a short identifier, e.g. ``"p1-r2-f3"``."""
        return f"{self.protocol}-r{self.repeat}-f{self.fold}"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "protocol": self.protocol,
            "repeat": self.repeat,
            "fold": self.fold,
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fold:
        """Rebuild a fold written by :meth:`to_dict`."""
        return cls(
            protocol=data["protocol"],
            repeat=int(data["repeat"]),
            fold=int(data["fold"]),
            train=tuple(data["train"]),
            val=tuple(data["val"]),
            test=tuple(data["test"]),
        )


def inner_split(
    outer_train: Sequence[str],
    catalog: Catalog,
    settings: InnerValConfig,
    seed: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split an outer training set into inner-train and inner-validation patties.

    When every cell is present with at least two patties, ``settings.per_protein_cell`` patties
    of each protein cell and ``settings.controls`` controls are held out. Otherwise (P3 folds
    missing cells) ``settings.fraction_when_cells_missing`` of every available cell is held out,
    always leaving at least one patty of the cell in training.

    Returns
    -------
    (train, val) : tuple of tuple of str
        Sorted patty codes.
    """
    rng = make_rng(seed)
    by_cell: dict[str, list[str]] = defaultdict(list)
    for code in sorted(outer_train):
        by_cell[catalog.patty(code).cell].append(code)
    all_cells = {p.cell for p in catalog.patties}
    complete = set(by_cell) == all_cells and all(len(v) >= 2 for v in by_cell.values())  # noqa: PLR2004
    val: list[str] = []
    for cell in sorted(by_cell):
        codes = by_cell[cell]
        if complete:
            n_val = settings.controls if cell == CONTROL_CELL else settings.per_protein_cell
        else:
            n_val = round(settings.fraction_when_cells_missing * len(codes))
        n_val = min(n_val, len(codes) - 1)
        if n_val > 0:
            val.extend(rng.choice(codes, size=n_val, replace=False).tolist())
    val_set = set(val)
    train = tuple(c for c in sorted(outer_train) if c not in val_set)
    return train, tuple(sorted(val_set))


def _fold(
    key: tuple[Protocol, int, int],
    outer_train: Sequence[str],
    test: Sequence[str],
    catalog: Catalog,
    config: EvaluationConfig,
) -> Fold:
    """Build a fold from its (protocol, repeat, fold) key, outer training set and test set."""
    protocol, repeat, fold = key
    seed = derive_seed(config.base_seed, repeat, fold) + _INNER_SEED_OFFSET
    train, val = inner_split(outer_train, catalog, config.inner_val, seed)
    return Fold(protocol, repeat, fold, train, val, tuple(sorted(test)))


def make_p1(catalog: Catalog, config: EvaluationConfig) -> list[Fold]:
    """Repeated stratified k-fold CV on the cell label (05 section 4, P1)."""
    codes = np.asarray(catalog.codes)
    cells = np.asarray([p.cell for p in catalog.patties])
    folds = []
    for repeat in range(config.p1.n_repeats):
        splitter = StratifiedKFold(
            n_splits=config.p1.n_splits, shuffle=True, random_state=config.base_seed + repeat
        )
        for fold, (train_idx, test_idx) in enumerate(splitter.split(codes, cells)):
            folds.append(
                _fold(("p1", repeat, fold), codes[train_idx], codes[test_idx], catalog, config)
            )
    return folds


def make_p2(catalog: Catalog, config: EvaluationConfig) -> list[Fold]:
    """Stratified train/test split per cell, repeated over seeds (05 section 4, P2)."""
    by_cell: dict[str, list[str]] = defaultdict(list)
    for patty in catalog.patties:
        by_cell[patty.cell].append(patty.code)
    folds = []
    for seed in range(config.p2.n_seeds):
        rng = make_rng(config.base_seed + seed)
        test: list[str] = []
        for cell in sorted(by_cell):
            codes = by_cell[cell]
            n_test = round(config.p2.test_fraction * len(codes))
            test.extend(rng.choice(codes, size=n_test, replace=False).tolist())
        test_set = set(test)
        outer = [c for c in catalog.codes if c not in test_set]
        folds.append(_fold(("p2", seed, 0), outer, test, catalog, config))
    return folds


def make_p3(catalog: Catalog, config: EvaluationConfig) -> list[Fold]:
    """Leave-one-day-out: each fold tests all patties of one acquisition day (P3).

    Raises
    ------
    LeakageError
        If holding out a day would remove a protein type from training.
    """
    days = sorted({p.day for p in catalog.patties})
    folds = []
    for fold, day in enumerate(days):
        test = [p.code for p in catalog.patties if p.day == day]
        outer = [p.code for p in catalog.patties if p.day != day]
        missing = set(Protein) - {catalog.patty(c).protein for c in outer}
        if missing:
            labels = sorted(p.label for p in missing)
            raise LeakageError(f"P3: holding out day {day} leaves no {labels} patties in training")
        folds.append(_fold(("p3", 0, fold), outer, test, catalog, config))
    return folds


def make_folds(catalog: Catalog, protocol: Protocol, config: EvaluationConfig) -> list[Fold]:
    """Return the validated folds of ``protocol``."""
    makers = {"p1": make_p1, "p2": make_p2, "p3": make_p3}
    if protocol not in makers:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {sorted(makers)}")
    folds = makers[protocol](catalog, config)
    validate_folds(folds, catalog)
    return folds


def make_confirmation_folds(
    catalog: Catalog, protocol: Protocol, config: EvaluationConfig
) -> list[Fold]:
    """Use fresh P1 repeats 5–9 or P2 seeds 10–19 with the original split design."""
    if protocol not in ("p1", "p2"):
        raise ValueError("confirmation is defined for P1 and P2")
    extended = replace(
        config, p1=replace(config.p1, n_repeats=10), p2=replace(config.p2, n_seeds=20)
    )
    start = 5 if protocol == "p1" else 10
    return [fold for fold in make_folds(catalog, protocol, extended) if fold.repeat >= start]


def validate_fold(fold: Fold, catalog: Catalog) -> None:
    """Check one fold's identities, disjointness and training-class coverage."""
    known = set(catalog.codes)
    train, val, test = set(fold.train), set(fold.val), set(fold.test)
    if (train & val) or (train & test) or (val & test):
        raise LeakageError(f"{fold.key}: patties shared between train, val and test")
    if not (train | val | test) <= known:
        raise LeakageError(f"{fold.key}: patties not in the catalogue")
    if (train | val | test) != known:
        raise LeakageError(f"{fold.key}: some patties are in no set")
    if any(len(part) != len(set(part)) for part in (fold.train, fold.val, fold.test)):
        raise LeakageError(f"{fold.key}: duplicate patty codes")
    missing = set(Protein) - {catalog.patty(c).protein for c in train}
    if missing:
        raise LeakageError(f"{fold.key}: no {sorted(p.label for p in missing)} in training")


def validate_folds(folds: Sequence[Fold], catalog: Catalog) -> None:
    """Check the split invariants I1 and the protocol structure (05 section 4).

    Raises
    ------
    LeakageError
        If a fold shares patties between train, val and test, uses unknown patties, misses
        patties, lacks a protein type in training, or the test sets of a P1 repeat or of P3 do
        not partition the catalogue.
    """
    known = set(catalog.codes)
    tests_by_group: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
    for fold in folds:
        validate_fold(fold, catalog)
        tests_by_group[(fold.protocol, fold.repeat)].update(fold.test)
    for (protocol, repeat), counts in tests_by_group.items():
        if protocol in ("p1", "p3") and (set(counts) != known or max(counts.values()) != 1):
            raise LeakageError(
                f"{protocol} repeat {repeat}: test sets do not partition the catalogue"
            )


def folds_digest(folds: Sequence[Fold]) -> str:
    """Return the SHA-256 digest of the canonical JSON of the folds."""
    text = json.dumps([f.to_dict() for f in folds], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_folds(path: Path, folds: Sequence[Fold], catalog: Catalog) -> None:
    """Write folds to ``splits.json`` together with the catalogue and folds digests."""
    payload = {
        "catalog_digest": catalog.digest(),
        "folds_digest": folds_digest(folds),
        "folds": [f.to_dict() for f in folds],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_folds(path: Path, catalog: Catalog) -> list[Fold]:
    """Read folds written by :func:`save_folds` and re-validate them.

    Raises
    ------
    LeakageError
        If the folds were made for another catalogue, were modified, or break an invariant.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["catalog_digest"] != catalog.digest():
        raise LeakageError(f"{path}: folds were generated for a different catalogue")
    folds = [Fold.from_dict(d) for d in payload["folds"]]
    if folds_digest(folds) != payload["folds_digest"]:
        raise LeakageError(f"{path}: folds were modified after they were saved")
    validate_folds(folds, catalog)
    return folds
