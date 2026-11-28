from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest

from data_in_beef.config import EvaluationConfig
from data_in_beef.data.catalog import EXPECTED_DAY_CELLS, Catalog, build_catalog
from data_in_beef.domain import Patty, Protein
from data_in_beef.errors import LeakageError
from data_in_beef.splits import (
    Fold,
    folds_digest,
    load_folds,
    make_folds,
    save_folds,
    validate_folds,
)


def _documented_catalog() -> Catalog:
    """A catalogue with the documented cell x day composition of the real dataset (240)."""
    patties, counters = [], Counter[str]()
    for day, cells in EXPECTED_DAY_CELLS.items():
        for cell, count in cells.items():
            label, level = cell.split("-")
            protein = Protein.from_label(label)
            for _ in range(count):
                counters[cell] += 1
                rep = counters[cell]
                if protein is Protein.CONTROL:
                    code = f"101{rep:02d}"
                else:
                    code = f"{protein.file_code}{int(level):02d}{rep:02d}"
                patties.append(Patty(code, protein, int(level), rep, day))
    patties.sort(key=lambda p: p.code)
    return Catalog(tuple(patties), tuple(2000 for _ in patties))


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return _documented_catalog()


def test_p1_structure(catalog: Catalog) -> None:
    folds = make_folds(catalog, "p1", EvaluationConfig())
    assert len(folds) == 25
    for fold in folds:
        test_cells = Counter(catalog.patty(c).cell for c in fold.test)
        assert test_cells["C-0"] == 12
        assert all(n == 2 for cell, n in test_cells.items() if cell != "C-0")
        assert len(fold.test) == 48
        assert len(fold.val) == 24
        val_cells = Counter(catalog.patty(c).cell for c in fold.val)
        assert val_cells["C-0"] == 6
        assert all(n == 1 for cell, n in val_cells.items() if cell != "C-0")
        assert len(fold.train) == 168


def test_p1_repeats_differ(catalog: Catalog) -> None:
    folds = make_folds(catalog, "p1", EvaluationConfig())
    assert set(folds[0].test) != set(folds[5].test)


def test_p2_structure(catalog: Catalog) -> None:
    folds = make_folds(catalog, "p2", EvaluationConfig())
    assert len(folds) == 10
    for fold in folds:
        assert len(fold.test) == 72
        assert len(fold.outer_train) == 168
        cells = Counter(catalog.patty(c).cell for c in fold.test)
        assert cells["C-0"] == 18
        assert all(n == 3 for cell, n in cells.items() if cell != "C-0")


def test_p3_holds_out_each_day_and_keeps_every_type_in_training(catalog: Catalog) -> None:
    folds = make_folds(catalog, "p3", EvaluationConfig())
    assert len(folds) == 8
    for fold in folds:
        days = {catalog.patty(c).day for c in fold.test}
        assert len(days) == 1
        assert {catalog.patty(c).protein for c in fold.train} == set(Protein)
        assert sorted(len(fold.test) for fold in folds) == sorted(
            sum(cells.values()) for cells in EXPECTED_DAY_CELLS.values()
        )


def test_splits_are_deterministic(catalog: Catalog) -> None:
    config = EvaluationConfig()
    assert folds_digest(make_folds(catalog, "p1", config)) == folds_digest(
        make_folds(catalog, "p1", config)
    )
    other = dataclasses.replace(config, base_seed=1)
    assert folds_digest(make_folds(catalog, "p1", config)) != folds_digest(
        make_folds(catalog, "p1", other)
    )


def test_overlap_is_a_leakage_error(catalog: Catalog) -> None:
    fold = make_folds(catalog, "p2", EvaluationConfig())[0]
    leaked = dataclasses.replace(fold, train=(*fold.train, fold.test[0]))
    with pytest.raises(LeakageError, match="shared"):
        validate_folds([leaked], catalog)


def test_missing_and_unknown_patties_are_errors(catalog: Catalog) -> None:
    fold = make_folds(catalog, "p2", EvaluationConfig())[0]
    with pytest.raises(LeakageError, match="in no set"):
        validate_folds([dataclasses.replace(fold, test=fold.test[1:])], catalog)
    with pytest.raises(LeakageError, match="not in the catalogue"):
        validate_folds([dataclasses.replace(fold, test=(*fold.test, "99999"))], catalog)


def test_p1_test_sets_must_partition_the_catalogue(catalog: Catalog) -> None:
    folds = make_folds(catalog, "p1", EvaluationConfig())[:5]
    broken = [dataclasses.replace(folds[0], fold=9), *folds[1:]]
    broken[0] = dataclasses.replace(folds[1], fold=0)  # same test set twice in one repeat
    with pytest.raises(LeakageError, match="partition"):
        validate_folds(broken, catalog)


def test_missing_type_in_training_is_an_error(catalog: Catalog) -> None:
    fold = make_folds(catalog, "p2", EvaluationConfig())[0]
    controls = [c for c in fold.train if catalog.patty(c).protein is Protein.CONTROL]
    moved = dataclasses.replace(
        fold,
        train=tuple(c for c in fold.train if c not in controls),
        test=tuple(sorted((*fold.test, *controls))),
    )
    with pytest.raises(LeakageError, match="no \\['C'\\] in training"):
        validate_folds([moved], catalog)


def test_json_round_trip_and_tamper_detection(catalog: Catalog, tmp_path: Path) -> None:
    folds = make_folds(catalog, "p3", EvaluationConfig())
    path = tmp_path / "splits.json"
    save_folds(path, folds, catalog)
    assert load_folds(path, catalog) == folds
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["folds"][0]["test"] = payload["folds"][0]["test"][1:]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(LeakageError, match="modified"):
        load_folds(path, catalog)


def test_folds_for_another_catalogue_are_rejected(
    catalog: Catalog, synthetic_root: Path, tmp_path: Path
) -> None:
    path = tmp_path / "splits.json"
    save_folds(path, make_folds(catalog, "p3", EvaluationConfig()), catalog)
    with pytest.raises(LeakageError, match="different catalogue"):
        load_folds(path, build_catalog(synthetic_root))


def test_folds_on_the_synthetic_dataset(synthetic_root: Path) -> None:
    synthetic = build_catalog(synthetic_root)
    config = EvaluationConfig()
    # Two patties per cell: P1 is not possible with 5 folds, but P2 and P3 are.
    p3 = make_folds(synthetic, "p3", config)
    assert len(p3) == 8
    assert all(len(f.val) >= 0 for f in p3)
    small_p1 = dataclasses.replace(
        config, p1=dataclasses.replace(config.p1, n_splits=2, n_repeats=1)
    )
    folds = make_folds(synthetic, "p1", small_p1)
    assert len(folds) == 2
    assert isinstance(folds[0], Fold)
