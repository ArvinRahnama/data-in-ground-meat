"""End-to-end evaluation on the synthetic dataset with small test-only models (M3 DoD)."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_in_beef.config import EvaluationConfig, P1Config
from data_in_beef.data.cache import open_cache
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import HsiPixelSource, InstanceSource
from data_in_beef.domain import LEVEL_PROTEINS, PROTEINS
from data_in_beef.experiments.evaluate import run_evaluation
from data_in_beef.models.base import FitReport, InstanceOutputs, PattyPredictions
from data_in_beef.splits import Fold, make_folds
from data_in_beef.utils.runs import RunWriter, is_done


class MajorityClassModel:
    """Predicts the most frequent training type for every patty (chance level)."""

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        types = [catalog.patty(c).protein for c in fold.outer_train]
        self.majority = max(set(types), key=types.count)
        return FitReport(seconds=0.0)

    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions:
        proba = np.zeros((len(codes), 4))
        proba[:, int(self.majority)] = 1.0
        return PattyPredictions(
            tuple(codes), proba, np.zeros((len(codes), 3)), np.ones(len(codes), dtype=np.int32)
        )

    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs | None:
        return None

    def save(self, path: Path) -> None:
        path.write_text(str(int(self.majority)), encoding="utf-8")


class CentroidModel:
    """Nearest type centroid on mean spectra; level from the projection on the protein direction."""

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        started = time.perf_counter()
        self._fit(fold.train, source, catalog)
        val = self.predict(fold.val, source) if fold.val else None
        self._fit(fold.outer_train, source, catalog)
        return FitReport(seconds=time.perf_counter() - started, val_predictions=val)

    def _fit(self, codes: Sequence[str], source: InstanceSource, catalog: Catalog) -> None:
        means = {c: source.instances(c).mean(axis=0) for c in codes}
        self.centroids = np.vstack(
            [
                np.mean([means[c] for c in codes if catalog.patty(c).protein is p], axis=0)
                for p in PROTEINS
            ]
        )
        self.slopes = []
        for protein in LEVEL_PROTEINS:
            direction = self.centroids[int(protein)] - self.centroids[0]
            xs = [
                float((means[c] - self.centroids[0]) @ direction)
                for c in codes
                if catalog.patty(c).protein is protein
            ]
            ys = [catalog.patty(c).level for c in codes if catalog.patty(c).protein is protein]
            self.slopes.append((direction, float(np.polyfit(xs, ys, 1)[0])))

    def _predict_one(self, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        distance = np.linalg.norm(self.centroids - mean, axis=1)
        score = np.exp(-(distance - distance.min()) / (distance.std() + 1e-9))
        levels = np.array([float((mean - self.centroids[0]) @ d) * s for d, s in self.slopes])
        return score / score.sum(), levels

    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions:
        outputs = [self._predict_one(source.instances(c).mean(axis=0)) for c in codes]
        return PattyPredictions(
            tuple(codes),
            np.vstack([o[0] for o in outputs]),
            np.vstack([o[1] for o in outputs]),
            np.asarray([source.instances(c).shape[0] for c in codes], dtype=np.int32),
        )

    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs:
        pairs = [self._predict_one(row) for row in source.instances(code)]
        return InstanceOutputs(
            code,
            np.vstack([p[0] for p in pairs]).astype(np.float32),
            np.vstack([p[1] for p in pairs]).astype(np.float32),
        )

    def save(self, path: Path) -> None:
        np.save(path.with_suffix(".npy"), self.centroids)


@pytest.fixture(scope="module")
def setup(synthetic_cache_dir: Path) -> tuple[HsiPixelSource, Catalog, list[Fold]]:
    cache = open_cache(synthetic_cache_dir)
    config = dataclasses.replace(EvaluationConfig(), p1=P1Config(n_splits=2, n_repeats=2))
    return HsiPixelSource(cache), cache.catalog, make_folds(cache.catalog, "p1", config)


def test_end_to_end_run_directory(
    setup: tuple[HsiPixelSource, Catalog, list[Fold]], tmp_path: Path
) -> None:
    source, catalog, folds = setup
    run = RunWriter(tmp_path / "run")
    result = run_evaluation(
        CentroidModel, source, catalog, folds, run, base_seed=0, config={"model": "centroid"},
        save_instance_outputs=True, save_models=True, n_boot=50,
    )  # fmt: skip
    for name in (
        "splits.json",
        "environment.json",
        "config.json",
        "predictions.csv",
        "predictions_val.csv",
        "fold_metrics.csv",
        "metrics.json",
        "DONE",
    ):
        assert (run.path / name).is_file(), name
    assert is_done(run.path)
    predictions = pd.read_csv(run.path / "predictions.csv", dtype={"code": str})
    assert len(predictions) == 2 * len(catalog)  # 2 repeats, every patty once per repeat
    assert predictions.groupby("repeat")["code"].nunique().eq(len(catalog)).all()
    summary = json.loads((run.path / "metrics.json").read_text(encoding="utf-8"))
    assert summary["p1"]["n_repeats"] == 2
    assert summary["p1"]["mean"]["t1_balanced_accuracy"] > 0.8  # far above chance (0.25)
    assert summary["p1"]["ci95"]["t1_balanced_accuracy"][0] <= 1.0
    assert len(list((run.path / "instance_outputs").glob("*.npz"))) == 2 * len(catalog)
    assert len(list((run.path / "models").glob("*"))) == len(folds)
    # Two patties per cell leave nothing to hold out for inner validation in these folds.
    assert result.val_predictions.empty == all(not f.val for f in folds)
    with pytest.raises(FileExistsError):
        RunWriter(run.path)


def test_majority_model_is_at_chance(
    setup: tuple[HsiPixelSource, Catalog, list[Fold]], tmp_path: Path
) -> None:
    source, catalog, folds = setup
    result = run_evaluation(
        MajorityClassModel,
        source,
        catalog,
        folds,
        RunWriter(tmp_path / "run"),
        base_seed=0,
        n_boot=0,
    )
    assert result.summary["p1"]["mean"]["t1_balanced_accuracy"] == pytest.approx(0.25)
