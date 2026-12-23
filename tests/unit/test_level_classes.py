"""PSNet-19 (ADR-0018): level-class loss, network head, patty decisions, metrics, diagrams."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from data_in_beef.config import TrainingConfig
from data_in_beef.domain import ALL_CELLS
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.figures import run_figures
from data_in_beef.evaluation.learning_curves import learning_curve_figures
from data_in_beef.evaluation.metrics import (
    compute_metrics,
    headline_metrics,
    predicted_cells,
    t4_metrics,
)
from data_in_beef.models.base import LEVEL_PROBA_COLUMNS, PattyPredictions
from data_in_beef.models.psnet_net import PSNetNetwork
from data_in_beef.training.losses import (
    level_class_loss,
    level_distance_loss,
    loss_terms,
    multitask_loss,
)
from data_in_beef.utils.seeding import seed_everything


def test_type_plus_level_loss_is_the_cell_log_likelihood():
    generator = torch.Generator().manual_seed(3)
    type_logits = torch.randn(4, 4, generator=generator)
    level_logits = torch.randn(4, 3, 6, generator=generator)
    protein = torch.tensor([0, 1, 2, 3])
    level = torch.tensor([0.0, 1.0, 4.0, 6.0])
    config = TrainingConfig(level_output="classes", level_loss_weight=1.0, label_smoothing=0.0)
    terms = loss_terms(type_logits, level_logits, protein, level, config)
    p_type, p_level = type_logits.softmax(-1), level_logits.softmax(-1)
    cells = [
        p_type[0, 0],
        *(p_type[i, i] * p_level[i, i - 1, int(level[i]) - 1] for i in (1, 2, 3)),
    ]
    expected = -sum(math.log(float(p)) for p in cells) / 4
    assert float(terms.total) == pytest.approx(expected, rel=1e-6)
    assert float(terms.total) == pytest.approx(float(terms.type + terms.level), rel=1e-6)


def test_level_loss_supervises_only_the_true_protein():
    logits = torch.zeros(3, 3, 6, requires_grad=True)
    loss = level_class_loss(logits, torch.tensor([0, 1, 3]), torch.tensor([0.0, 2.0, 5.0]))
    assert float(loss.detach()) == pytest.approx(2 * math.log(6) / 3)
    loss.backward()
    supervised = logits.grad.abs().sum(dim=2) > 0
    assert supervised.tolist() == [[False] * 3, [True, False, False], [False, False, True]]


def test_level_loss_of_controls_only_is_zero_and_differentiable():
    logits = torch.randn(2, 3, 6, generator=torch.Generator().manual_seed(1), requires_grad=True)
    loss = level_class_loss(logits, torch.tensor([0, 0]), torch.tensor([0.0, 0.0]))
    loss.backward()
    assert float(loss.detach()) == 0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize(("protein", "level"), [(1, 0.0), (1, 7.0), (0, 2.0)])
def test_level_loss_rejects_levels_outside_the_classes(protein, level):
    with pytest.raises(ValueError, match="1-6"):
        level_class_loss(torch.zeros(1, 3, 6), torch.tensor([protein]), torch.tensor([level]))


def _confident(level: int) -> torch.Tensor:
    logits = torch.zeros(1, 3, 6)
    logits[0, 0, level - 1] = 60.0
    return logits


def test_distance_loss_grows_with_the_size_of_the_mistake():
    protein, true = torch.tensor([1]), torch.tensor([3.0])
    costs = [float(level_distance_loss(_confident(k), protein, true)) for k in range(1, 7)]
    assert costs == pytest.approx([2, 1, 0, 1, 2, 3], abs=1e-5)


def test_distance_loss_ignores_controls_and_other_proteins():
    logits = torch.randn(2, 3, 6, generator=torch.Generator().manual_seed(4), requires_grad=True)
    loss = level_distance_loss(logits, torch.tensor([0, 2]), torch.tensor([0.0, 4.0]))
    loss.backward()
    supervised = logits.grad.abs().sum(dim=2) > 0
    assert supervised.tolist() == [[False] * 3, [False, True, False]]
    p = logits[1, 1].softmax(-1).detach().numpy()
    expected = np.square(np.cumsum(p) - (np.arange(1, 7) >= 4)).sum() / 2
    assert float(loss.detach()) == pytest.approx(expected, rel=1e-5)


def test_distance_weight_adds_to_the_level_loss_and_zero_changes_nothing():
    generator = torch.Generator().manual_seed(6)
    logits = torch.randn(4, 4, generator=generator), torch.randn(4, 3, 6, generator=generator)
    truth = torch.arange(4), torch.tensor([0.0, 1.0, 4.0, 6.0])
    plain, weighted = (
        loss_terms(*logits, *truth, TrainingConfig(level_output="classes", level_distance_weight=w))
        for w in (0.0, 4.0)
    )
    extra = 4 * float(level_distance_loss(logits[1], *truth))
    assert float(plain.level) == float(level_class_loss(logits[1], *truth, label_smoothing=0.05))
    assert float(weighted.level) == pytest.approx(float(plain.level) + extra, rel=1e-6)
    with pytest.raises(ConfigError, match="level_distance_weight"):
        TrainingConfig(level_distance_weight=1.0)


def test_regression_terms_equal_the_primary_objective():
    generator = torch.Generator().manual_seed(5)
    logits, levels = torch.randn(4, 4, generator=generator), torch.randn(4, 3, generator=generator)
    protein, level = torch.arange(4), torch.tensor([0.0, 2.0, 4.0, 6.0])
    terms = loss_terms(logits, levels, protein, level, TrainingConfig())
    assert float(terms.total) == float(multitask_loss(logits, levels, protein, level))
    assert math.isnan(
        float(loss_terms(logits, levels, protein, level, TrainingConfig(task="type")).level)
    )


@pytest.mark.parametrize("bands", [224, 125])
def test_class_head_shape_and_parameter_budget(bands):
    seed_everything(2)
    model = PSNetNetwork(level_output="classes").eval()
    with torch.no_grad():
        logits, levels = model(torch.zeros(5, 2, bands))
    assert logits.shape == (5, 4)
    assert levels.shape == (5, 3, 6)
    # 64 x 18 + 18 weights replace the 64 x 3 + 3 of the regression head.
    assert sum(p.numel() for p in model.parameters()) == 107_879 + 975
    with pytest.raises(ValueError, match="level_output"):
        PSNetNetwork(level_output="ordinal")


def test_classes_need_both_heads():
    with pytest.raises(ConfigError, match="multitask"):
        TrainingConfig(level_output="classes", task="level")


def _predictions() -> PattyPredictions:
    type_proba = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
    level_proba = np.full((3, 3, 6), 0.1)
    for patty, classes in enumerate([(1, 1, 1), (3, 5, 2), (6, 1, 4)]):
        for protein, level in enumerate(classes):
            level_proba[patty, protein, level - 1] = 0.5
    levels = level_proba.argmax(axis=2) + 1.0
    return PattyPredictions(
        ("10101", "20301", "40501"),
        type_proba,
        levels,
        np.ones(3, dtype=np.int32),
        level_proba=level_proba,
    )


def test_decisions_name_the_cell_and_keep_all_level_probabilities():
    predictions = _predictions()
    table = predictions.decisions()
    assert table.pred_cell.tolist() == ["C-0", "PP-3", "CP-4"]
    assert table.pred_level.tolist() == [0.0, 3.0, 4.0]
    assert table.pred_compliance.tolist() == ["C", "<=3%", ">3%"]
    assert len(LEVEL_PROBA_COLUMNS) == 18
    assert table.plvl_PP_3[1] == table.plvl_CP_4[2] == 0.5
    merged = PattyPredictions.concat([predictions, predictions])
    assert merged.level_proba.shape == (6, 3, 6)


def test_level_probabilities_are_validated():
    bad = _predictions().level_proba * 2
    with pytest.raises(ValueError, match="distribution"):
        PattyPredictions(
            ("1", "2", "3"),
            np.full((3, 4), 0.25),
            np.ones((3, 3)),
            np.ones(3, dtype=np.int32),
            level_proba=bad,
        )


def _table() -> pd.DataFrame:
    truth = pd.DataFrame(
        {
            "protocol": "p1",
            "repeat": 0,
            "fold": 0,
            "code": ["10101", "20301", "40501"],
            "cell": ["C-0", "PP-3", "CP-5"],
            "day": "d",
            "true_type": ["C", "PP", "CP"],
            "true_level": [0, 3, 5],
            "true_compliance": ["C", "<=3%", ">3%"],
        }
    )
    return pd.concat([truth, _predictions().decisions().drop(columns="code")], axis=1)


def test_cell_metrics_need_type_and_level():
    table = _table()
    metrics = t4_metrics(table)
    assert predicted_cells(table) == ["C-0", "PP-3", "CP-4"]
    # Every type is right, but CP-5 is read as CP-4.
    assert metrics["t4_accuracy"] == pytest.approx(2 / 3)
    assert metrics["t4_balanced_accuracy"] == pytest.approx(2 / 3)
    assert metrics["t4_level_accuracy"] == pytest.approx(1 / 2)
    assert metrics["t4_level_within_1"] == 1
    assert metrics["t4_se_PP-3"] == 1
    assert metrics["t4_se_CP-5"] == 0
    assert math.isnan(metrics["t4_se_SP-1"])
    assert metrics["t4_log_loss"] == pytest.approx(
        -np.mean(np.log([0.7, 0.7 * 0.5, 0.7 * 0.1])), rel=1e-6
    )
    assert compute_metrics(table)["t4_accuracy"] == metrics["t4_accuracy"]
    assert headline_metrics(table)["t4_balanced_accuracy"] == metrics["t4_balanced_accuracy"]


def test_level_accuracy_ignores_typing_errors():
    table = _table()
    table.loc[1, "pred_type"], table.loc[1, "pred_level"] = "SP", table.loc[1, "lvl_SP"]
    metrics = t4_metrics(table)
    assert metrics["t4_accuracy"] == pytest.approx(1 / 3)
    assert metrics["t4_level_accuracy_PP"] == 1


def _log(n_folds: int) -> pd.DataFrame:
    rows = []
    for fold in range(n_folds):
        for epoch in range(1, 6 + fold % 3):
            part = 1 / epoch
            rows.append(
                {
                    "epoch": epoch,
                    "train_loss": 2 * part,
                    "train_type_loss": part,
                    "train_level_loss": part,
                    "val_loss": 2.2 * part,
                    "val_type_loss": 1.1 * part,
                    "val_level_loss": 1.1 * part,
                    "val_type_accuracy": 1 - part,
                    "val_level_accuracy": 0.8 - 0.5 * part,
                    "val_cell_accuracy": 0.7 - 0.5 * part,
                    "protocol": "p1",
                    "repeat": 0,
                    "fold": fold,
                }
            )
    return pd.DataFrame(rows)


def test_run_figures_export_loss_validation_and_cell_confusion(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _table().to_csv(run / "predictions.csv", index=False)
    _log(5).to_csv(run / "training_log.csv", index=False)
    written = run_figures(run, tmp_path / "out")
    assert {p.name for p in written} == {
        "confusion_type.png",
        "confusion_compliance.png",
        "levels.png",
        "cells.png",
        "confusion_cells.png",
        "confusion_levels.png",
        "loss.png",
        "validation.png",
        "loss_per_fit.png",
    }
    assert all(p.stat().st_size > 1000 for p in written)


def test_grid_is_skipped_for_many_fits_and_single_fits_are_accepted(tmp_path):
    many = {p.name for p in learning_curve_figures(_log(26), "many", tmp_path / "many")}
    assert many == {"loss.png", "validation.png"}
    single = _log(1).drop(columns=["protocol", "repeat", "fold"])
    assert len(learning_curve_figures(single, "single", tmp_path / "single")) == 3


def test_cell_labels_cover_the_nineteen_classes():
    assert len(ALL_CELLS) == 19
