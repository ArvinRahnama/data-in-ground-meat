from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from data_in_beef.evaluation.metrics import (
    classification_summary,
    comparability_metrics,
    compute_metrics,
    confusion,
    headline_metrics,
    regression_summary,
    t0_metrics,
    t2_metrics,
    t3_metrics,
)
from data_in_beef.evaluation.statistics import (
    cluster_bootstrap,
    corrected_resampled_ttest,
    holm,
    mcnemar_exact,
    summarize_predictions,
    wilson_interval,
)


def _table() -> pd.DataFrame:
    """Six patties with known outcomes."""
    rows = [
        # code, true_type, true_level, pred_type, pred_level, lvl_PP, lvl_SP, lvl_CP
        ("10101", "C", 0, "C", 0.0, 0.2, 0.1, 0.3),
        ("10102", "C", 0, "CP", 1.2, 0.0, 0.0, 1.2),
        ("20101", "PP", 1, "C", 0.0, 0.8, 0.0, 0.0),
        ("20401", "PP", 4, "PP", 4.2, 4.2, 0.0, 0.0),
        ("30301", "SP", 3, "SP", 3.6, 0.0, 3.6, 0.0),
        ("40601", "CP", 6, "SP", 5.0, 0.0, 5.0, 6.1),
    ]
    table = pd.DataFrame(
        rows,
        columns=[
            "code",
            "true_type",
            "true_level",
            "pred_type",
            "pred_level",
            "lvl_PP",
            "lvl_SP",
            "lvl_CP",
        ],
    )
    table["cell"] = [
        f"{t}-{lv}" for t, lv in zip(table["true_type"], table["true_level"], strict=True)
    ]
    table["true_compliance"] = ["C", "C", "<=3%", ">3%", "<=3%", ">3%"]
    table["pred_compliance"] = ["C", "<=3%", "C", ">3%", ">3%", ">3%"]
    proba = {
        "C": [0.7, 0.1, 0.1, 0.1],
        "PP": [0.1, 0.7, 0.1, 0.1],
        "SP": [0.1, 0.1, 0.7, 0.1],
        "CP": [0.1, 0.1, 0.1, 0.7],
    }
    for j, label in enumerate(("C", "PP", "SP", "CP")):
        table[f"p_{label}"] = [proba[p][j] for p in table["pred_type"]]
    table["protocol"] = "p1"
    table["repeat"] = 0
    return table


def test_confusion_matrix() -> None:
    table = _table()
    matrix = confusion(table["true_type"], table["pred_type"], ("C", "PP", "SP", "CP"))
    expected = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]])
    np.testing.assert_array_equal(matrix, expected)


def test_t1_summary_matches_hand_computation() -> None:
    table = _table()
    m = classification_summary(
        table["true_type"], table["pred_type"], ("C", "PP", "SP", "CP"), "t1"
    )
    assert m["t1_accuracy"] == pytest.approx(3 / 6)
    assert m["t1_balanced_accuracy"] == pytest.approx((0.5 + 0.5 + 1.0 + 0.0) / 4)
    assert m["t1_se_C"] == pytest.approx(0.5)
    assert m["t1_sp_C"] == pytest.approx(3 / 4)  # one PP patty predicted C
    assert m["t1_sp_SP"] == pytest.approx(4 / 5)
    assert m["t1_se_CP"] == pytest.approx(0.0)


def test_t0_detection() -> None:
    m = t0_metrics(_table())
    assert m["t0_sensitivity"] == pytest.approx(3 / 4)
    assert m["t0_specificity"] == pytest.approx(1 / 2)
    assert m["t0_sensitivity_1"] == pytest.approx(0.0)
    assert m["t0_sensitivity_4"] == pytest.approx(1.0)
    assert math.isnan(m["t0_sensitivity_2"])


def test_regression_summary() -> None:
    m = regression_summary(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]), "x")
    assert m["x_rmse"] == pytest.approx(math.sqrt(4 / 3))
    assert m["x_mae"] == pytest.approx(2 / 3)
    assert m["x_bias"] == pytest.approx(2 / 3)
    assert m["x_r2"] == pytest.approx(1 - 4 / 2)
    assert m["x_rpd"] == pytest.approx(1.0 / math.sqrt(4 / 3))


def test_t2_end_to_end_and_conditional() -> None:
    m = t2_metrics(_table())
    errors = np.array([0.0 - 1, 4.2 - 4, 3.6 - 3, 5.0 - 6])
    assert m["t2_rmse"] == pytest.approx(float(np.sqrt(np.mean(errors**2))))
    conditional = np.array([4.2 - 4, 3.6 - 3])
    assert m["t2_cond_rmse"] == pytest.approx(float(np.sqrt(np.mean(conditional**2))))
    assert m["t2_PP_n"] == 2


def test_t3_and_false_accusations() -> None:
    m = t3_metrics(_table())
    assert m["t3_accuracy"] == pytest.approx(3 / 6)
    assert m["t3_sensitivity_illegal"] == pytest.approx(1.0)
    # Legal patties: 10101, 10102, 20101, 30301 -> one (30301) flagged illegal.
    assert m["t3_false_accusation_rate"] == pytest.approx(1 / 4)


def test_comparability_metrics() -> None:
    m = comparability_metrics(_table())
    assert m["within_compliance_PP"] == pytest.approx(1.0)  # 0.8 <= 3.5 legal, 4.2 illegal
    assert m["within_compliance_SP"] == pytest.approx(0.0)  # 3.6 > 3.5 but level 3 is legal
    assert m["within_compliance_CP"] == pytest.approx(1.0)
    assert m["per_protein_t3_PP"] == pytest.approx(2 / 4)
    assert m["joint_accuracy"] == pytest.approx(2 / 6)


def test_compute_and_headline_metrics_agree() -> None:
    table = _table()
    full, head = compute_metrics(table), headline_metrics(table)
    for name, value in head.items():
        assert value == pytest.approx(full[name], nan_ok=True)
    assert full["cell_acc_C-0"] == pytest.approx(0.5)


def test_corrected_ttest_worked_example() -> None:
    d = [0.02, 0.03, 0.01, 0.04, 0.02]
    result = corrected_resampled_ttest(d, n_train=192, n_test=48)
    expected_t = np.mean(d) / np.sqrt((1 / 5 + 48 / 192) * np.var(d, ddof=1))
    assert result["t"] == pytest.approx(expected_t)
    assert result["df"] == 4
    assert 0 < result["p_greater"] < 0.05
    with pytest.raises(ValueError, match="two folds"):
        corrected_resampled_ttest([0.1], 10, 5)


def test_mcnemar_holm_and_wilson() -> None:
    a = [True] * 10 + [False] * 0
    b = [False] * 10
    assert mcnemar_exact(a, b)["p_value"] == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(a, a)["p_value"] == 1.0
    adjusted = holm({"h1": 0.01, "h2": 0.04, "h3": 0.03})
    assert adjusted == pytest.approx({"h1": 0.03, "h3": 0.06, "h2": 0.06})
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)


def test_cluster_bootstrap_brackets_the_estimate() -> None:
    table = pd.concat([_table()] * 3, ignore_index=True)
    ci = cluster_bootstrap(table, n_boot=200, seed=1)
    low, high = ci["t1_accuracy"]
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_summarize_predictions_per_repeat() -> None:
    first = _table()
    second = _table().assign(repeat=1, pred_type=lambda t: t["true_type"])
    summary = summarize_predictions(pd.concat([first, second]), n_boot=0)
    assert summary["p1"]["n_repeats"] == 2
    assert summary["p1"]["mean"]["t1_accuracy"] == pytest.approx((0.5 + 1.0) / 2)


def test_log_loss_uses_the_class_order_of_the_probability_columns() -> None:
    table = _table()
    expected = -np.mean(np.log([0.7, 0.1, 0.1, 0.7, 0.7, 0.1]))
    assert compute_metrics(table)["t1_log_loss"] == pytest.approx(expected)
