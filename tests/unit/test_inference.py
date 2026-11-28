from __future__ import annotations

import numpy as np
import pytest

from data_in_beef.inference import aggregate, aggregate_outputs
from data_in_beef.models.base import InstanceOutputs, PattyPredictions


def test_mean_aggregation_and_median_levels() -> None:
    proba = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.4, 0.4, 0.1, 0.1]])
    levels = np.array([[1.0, 2.0, 3.0], [5.0, 2.5, 0.0], [3.0, 9.0, 1.0]])
    patty, level = aggregate(proba, levels, "mean")
    np.testing.assert_allclose(patty, [0.4, 0.4, 0.1, 0.1])
    np.testing.assert_allclose(level, [3.0, 2.5, 1.0])


def test_vote_and_logit_aggregation() -> None:
    proba = np.array([[0.6, 0.4, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    vote, _ = aggregate(proba, np.zeros((3, 3)), "vote")
    np.testing.assert_allclose(vote, [2 / 3, 1 / 3, 0, 0])
    logit, _ = aggregate(proba, np.zeros((3, 3)), "logit")
    assert logit.argmax() == 1
    assert logit.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unknown aggregation"):
        aggregate(proba, np.zeros((3, 3)), "max")  # type: ignore[arg-type]


def test_decisions_read_the_level_of_the_predicted_protein() -> None:
    predictions = PattyPredictions(
        codes=("a", "b", "c"),
        type_proba=np.array(
            [[0.1, 0.1, 0.7, 0.1], [0.9, 0.05, 0.03, 0.02], [0.1, 0.8, 0.05, 0.05]]
        ),
        level_by_protein=np.array([[1.0, 4.0, 2.0], [3.0, 3.0, 3.0], [9.0, 0.0, 0.0]]),
        n_instances=np.array([10, 10, 10], dtype=np.int32),
    )
    table = predictions.decisions()
    assert list(table["pred_type"]) == ["SP", "C", "PP"]
    assert list(table["pred_level"]) == [4.0, 0.0, 6.0]  # SP level; control -> 0; clipped to 6
    assert list(table["pred_compliance"]) == [">3%", "C", ">3%"]


def test_predictions_validate_their_shapes() -> None:
    with pytest.raises(ValueError, match="type_proba"):
        PattyPredictions(("a",), np.ones((1, 3)) / 3, np.zeros((1, 3)), np.ones(1, dtype=np.int32))
    with pytest.raises(ValueError, match="distributions"):
        PattyPredictions(("a",), np.ones((1, 4)), np.zeros((1, 3)), np.ones(1, dtype=np.int32))


def test_aggregate_outputs_and_concat() -> None:
    outputs = [
        InstanceOutputs(
            "a", np.full((4, 4), 0.25, dtype=np.float32), np.ones((4, 3), dtype=np.float32)
        ),
        InstanceOutputs(
            "b", np.eye(4, dtype=np.float32)[[1, 1]], np.zeros((2, 3), dtype=np.float32)
        ),
    ]
    predictions = aggregate_outputs(outputs)
    assert predictions.codes == ("a", "b")
    assert list(predictions.n_instances) == [4, 2]
    both = PattyPredictions.concat([predictions, predictions])
    assert both.type_proba.shape == (4, 4)
