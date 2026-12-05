from __future__ import annotations

import math

import pytest
import torch

from data_in_beef.training.losses import level_targets, masked_huber_loss, multitask_loss


def test_targets_and_masks_follow_protein_order():
    target, mask = level_targets(torch.arange(4), torch.tensor([0.0, 2.0, 4.0, 6.0]))
    torch.testing.assert_close(
        target, torch.tensor([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 6]]).float()
    )
    assert torch.equal(mask, torch.tensor([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]).bool())


def test_batch_mask_normalisation_and_gradients():
    protein = torch.tensor([0, 1])
    level = torch.tensor([0.0, 3.0])
    predicted = torch.tensor([[1.0, 2.0, 0.0], [1.0, 99.0, -99.0]], requires_grad=True)
    logits = torch.zeros(2, 4, requires_grad=True)
    loss = multitask_loss(logits, predicted, protein, level)
    # Four supervised entries: Huber errors 0.5, 1.5, 0, 1.5.
    assert float(loss.detach()) == pytest.approx(math.log(4) + 0.5 * 3.5 / 4)
    loss.backward()
    torch.testing.assert_close(predicted.grad, torch.tensor([[0.125, 0.125, 0], [-0.125, 0, 0]]))
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_control_targets_remain_zero():
    target, mask = level_targets(torch.tensor([0]), torch.tensor([5.0]))
    assert torch.equal(target, torch.zeros(1, 3))
    assert mask.all()


def test_unsupervised_outputs_cannot_change_regression():
    target, mask = level_targets(torch.tensor([2]), torch.tensor([4.0]))
    predicted = torch.tensor([[float("nan"), 4.0, float("inf")]], requires_grad=True)
    loss = masked_huber_loss(predicted, target, mask)
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(predicted.grad, torch.zeros(1, 3))


@pytest.mark.parametrize(
    ("protein", "level"),
    [
        (torch.tensor([], dtype=torch.long), torch.tensor([])),
        (torch.tensor([[0]]), torch.tensor([0.0])),
        (torch.tensor([0.0]), torch.tensor([0.0])),
        (torch.tensor([0]), torch.tensor([0])),
    ],
)
def test_reject_malformed_targets(protein, level):
    with pytest.raises(ValueError, match="protein"):
        level_targets(protein, level)


def test_reject_malformed_masks_and_predictions():
    target = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="shape"):
        masked_huber_loss(torch.zeros(2, 4), target, target.bool())
    with pytest.raises(ValueError, match="match"):
        masked_huber_loss(target, torch.zeros(1, 3), target.bool())
    with pytest.raises(ValueError, match="mask"):
        masked_huber_loss(target, target, target.bool())
    with pytest.raises(ValueError, match="mask"):
        masked_huber_loss(target, target, torch.ones_like(target))


@pytest.mark.parametrize(
    "settings",
    [{"label_smoothing": -0.1}, {"level_loss_weight": -1}, {"huber_delta": 0}],
)
def test_reject_invalid_objective_settings(settings):
    with pytest.raises(ValueError, match="invalid"):
        multitask_loss(
            torch.zeros(1, 4), torch.zeros(1, 3), torch.tensor([0]), torch.tensor([0.0]), **settings
        )


def test_reject_wrong_logit_shape():
    with pytest.raises(ValueError, match="logits"):
        multitask_loss(torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([0]), torch.tensor([0.0]))
