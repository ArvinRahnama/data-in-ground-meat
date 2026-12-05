from __future__ import annotations

import io

import pytest
import torch

from data_in_beef.models.psnet_net import PSNetNetwork, SqueezeExcitation
from data_in_beef.training.losses import multitask_loss
from data_in_beef.utils.seeding import seed_everything


@pytest.fixture(autouse=True)
def _single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("bands", [224, 125])
def test_shapes_parameter_budget_and_checkpoint(bands):
    seed_everything(17)
    model = PSNetNetwork().eval()
    generator = torch.Generator().manual_seed(7)
    channels = torch.randn(4, 2, bands, generator=generator)
    with torch.no_grad():
        logits, levels = model(channels)
    assert logits.shape == (4, 4)
    assert levels.shape == (4, 3)
    assert 80_000 <= sum(p.numel() for p in model.parameters()) <= 150_000
    assert torch.isfinite(logits).all()
    assert torch.isfinite(levels).all()

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = PSNetNetwork().eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        restored_logits, restored_levels = restored(channels)
    torch.testing.assert_close(restored_logits, logits, rtol=0, atol=0)
    torch.testing.assert_close(restored_levels, levels, rtol=0, atol=0)


def test_single_batch_overfit():
    # Disable the two deliberate regularisers to make a near-zero loss attainable.
    seed_everything(23)
    model = PSNetNetwork(dropout=0)
    generator = torch.Generator().manual_seed(19)
    channels = torch.randn(4, 2, 32, generator=generator).repeat_interleave(2, dim=0)
    protein = torch.arange(4).repeat_interleave(2)
    levels = protein.float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
    first = None
    for _ in range(120):
        optimizer.zero_grad()
        logits, predicted = model(channels)
        loss = multitask_loss(logits, predicted, protein, levels, label_smoothing=0)
        if first is None:
            first = float(loss.detach())
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < 0.02
    assert float(loss.detach()) < first / 50
    assert torch.equal(logits.argmax(dim=1), protein)


@pytest.mark.parametrize("shape", [(2, 224), (2, 1, 224), (0, 2, 224), (2, 2, 7)])
def test_reject_invalid_inputs(shape):
    seed_everything(1)
    with pytest.raises(ValueError, match="PSNet"):
        PSNetNetwork()(torch.zeros(shape))


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("nan")])
def test_reject_invalid_dropout(dropout):
    with pytest.raises(ValueError, match="dropout"):
        PSNetNetwork(dropout=dropout)


def test_reject_invalid_reduction():
    with pytest.raises(ValueError, match="channels"):
        SqueezeExcitation(4, reduction=8)


def test_single_channel_changes_only_stem_parameter_count():
    model = PSNetNetwork(in_channels=1)
    assert sum(p.numel() for p in model.parameters()) == 107655
    assert sum(p.numel() for p in PSNetNetwork().parameters()) == 107879
    with pytest.raises(ValueError, match="in_channels"):
        PSNetNetwork(in_channels=3)
