"""Gated attention over PSNet embeddings with portable bag-level inference."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from data_in_beef.models.base import PattyPredictions
from data_in_beef.models.psnet import PSNet, SpectralNetwork


class GatedAttention(nn.Module):
    """Normalize gated 32-dimensional attention scores over 64-dimensional embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.v = nn.Linear(64, 32, bias=False)
        self.u = nn.Linear(64, 32, bias=False)
        self.w = nn.Linear(32, 1, bias=False)

    def forward(self, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        """Return pooled (bags,64) embeddings and normalized (bags,instances) weights."""
        scores: Tensor = self.w(torch.tanh(self.v(embeddings)) * torch.sigmoid(self.u(embeddings)))
        weights = scores.squeeze(-1).float().softmax(dim=-1)
        return (weights.unsqueeze(-1) * embeddings.float()).sum(dim=1), weights


class AttentionNetwork(nn.Module):
    """A pretrained spectral encoder, gated pooling, and the original task heads."""

    def __init__(self, spectral: SpectralNetwork) -> None:
        super().__init__()
        self.spectral = spectral
        self.attention = GatedAttention()

    def forward(self, bags: Tensor) -> tuple[Tensor, Tensor]:
        """Predict equal-sized bags of shape (bags, instances, bands)."""
        count, size, bands = bags.shape
        embedding = self.spectral.network.encode(self.spectral.channels(bags.reshape(-1, bands)))
        pooled, _ = self.attention(embedding.reshape(count, size, 64))
        return self.spectral.network.heads(pooled)


class PSNetMIL(PSNet):
    """Attention-pooled first ensemble member; each test patty is one full bag."""

    def __init__(self, base: PSNet) -> None:
        super().__init__(base.config, str(base.device))
        self.module = base.fitted_module()
        self.wavelengths_nm = base.wavelengths_nm.copy()
        self.provenance = dict(base.provenance)
        self.bag_module = AttentionNetwork(self.module).to(self.device)
        self.attention_weights: dict[str, NDArray[np.float32]] = {}

    def predict_arrays(self, arrays: Mapping[str, NDArray[np.float32]]) -> PattyPredictions:
        """Pool all supplied instances once per patty, preserving attention weights."""
        probabilities, levels = [], []
        self.bag_module.eval()
        self.attention_weights = {}
        if not arrays or any(len(a) == 0 for a in arrays.values()):
            raise ValueError("attention inference requires non-empty patties")
        with torch.inference_mode():
            for code, raw in arrays.items():
                embeddings = []
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    for start in range(0, len(raw), self.config.training.batch_size):
                        batch = torch.from_numpy(
                            raw[start : start + self.config.training.batch_size]
                        ).to(self.device)
                        embeddings.append(
                            self.fitted_module().network.encode(
                                self.fitted_module().channels(batch)
                            )
                        )
                    pooled, weights = self.bag_module.attention(torch.cat(embeddings).unsqueeze(0))
                    logits, predicted = self.fitted_module().network.heads(pooled)
                probabilities.append(logits.float().softmax(dim=-1).cpu().numpy()[0])
                levels.append(predicted.float().cpu().numpy()[0])
                self.attention_weights[code] = weights[0].cpu().numpy()
        return PattyPredictions(
            tuple(arrays),
            np.asarray(probabilities, dtype=np.float64),
            np.asarray(levels, dtype=np.float64),
            np.asarray([len(a) for a in arrays.values()], dtype=np.int32),
        )

    def save(self, path: Path) -> None:
        """Save the spectral checkpoint and restricted attention tensor state."""
        super().save(path)
        torch.save(
            {k: v.detach().cpu() for k, v in self.bag_module.attention.state_dict().items()},
            path.with_suffix(".attention.pt"),
        )

    @classmethod
    def load(cls, path: Path, device: str = "auto") -> PSNetMIL:
        """Restore attention and its pretrained encoder for full-patty inference."""
        model = cls(PSNet.load(path, device))
        model.bag_module.attention.load_state_dict(
            torch.load(path.with_suffix(".attention.pt"), map_location="cpu", weights_only=True)
        )
        model.bag_module.eval()
        return model
