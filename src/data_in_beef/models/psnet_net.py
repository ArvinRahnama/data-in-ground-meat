"""Length-agnostic PSNet encoder and protein/level heads (04 section 4)."""

from __future__ import annotations

from torch import Tensor, nn

from data_in_beef.domain import LEVEL_PROTEINS, LEVELS, PROTEINS

__all__ = ["PSNetNetwork", "SqueezeExcitation"]

_CHANNEL_COUNTS = (1, 2)
_MIN_BANDS = 8  # Three MaxPool(2) layers must leave at least one band.


class SqueezeExcitation(nn.Module):
    """Reweight channels using their global means and a reduction factor of eight."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        if reduction < 1 or channels < reduction:
            raise ValueError("channels must be at least reduction, and reduction must be positive")
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Scale floating-point features of shape (batch, channels, bands)."""
        weights: Tensor = self.gate(features.mean(dim=-1))
        return features * weights.unsqueeze(-1)


def _block(in_channels: int, out_channels: int, kernel: int) -> list[nn.Module]:
    return [
        nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2),
        nn.BatchNorm1d(out_channels),
        nn.GELU(),
    ]


class PSNetNetwork(nn.Module):
    """The fixed five-convolution PSNet with squeeze-excitation and two task heads.

    Parameters
    ----------
    dropout : float, default 0.3
        Probability of dropping a pooled feature before the 64-dimensional neck.
        Initialisation consumes torch randomness; seed explicitly before construction.
    in_channels : {1, 2}, default 2
        Two channels for the primary model, one for either A3 ablation.
    level_output : {"regression", "classes"}, default "regression"
        One continuous level per protein, or six level classes per protein (ADR-0018).
    """

    def __init__(
        self,
        dropout: float = 0.3,
        *,
        in_channels: int = 2,
        width_multiplier: float = 1.0,
        task: str = "multitask",
        level_output: str = "regression",
    ) -> None:
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if in_channels not in _CHANNEL_COUNTS:
            raise ValueError("in_channels must be 1 or 2")
        self.in_channels = in_channels
        if width_multiplier not in (0.5, 1.0, 2.0) or task not in ("multitask", "type", "level"):
            raise ValueError("unsupported width or task")
        if level_output not in ("regression", "classes"):
            raise ValueError("level_output must be 'regression' or 'classes'")
        self.level_classes = len(LEVELS) if level_output == "classes" else None
        c1, c2, c3 = (int(c * width_multiplier) for c in (32, 64, 128))
        self.stem = nn.Sequential(*_block(in_channels, c1, 7))
        self.b1 = nn.Sequential(*_block(c1, c1, 5), nn.MaxPool1d(2))
        self.b2 = nn.Sequential(*_block(c1, c2, 5), nn.MaxPool1d(2))
        self.b3 = nn.Sequential(*_block(c2, c3, 3), SqueezeExcitation(c3), nn.MaxPool1d(2))
        self.b4 = nn.Sequential(*_block(c3, c3, 3), SqueezeExcitation(c3))
        self.neck = nn.Sequential(nn.Dropout(dropout), nn.Linear(c3, 64), nn.GELU())
        self.type_head = nn.Linear(64, len(PROTEINS)) if task != "level" else None
        n_levels = len(LEVEL_PROTEINS) * (self.level_classes or 1)
        self.level_head = nn.Linear(64, n_levels) if task != "type" else None

    def forward(self, channels: Tensor) -> tuple[Tensor, Tensor]:
        """Return type logits and protein-specific levels or level-class logits.

        Parameters
        ----------
        channels : (batch, in_channels, bands) floating-point tensor
            Fold-standardised SNV and/or SG1 channels; at least eight bands.

        Returns
        -------
        type_logits : (batch, 4) floating-point tensor
            Logits in the order C, PP, SP, CP.
        levels : (batch, 3) or (batch, 3, 6) floating-point tensor
            Regression: PP, SP, CP levels in percent w/w; clipping belongs to patty
            decisions. Classes: logits of the levels 1-6 % for PP, SP, CP.
        """
        return self.heads(self.encode(channels))

    def encode(self, channels: Tensor) -> Tensor:
        """Return 64-dimensional embeddings for standardized spectral channels."""
        if channels.ndim != 3 or channels.shape[1] != self.in_channels:  # noqa: PLR2004 - B,C,L
            raise ValueError(f"PSNet expects (batch, {self.in_channels}, bands) input")
        if channels.shape[0] == 0 or channels.shape[2] < _MIN_BANDS:
            raise ValueError("PSNet needs a non-empty batch and at least eight bands")
        features: Tensor = self.b4(self.b3(self.b2(self.b1(self.stem(channels)))))
        embedding: Tensor = self.neck(features.mean(dim=-1))
        return embedding

    def heads(self, embedding: Tensor) -> tuple[Tensor, Tensor]:
        """Apply the configured task heads to pooled or individual embeddings."""
        logits = (
            self.type_head(embedding)
            if self.type_head is not None
            else embedding.new_zeros((len(embedding), 4))
        )
        levels = (
            self.level_head(embedding)
            if self.level_head is not None
            else embedding.new_zeros((len(embedding), 3))
        )
        if self.level_classes is not None:
            levels = levels.reshape(len(embedding), len(LEVEL_PROTEINS), self.level_classes)
        return logits, levels
