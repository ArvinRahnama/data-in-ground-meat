"""PSNet model adapter, fold-fitted input state, prediction and checkpoint persistence."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from data_in_beef.config import PSNetConfig, from_mapping
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource
from data_in_beef.errors import ConfigError
from data_in_beef.models.base import FitReport, InstanceOutputs, PattyPredictions
from data_in_beef.models.psnet_net import PSNetNetwork
from data_in_beef.spectra.preprocess_torch import ChannelBuilder
from data_in_beef.splits import Fold

__all__ = ["PSNet", "SpectralNetwork", "describe_device", "resolve_device"]

FitFunction = Callable[["PSNet", Fold, InstanceSource, Catalog, int], FitReport]


def resolve_device(device: str) -> torch.device:
    """Choose CPU or CUDA, rejecting unavailable or unsupported CUDA precision."""
    if device not in ("auto", "cpu", "cuda"):
        raise ConfigError("device must be auto, cpu or cuda")
    selected = "cuda" if device == "auto" and torch.cuda.is_available() else device
    selected = "cpu" if selected == "auto" else selected
    if selected == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ConfigError("CUDA with bfloat16 support is required; use --device cpu otherwise")
    return torch.device(selected)


def describe_device() -> tuple[bool, str]:
    """Return whether PSNet can use CUDA, and a one-line description of the device."""
    if not torch.cuda.is_available():
        return False, f"CUDA not available (torch {torch.__version__}); use --device cpu"
    name = torch.cuda.get_device_name(0)
    if not torch.cuda.is_bf16_supported():
        return False, f"{name} lacks bfloat16 support; use --device cpu"
    return True, f"{name} (torch {torch.__version__})"


class SpectralNetwork(nn.Module):
    """Raw reflectance to PSNet outputs, retaining training-only standardisation buffers."""

    mean: Tensor
    scale: Tensor

    def __init__(self, config: PSNetConfig, mean: Tensor, scale: Tensor) -> None:
        super().__init__()
        p = config.preprocess
        self.builder = ChannelBuilder(mean.shape[-1], p.channels, p.sg_window, p.sg_polyorder)
        self.register_buffer("mean", mean.float())
        self.register_buffer("scale", scale.float())
        self.occlusion: tuple[int, int] | None = None
        self.network = PSNetNetwork(
            config.training.dropout,
            in_channels=len(p.channels),
            width_multiplier=config.training.width_multiplier,
            task=config.training.task,
        )

    def forward(self, spectra: Tensor) -> tuple[Tensor, Tensor]:
        """Map (batch, bands) reflectance to (batch, 4) logits and (batch, 3) % levels."""
        logits, levels = self.network(self.channels(spectra))
        return logits, levels

    def channels(self, spectra: Tensor) -> Tensor:
        """Build standardized channels, optionally with an inference occlusion."""
        # Preserve small derivative values; only the network runs under mixed precision.
        with torch.autocast(device_type=spectra.device.type, enabled=False):
            channels: Tensor = self.builder(spectra.float())
            channels = (channels - self.mean) / self.scale
            if self.occlusion is not None:
                channels[..., self.occlusion[0] : self.occlusion[1]] = 0
        return channels


class PSNet:
    """PattyModel adapter with a trainer injected by experiment orchestration.

    This keeps the import graph acyclic: training depends on models, while a
    restored model needs only inference. Checkpoints include source wavelengths,
    preprocessing statistics, configuration, trained weights and fold provenance.
    """

    def __init__(
        self, config: PSNetConfig, device: str = "auto", trainer: FitFunction | None = None
    ) -> None:
        self.config = config
        self.device = resolve_device(device)
        self.trainer = trainer
        self.module: SpectralNetwork | None = None
        self.wavelengths_nm = np.empty(0, dtype=np.float64)
        self.provenance: dict[str, Any] = {}
        self._outputs: dict[str, InstanceOutputs] = {}
        self._output_source: InstanceSource | None = None
        # The unchanged checkpoint this model was loaded from; cleared by any new fit.
        self.checkpoint: Path | None = None

    def initialise(
        self, source: InstanceSource, mean: NDArray[np.float32], scale: NDArray[np.float32]
    ) -> None:
        """Initialise with fitted (n_channels, bands) means and positive scales."""
        expected = (len(self.config.preprocess.channels), len(source.wavelengths_nm))
        if mean.shape != expected or scale.shape != expected or not np.all(scale > 0):
            raise ValueError(f"channel statistics must have shape {expected} and positive scales")
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("channel statistics must be finite")
        self.wavelengths_nm = source.wavelengths_nm.copy()
        self.checkpoint = None
        self.module = SpectralNetwork(
            self.config, torch.from_numpy(mean.copy()), torch.from_numpy(scale.copy())
        ).to(self.device)
        self._outputs.clear()
        self._output_source = None

    def fitted_module(self) -> SpectralNetwork:
        """Return the initialised network or fail before inference."""
        if self.module is None:
            raise RuntimeError("PSNet has not been fitted")
        return self.module

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        """Delegate optimisation to the explicitly supplied trainer."""
        if self.trainer is None:
            raise RuntimeError("PSNet fitting requires a trainer supplied by the experiment")
        return self.trainer(self, fold, source, catalog, seed)

    def raw_outputs(self, spectra: NDArray[np.float32]) -> tuple[NDArray[np.float32], ...]:
        """Predict all rows of (instances, bands) float32 raw reflectance in batches."""
        probabilities, levels, _ = self.raw_outputs_with_logits(spectra)
        return probabilities, levels

    def raw_outputs_with_logits(
        self, spectra: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Return probabilities (n,4), levels (n,3) and logits (n,4), all float32.

        Reflectance has shape (n, fitted bands). Levels are % w/w; logits are
        retained before softmax for the exact mean-logit aggregation ablation.
        """
        module = self.fitted_module()
        if spectra.ndim != 2 or spectra.shape[1] != len(self.wavelengths_nm):  # noqa: PLR2004
            raise ValueError("spectra must have shape (instances, fitted bands)")
        if len(spectra) == 0 or not np.isfinite(spectra).all():
            raise ValueError("prediction spectra must be non-empty and finite")
        module.eval()
        probabilities, levels, raw_logits = [], [], []
        with torch.inference_mode():
            for start in range(0, len(spectra), self.config.training.batch_size):
                batch = torch.from_numpy(spectra[start : start + self.config.training.batch_size])
                if self.device.type == "cuda":
                    batch = batch.pin_memory()
                batch = batch.to(self.device, non_blocking=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    logits, predicted = module(batch)
                probabilities.append(logits.float().softmax(dim=-1).cpu().numpy())
                levels.append(predicted.float().cpu().numpy())
                raw_logits.append(logits.float().cpu().numpy())
        return np.concatenate(probabilities), np.concatenate(levels), np.concatenate(raw_logits)

    def predict_arrays(self, arrays: Mapping[str, NDArray[np.float32]]) -> PattyPredictions:
        """Aggregate all supplied raw rows: mean probabilities, median per-protein levels."""
        codes = tuple(arrays)
        if not codes or any(len(a) == 0 for a in arrays.values()):
            raise ValueError("prediction requires non-empty patties")
        if self.config.training.representation == "patty_mean":
            arrays = {
                c: a.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
                for c, a in arrays.items()
            }
        counts = np.asarray([len(arrays[c]) for c in codes], dtype=np.int32)
        proba, levels = self.raw_outputs(np.concatenate(list(arrays.values())))
        offsets = np.concatenate(([0], np.cumsum(counts)))
        outputs = {
            c: InstanceOutputs(
                c, proba[offsets[i] : offsets[i + 1]], levels[offsets[i] : offsets[i + 1]]
            )
            for i, c in enumerate(codes)
        }
        self._outputs = outputs
        self._output_source = None
        return PattyPredictions(
            codes,
            np.stack([outputs[c].type_proba.mean(axis=0, dtype=np.float64) for c in codes]),
            np.stack([np.median(outputs[c].level_by_protein, axis=0) for c in codes]).astype(
                np.float64
            ),
            counts,
        )

    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions:
        """Predict all pixels, caching their outputs for the evaluation writer."""
        if source.name != self.config.source.kind or not np.array_equal(
            source.wavelengths_nm, self.wavelengths_nm
        ):
            raise ValueError(
                "prediction source does not match the fitted representation/wavelengths"
            )
        if len(set(codes)) != len(codes):
            raise ValueError("prediction patty codes must be unique")
        predictions = self.predict_arrays({c: source.instances(c) for c in codes})
        self._output_source = source
        return predictions

    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs:
        """Reuse the preceding prediction; do not infer test pixels twice."""
        if self._output_source is not source or code not in self._outputs:
            self.predict([code], source)
        return self._outputs[code]

    def save(self, path: Path) -> None:
        """Save a portable tensor checkpoint, including fold-fitted preprocessing state."""
        module = self.fitted_module()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": 1,
                "config": asdict(self.config),
                "wavelengths_nm": torch.from_numpy(self.wavelengths_nm),
                "state": {k: v.detach().cpu() for k, v in module.state_dict().items()},
                "provenance": json.loads(json.dumps(self.provenance)),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str = "auto") -> PSNet:
        """Restore for inference using the restricted tensor checkpoint loader."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["version"] != 1:
            raise ValueError("unsupported PSNet checkpoint version")
        config = from_mapping(PSNetConfig, saved["config"])
        model = cls(config, device)
        model.wavelengths_nm = saved["wavelengths_nm"].numpy()
        model.module = SpectralNetwork(config, saved["state"]["mean"], saved["state"]["scale"])
        model.module.load_state_dict(saved["state"])
        model.module.to(model.device).eval()
        model.provenance = saved["provenance"]
        model.checkpoint = path.resolve()
        return model
