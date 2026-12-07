"""Seed ensembles and fixed binned inference for the predeclared ladder."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.config import PSNetConfig
from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource
from data_in_beef.models.base import FitReport, InstanceOutputs, PattyPredictions
from data_in_beef.models.psnet import FitFunction, PSNet
from data_in_beef.models.psnet_mil import PSNetMIL
from data_in_beef.splits import Fold


def mean_predictions(parts: Sequence[PattyPredictions]) -> PattyPredictions:
    """Average probabilities and member patty medians with matched code order."""
    if not parts or any(p.codes != parts[0].codes for p in parts):
        raise ValueError("ensemble members must predict identical ordered codes")
    return PattyPredictions(
        parts[0].codes,
        np.mean([p.type_proba for p in parts], axis=0),
        np.mean([p.level_by_protein for p in parts], axis=0),
        parts[0].n_instances.copy(),
    )


def binned_prediction(
    model: PSNet, codes: Sequence[str], source: InstanceSource, seed: int
) -> PattyPredictions:
    """Average four permutations of disjoint groups of four instances per patty."""
    original = {c: source.instances(c) for c in codes}
    generators = {
        c: np.random.default_rng(
            seed + int.from_bytes(hashlib.sha256(c.encode()).digest()[:4], "little")
        )
        for c in original
    }
    draws = []
    for _ in range(4):
        arrays = {}
        for code, raw in original.items():
            shuffled = raw[generators[code].permutation(len(raw))]
            starts = np.arange(0, len(raw), 4)
            counts = np.minimum(4, len(raw) - starts)
            arrays[code] = (
                np.add.reduceat(shuffled.astype(np.float64), starts, axis=0) / counts[:, None]
            ).astype(np.float32)
        draws.append(model.predict_arrays(arrays))
    result = mean_predictions(draws)
    return PattyPredictions(
        result.codes,
        result.type_proba,
        result.level_by_protein,
        np.asarray([len(original[c]) for c in result.codes], dtype=np.int32),
    )


class PSNetEnsemble:
    """Five independent seeds, with optional fixed R2 binned inference."""

    def __init__(
        self, config: PSNetConfig, device: str, trainer: FitFunction | None = None
    ) -> None:
        self.config, self.device, self.trainer = config, device, trainer
        self.members: list[PSNet] = []
        self.provenance: dict[str, Any] = {}
        self.binned = False

    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport:
        """Train five members with seed_fold + 100*m, m=1..5, on one inner split."""
        started = time.perf_counter()
        reports = []
        self.members = []
        for member in range(1, 6):
            model = PSNet(self.config, self.device, self.trainer)
            reports.append(model.fit(fold, source, catalog, seed + 100 * member))
            self.members.append(model)
        validation = [r.val_predictions for r in reports if r.val_predictions is not None]
        self.provenance = {
            "seed": seed,
            "fold": fold.to_dict(),
            "member_seeds": [seed + 100 * m for m in range(1, 6)],
            "members": [r.details for r in reports],
        }
        logs = [r.log.assign(member=m) for m, r in enumerate(reports, 1) if r.log is not None]
        return FitReport(
            time.perf_counter() - started,
            mean_predictions(validation),
            int(np.median([r.best_epoch for r in reports])),
            pd.concat(logs, ignore_index=True),
            self.provenance,
        )

    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions:
        """Average member outputs; R2 uses four seeded binned draws per member."""
        return mean_predictions(
            [
                binned_prediction(m, codes, source, int(m.provenance["seed"]) + 20_000)
                if self.binned and not isinstance(m, PSNetMIL)
                else m.predict(codes, source)
                for m in self.members
            ]
        )

    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs | None:
        """Ensemble patty decisions do not invent a pixel correspondence for bins."""
        return None

    def save(self, path: Path) -> None:
        """Save new members and reference unchanged ones (known issue 12).

        A member restored from another run's checkpoint and not refitted (R2, and R3's
        members 2–5) is recorded as that file's path and SHA-256 instead of a copy.
        """
        folder = path.with_suffix("")
        folder.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        for index, member in enumerate(self.members, 1):
            source = member.checkpoint
            if not isinstance(member, PSNetMIL) and source is not None and source.is_file():
                entries.append({"reference": str(source), "sha256": _sha256(source)})
            else:
                member.save(folder / f"member{index}.pt")
                entries.append(
                    {"file": f"member{index}.pt", "attention": isinstance(member, PSNetMIL)}
                )
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "model": "psnet_ensemble",
                    "binned": self.binned,
                    "attention_first": isinstance(self.members[0], PSNetMIL),
                    "members": entries,
                    "provenance": self.provenance,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path, device: str = "auto") -> PSNetEnsemble:
        """Restore the five members, verifying referenced checkpoints by their hash."""
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("version") != 1 or metadata.get("model") != "psnet_ensemble":
            raise ValueError("unsupported ensemble checkpoint")
        folder = path.with_suffix("")
        entries = metadata.get("members") or [  # checkpoints from before references
            {"file": f"member{i}.pt", "attention": i == 1 and metadata.get("attention_first")}
            for i in range(1, 6)
        ]
        members: list[PSNet] = []
        for entry in entries:
            if "reference" in entry:
                source = Path(entry["reference"])
                if not source.is_file() or _sha256(source) != entry["sha256"]:
                    raise ValueError(f"referenced checkpoint is missing or changed: {source}")
                members.append(PSNet.load(source, device))
            else:
                loader = PSNetMIL if entry.get("attention") else PSNet
                members.append(loader.load(folder / entry["file"], device))
        result = cls(members[0].config, device)
        result.members, result.provenance, result.binned = (
            members,
            metadata["provenance"],
            metadata["binned"],
        )
        return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()
