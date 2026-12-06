"""Decide whether a completed run still matches the current preset before it is reused."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from data_in_beef.config import BaselineConfig, PSNetConfig, from_mapping
from data_in_beef.errors import DataInBeefError
from data_in_beef.utils.runs import is_done, read_run_json

__all__ = ["baseline_matches", "psnet_matches", "psnet_snapshot_matches", "same_path"]

# Settings that select which protocols a preset may run, or which files it keeps, but that
# never change a fitted model or its predictions.
_IGNORED_EVALUATION = ("protocols", "save_instance_outputs")
_PSNET_FIELDS = ("source", "preprocess", "training", "evaluation", "n_boot")


def _comparable(config: Any) -> dict[str, Any]:
    data: dict[str, Any] = dataclasses.asdict(config)
    for name in _IGNORED_EVALUATION:
        data["evaluation"].pop(name, None)
    data.pop("models", None)
    return data


def _psnet(snapshot: dict[str, Any]) -> PSNetConfig:
    return from_mapping(PSNetConfig, {k: snapshot[k] for k in _PSNET_FIELDS if k in snapshot})


def psnet_matches(run: Path, config: PSNetConfig, *, permutation: bool = False) -> bool:
    """Return whether a completed PSNet (or PSNet-ensemble) run used ``config``.

    Fields added after a run was made take their defaults, so an old run still
    matches when the new field keeps the behaviour it had. A run whose settings
    have since changed (for example the ADR-0012 microNIR budget) does not match.
    """
    if not is_done(run):
        return False
    try:
        snapshot = read_run_json(run, "config.json")
        stored = _psnet(snapshot)
    except (DataInBeefError, OSError, TypeError, ValueError, KeyError):
        return False
    return bool(snapshot.get("permutation_control", False)) == permutation and _comparable(
        stored
    ) == _comparable(config)


def psnet_snapshot_matches(snapshot: dict[str, Any], config: PSNetConfig) -> bool:
    """Return whether a stored PSNet configuration mapping equals ``config``."""
    try:
        return _comparable(_psnet(snapshot)) == _comparable(config)
    except (DataInBeefError, TypeError, ValueError, KeyError):
        return False


def baseline_matches(
    run: Path, config: BaselineConfig, kind: str, *, permutation: bool = False
) -> bool:
    """Return whether a completed chemometric run used ``config`` for model ``kind``."""
    if not is_done(run):
        return False
    try:
        snapshot = read_run_json(run, "config.json")
        fields = {f.name for f in dataclasses.fields(BaselineConfig)}
        stored = from_mapping(BaselineConfig, {k: v for k, v in snapshot.items() if k in fields})
    except (DataInBeefError, OSError, TypeError, ValueError, KeyError):
        return False
    return (
        snapshot.get("model") == kind
        and bool(snapshot.get("permutation_control", False)) == permutation
        and not snapshot.get("confirmation", False)
        and _comparable(stored) == _comparable(config)
    )


def same_path(a: str | Path | None, b: str | Path | None) -> bool:
    """Compare two recorded run paths after resolving them."""
    if a is None or b is None:
        return False
    return Path(a).resolve() == Path(b).resolve()
