"""Run directories: creation, environment capture, file writing and the DONE marker (06 section 7).

A run directory is immutable once ``DONE`` is written; reports read only completed runs.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef import __version__
from data_in_beef.errors import ConfigError

__all__ = [
    "DONE_FILE",
    "SUPERSEDED_FILE",
    "RunWriter",
    "capture_environment",
    "create_run_dir",
    "is_done",
    "read_run_json",
    "read_run_table",
    "read_superseded",
    "record_superseded",
]

DONE_FILE = "DONE"
_PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "matplotlib", "pillow", "pyyaml")
_REPO_ROOT = Path(__file__).resolve().parents[3]


def create_run_dir(runs_dir: Path, name: str, protocol: str, now: datetime | None = None) -> Path:
    """Create ``runs/<YYYYmmdd-HHMMSS>_<name>_<protocol>/`` (with a suffix if it exists)."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    base = runs_dir / f"{stamp}_{name}_{protocol}"
    path, suffix = base, 1
    while path.exists():
        suffix += 1
        path = base.with_name(f"{base.name}-{suffix}")
    path.mkdir(parents=True)
    return path


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def capture_environment(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the facts needed to reproduce a run: versions, device, git state, command line."""
    versions: dict[str, str | None] = {}
    for package in _PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    device: dict[str, Any] = {"cuda_available": None, "device_name": None}
    torch = sys.modules.get("torch")
    if torch is not None:
        available = bool(torch.cuda.is_available())
        device = {
            "cuda_available": available,
            "device_name": torch.cuda.get_device_name(0) if available else None,
            "cuda_version": torch.version.cuda,
        }
    status = _git("status", "--porcelain", "--untracked-files=no")
    environment = {
        "package_version": __version__,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "device": device,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "command_line": sys.argv,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    environment.update(extra or {})
    return environment


class RunWriter:
    """Writes the files of one run directory and marks it complete."""

    def __init__(self, path: Path) -> None:
        self.path = path
        if is_done(path):
            raise FileExistsError(f"run directory {path} is complete and must not be modified")
        path.mkdir(parents=True, exist_ok=True)

    def file(self, name: str) -> Path:
        """Return the path of a file inside the run, creating parent folders."""
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, name: str, data: Any) -> Path:
        """Write JSON (NaN is written as null)."""
        target = self.file(name)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(_clean(data), indent=2), encoding="utf-8")
        temporary.replace(target)
        return target

    def write_csv(self, name: str, table: pd.DataFrame) -> Path:
        """Write a table as CSV without the index."""
        target = self.file(name)
        table.to_csv(target, index=False, lineterminator="\n")
        return target

    def write_arrays(self, name: str, arrays: dict[str, NDArray[Any]]) -> Path:
        """Write compressed numeric arrays readable without pickle."""
        if any(value.dtype.hasobject for value in arrays.values()):
            raise ValueError("run arrays must not contain Python objects")
        target = self.file(name)
        with target.open("wb") as stream:
            np.savez_compressed(stream, allow_pickle=False, **arrays)
        return target

    def write_text(self, name: str, text: str) -> Path:
        """Write a UTF-8 text file."""
        target = self.file(name)
        target.write_text(text, encoding="utf-8")
        return target

    def mark_done(self) -> None:
        """Write the ``DONE`` marker; the run is complete and immutable from now on."""
        (self.path / DONE_FILE).write_text(
            datetime.now().isoformat(timespec="seconds"), encoding="utf-8"
        )


SUPERSEDED_FILE = "superseded.json"


def read_superseded(runs_dir: Path) -> dict[str, dict[str, str]]:
    """Return the superseded-run index of ``runs_dir``: run name -> reason and successor."""
    path = runs_dir / SUPERSEDED_FILE
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def record_superseded(runs_dir: Path, run: Path, reason: str, replaced_by: Path | None) -> None:
    """Add a run to the index of superseded runs; the run itself stays unchanged.

    Completed runs are immutable, so the mark lives in ``runs/superseded.json``.
    """
    index = read_superseded(runs_dir)
    index[run.name] = {
        "reason": reason,
        "replaced_by": replaced_by.name if replaced_by is not None else "",
        "recorded": datetime.now().isoformat(timespec="seconds"),
    }
    target = runs_dir / SUPERSEDED_FILE
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(target)


def is_done(path: Path) -> bool:
    """Return whether a run directory is complete."""
    return (path / DONE_FILE).is_file()


def read_run_json(path: Path, name: str) -> dict[str, Any]:
    """Read a JSON mapping from a completed experiment run."""
    if not is_done(path):
        raise ConfigError(f"run is incomplete: {path}")
    value = json.loads((path / name).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must contain a mapping")
    return value


def read_run_table(path: Path, name: str) -> pd.DataFrame:
    """Read a CSV table from a completed experiment run."""
    if not is_done(path):
        raise ConfigError(f"run is incomplete: {path}")
    return pd.read_csv(path / name)


def read_run_arrays(path: Path, name: str) -> dict[str, NDArray[Any]]:
    """Read non-pickled arrays from a completed experiment run."""
    if not is_done(path):
        raise ConfigError(f"run is incomplete: {path}")
    with np.load(path / name, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _clean(value: Any) -> Any:
    """Replace NaN and infinities by None, recursively, so the JSON is standard."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        return _clean(value.item())
    return value
