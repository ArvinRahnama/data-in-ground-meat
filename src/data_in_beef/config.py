"""Typed configuration: frozen dataclasses filled by a strict YAML loader (06 section 6).

Unknown keys, missing required keys and values of the wrong type raise :class:`ConfigError`;
nothing is silently defaulted for a misspelled key. Only this module, ``cli`` and
``experiments`` read configuration files or environment variables.
"""

from __future__ import annotations

import dataclasses
import os
import types
import typing
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

from data_in_beef.errors import ConfigError

__all__ = [
    "ENV_CACHE_DIR",
    "ENV_DATA_ROOT",
    "ENV_RUNS_DIR",
    "PROTOCOLS",
    "Channel",
    "EvaluationConfig",
    "InnerValConfig",
    "P1Config",
    "P2Config",
    "PathsConfig",
    "PreprocessConfig",
    "Protocol",
    "SourceConfig",
    "SourceKindName",
    "from_mapping",
    "load_paths",
    "read_yaml",
]

ENV_DATA_ROOT = "DIB_DATA_ROOT"
ENV_CACHE_DIR = "DIB_CACHE_DIR"
ENV_RUNS_DIR = "DIB_RUNS_DIR"


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping.

    Raises
    ------
    ConfigError
        If the file is missing, is not valid YAML, or its top level is not a mapping.
    """
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise ConfigError(f"{path}: invalid YAML: {err}") from err
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping, got {type(data).__name__}")
    return data


def from_mapping[T](cls: type[T], data: Mapping[str, Any], where: str = "config") -> T:
    """Build a frozen dataclass from a mapping, strictly.

    Supported field types: ``int``, ``float`` (ints accepted), ``str``, ``bool``, ``Path``,
    ``Literal[...]``, ``tuple[X, ...]`` (YAML lists), optional types (``X | None``) and nested
    dataclasses.

    Parameters
    ----------
    cls : type
        Dataclass to build.
    data : mapping
        Parsed YAML content.
    where : str
        Location prefix used in error messages, e.g. ``"psnet_hsi.yaml:training"``.

    Raises
    ------
    ConfigError
        On unknown keys, missing required keys, or values of the wrong type.
    """
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; allowed keys are {sorted(fields)}")
    values: dict[str, Any] = {}
    for name, field in fields.items():
        if name in data:
            values[name] = _convert(hints[name], data[name], f"{where}.{name}")
        elif field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{where}: missing required key '{name}'")
    return cls(**values)


def _convert(tp: Any, value: Any, where: str) -> Any:
    """Convert and check one value against a field type."""
    origin = get_origin(tp)
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return from_mapping(tp, value, where)
    if origin is Literal:
        if value not in get_args(tp):
            raise ConfigError(f"{where}: must be one of {list(get_args(tp))}, got {value!r}")
        return value
    if origin in (types.UnionType, typing.Union):
        return _convert_union(get_args(tp), value, where)
    if origin is tuple:
        return _convert_tuple(get_args(tp), value, where)
    return _convert_scalar(tp, value, where)


def _convert_union(options: tuple[Any, ...], value: Any, where: str) -> Any:
    """Convert a value to the first matching member of a union (``X | None``)."""
    if value is None:
        if type(None) in options:
            return None
        raise ConfigError(f"{where}: must not be null")
    errors = []
    for option in options:
        if option is type(None):
            continue
        try:
            return _convert(option, value, where)
        except ConfigError as err:
            errors.append(str(err))
    raise ConfigError("; ".join(errors))


def _convert_tuple(args: tuple[Any, ...], value: Any, where: str) -> tuple[Any, ...]:
    """Convert a YAML list to a tuple (``tuple[X, ...]`` or a fixed-length tuple)."""
    if not isinstance(value, list | tuple):
        raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
    if len(args) == 2 and args[1] is Ellipsis:  # noqa: PLR2004 - tuple[X, ...]
        return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if len(args) != len(value):
        raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
    return tuple(
        _convert(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
    )


def _convert_scalar(tp: Any, value: Any, where: str) -> Any:
    """Convert and check a scalar value."""
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true or false, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    if tp is Path:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a path string, got {value!r}")
        return Path(value)
    raise TypeError(f"{where}: unsupported configuration type {tp!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class PathsConfig:
    """Locations of the dataset, the caches and the run outputs.

    Attributes
    ----------
    data_root : Path
        Root of the extracted *Burger_Dataset* (contains ``HSI/`` and ``microNIR/``).
    cache_dir : Path
        Directory of the generated caches (``data/interim``).
    runs_dir : Path
        Directory of the experiment run directories (``runs``).
    """

    data_root: Path
    cache_dir: Path
    runs_dir: Path


def load_paths(path: Path, environ: Mapping[str, str] | None = None) -> PathsConfig:
    """Load ``paths.yaml`` and apply the ``DIB_*`` environment overrides.

    Relative paths in the file are resolved against the repository root, which is the parent
    of the directory holding the file (``configs/..``).

    Parameters
    ----------
    path : Path
        The paths file, normally ``configs/paths.yaml``.
    environ : mapping, optional
        Environment to read the overrides from; defaults to ``os.environ``.
    """
    env = os.environ if environ is None else environ
    raw = from_mapping(PathsConfig, read_yaml(path), where=path.name)
    root = path.resolve().parent.parent

    def resolve(value: Path, variable: str) -> Path:
        override = env.get(variable)
        chosen = Path(override) if override else value
        return chosen if chosen.is_absolute() else (root / chosen).resolve()

    return PathsConfig(
        data_root=resolve(raw.data_root, ENV_DATA_ROOT),
        cache_dir=resolve(raw.cache_dir, ENV_CACHE_DIR),
        runs_dir=resolve(raw.runs_dir, ENV_RUNS_DIR),
    )


Protocol = Literal["p1", "p2", "p3"]
PROTOCOLS: tuple[Protocol, ...] = ("p1", "p2", "p3")


@dataclasses.dataclass(frozen=True, slots=True)
class P1Config:
    """Repeated stratified k-fold cross-validation (05 section 4)."""

    n_splits: int = 5
    n_repeats: int = 5


@dataclasses.dataclass(frozen=True, slots=True)
class P2Config:
    """Paper-comparable stratified train/test split, repeated over seeds."""

    test_fraction: float = 0.3
    n_seeds: int = 10


@dataclasses.dataclass(frozen=True, slots=True)
class InnerValConfig:
    """Inner validation held out of each outer training set (05 section 4).

    ``per_protein_cell`` patties of every protein cell and ``controls`` controls are held out.
    When a fold misses cells (leave-one-day-out), ``fraction_when_cells_missing`` of every
    available cell is held out instead.
    """

    per_protein_cell: int = 1
    controls: int = 6
    fraction_when_cells_missing: float = 0.15


@dataclasses.dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Which protocols to run and how their folds are generated."""

    protocols: tuple[Protocol, ...] = ("p1", "p2")
    p1: P1Config = dataclasses.field(default_factory=P1Config)
    p2: P2Config = dataclasses.field(default_factory=P2Config)
    inner_val: InnerValConfig = dataclasses.field(default_factory=InnerValConfig)
    base_seed: int = 0
    save_instance_outputs: bool = False


Channel = Literal["snv", "sg1"]


@dataclasses.dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """PSNet input channels (04 section 3): SNV spectrum and SG first derivative of it."""

    channels: tuple[Channel, ...] = ("snv", "sg1")
    sg_window: int = 15
    sg_polyorder: int = 2


SourceKindName = Literal["hsi_pixels", "hsi_mean", "micronir_scans", "micronir_mean"]


@dataclasses.dataclass(frozen=True, slots=True)
class SourceConfig:
    """Input representation; the band range applies to HSI sources only."""

    kind: SourceKindName = "hsi_pixels"
    band_start: int = 32
    band_stop: int = 256
