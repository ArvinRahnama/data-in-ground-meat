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
    "AggregationConfig",
    "AuditConfig",
    "BaselineConfig",
    "Channel",
    "EvaluationConfig",
    "InnerValConfig",
    "P1Config",
    "P2Config",
    "PSNetConfig",
    "PathsConfig",
    "PreprocessConfig",
    "Protocol",
    "SourceConfig",
    "SourceKindName",
    "TrainingConfig",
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
class AggregationConfig:
    """A5 replay of every aggregation rule on a completed PSNet P1 run."""

    model: Literal["psnet_aggregation"] = "psnet_aggregation"
    n_boot: int = 2000

    def __post_init__(self) -> None:
        """Reject invalid bootstrap counts before reading checkpoints."""
        if self.n_boot < 0:
            raise ConfigError("n_boot must be non-negative")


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


@dataclasses.dataclass(frozen=True, slots=True)
class AuditConfig:
    """Fixed E0 day-probe settings; reduced counts are intended for synthetic tests only."""

    probe_days: tuple[str, str] = ("250131_01", "250205")
    n_splits: int = 5
    n_repeats: int = 5
    n_permutations: int = 1000
    n_components: int = 2
    sg_window: int = 15
    pca_cells: tuple[str, ...] = ("C-0", "SP-4", "CP-1")
    base_seed: int = 0

    def __post_init__(self) -> None:
        """Reject invalid experiment settings before creating any run outputs."""
        if self.n_splits < 2:  # noqa: PLR2004 - CV needs at least two folds
            raise ConfigError("audit.n_splits must be at least 2")
        for name in ("n_repeats", "n_permutations", "n_components"):
            if getattr(self, name) < 1:
                raise ConfigError(f"audit.{name} must be positive")
        if self.base_seed < 0:
            raise ConfigError("audit.base_seed must be non-negative")
        if self.sg_window < 3 or self.sg_window % 2 == 0:  # noqa: PLR2004 - quadratic SG
            raise ConfigError("audit.sg_window must be odd and at least 3")
        if self.probe_days[0] == self.probe_days[1] or not all(self.probe_days):
            raise ConfigError("audit.probe_days must contain two distinct non-empty days")
        if not self.pca_cells or len(set(self.pca_cells)) != len(self.pca_cells):
            raise ConfigError("audit.pca_cells must be non-empty and unique")


@dataclasses.dataclass(frozen=True, slots=True)
class BaselineConfig:
    """E1 baseline suite; B3 level regressors accompany each type classifier."""

    models: tuple[Literal["b1", "b2", "rh"], ...] = ("b1", "b2", "rh")
    max_components: int = 20
    inner_splits: int = 5
    sg_window: int = 15
    n_boot: int = 2000
    evaluation: EvaluationConfig = dataclasses.field(default_factory=EvaluationConfig)
    source: SourceConfig = dataclasses.field(default_factory=lambda: SourceConfig(kind="hsi_mean"))
    # B1 (PLS-DA) type probabilities: "none" is the plain softmax of the PLS scores (runs
    # made before ADR-0014); "temperature" fits one softmax temperature on inner-CV
    # out-of-fold scores of the training patties. Decisions are identical either way.
    calibration: Literal["none", "temperature"] = "none"

    def __post_init__(self) -> None:
        """Validate settings before starting an evaluation."""
        if not self.models or len(set(self.models)) != len(self.models):
            raise ConfigError("baseline models must be non-empty and unique")
        if self.max_components < 1 or self.inner_splits < 2:  # noqa: PLR2004
            raise ConfigError("need positive max_components and at least two inner splits")
        if self.sg_window < 3 or self.sg_window % 2 == 0:  # noqa: PLR2004
            raise ConfigError("sg_window must be odd and at least 3")
        if self.n_boot < 0:
            raise ConfigError("n_boot must be non-negative")
        if self.source.kind not in ("hsi_mean", "micronir_mean", "micronir_scans"):
            raise ConfigError("baselines require HSI means or microNIR means/scans")


@dataclasses.dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Fixed PSNet optimisation and sampling settings (04 sections 5 and 6)."""

    pixels_per_patty: int = 256
    batch_size: int = 512
    statistics_pixels: int = 200_000
    validation_pixels: int = 1024
    max_epochs: int = 60
    patience: int = 10
    warmup_epochs: int = 2
    lr: float = 0.002
    min_lr: float = 0.00001
    weight_decay: float = 0.0001
    dropout: float = 0.3
    label_smoothing: float = 0.05
    level_loss_weight: float = 0.5
    huber_delta: float = 1.0
    binning_p: float = 0.5
    binning_sizes: tuple[int, ...] = (2, 4)
    augment: bool = True
    sample_with_replacement: bool = False
    representation: Literal["instances", "patty_mean"] = "instances"
    mean_draws: int = 16
    task: Literal["multitask", "type", "level"] = "multitask"
    width_multiplier: float = 1.0
    # "regression": one continuous level per protein (primary PSNet). "classes": six level
    # classes (1-6 %) per protein, i.e. 19 cells with the control (PSNet-19, ADR-0018).
    level_output: Literal["regression", "classes"] = "regression"
    # Weight of the squared cumulative distance added to the level-class cross-entropy, so
    # that far level mistakes cost more than near ones (ADR-0019); 0 leaves it out.
    level_distance_weight: float = 0.0

    def __post_init__(self) -> None:
        """Reject invalid settings before reading any spectra."""
        import math  # noqa: PLC0415 - validation only

        for name in (
            "pixels_per_patty",
            "batch_size",
            "statistics_pixels",
            "validation_pixels",
            "max_epochs",
            "patience",
            "mean_draws",
        ):
            if getattr(self, name) < 1:
                raise ConfigError(f"training.{name} must be positive")
        if not 0 <= self.warmup_epochs < self.max_epochs:
            raise ConfigError("warmup_epochs must be non-negative and smaller than max_epochs")
        for name in ("lr", "min_lr", "huber_delta"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ConfigError(f"training.{name} must be finite and positive")
        for name in ("weight_decay", "level_loss_weight", "level_distance_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ConfigError(f"training.{name} must be finite and non-negative")
        if self.min_lr > self.lr:
            raise ConfigError("min_lr must not exceed lr")
        if not 0 <= self.dropout < 1 or not 0 <= self.label_smoothing <= 1:
            raise ConfigError("invalid dropout or label_smoothing")
        if not 0 <= self.binning_p <= 1 or not self.binning_sizes or min(self.binning_sizes) < 1:
            raise ConfigError("invalid binning settings")
        if self.width_multiplier not in (0.5, 1.0, 2.0):
            raise ConfigError("width_multiplier must be 0.5, 1.0 or 2.0")
        self._check_level_output()

    def _check_level_output(self) -> None:
        if self.level_output == "classes" and self.task != "multitask":
            raise ConfigError("level_output 'classes' needs both heads (task: multitask)")
        if self.level_distance_weight > 0 and self.level_output != "classes":
            raise ConfigError("level_distance_weight applies to level_output 'classes' only")


@dataclasses.dataclass(frozen=True, slots=True)
class PSNetConfig:
    """PSNet HSI evaluation with explicit input, training and split configurations."""

    model: Literal["psnet"] = "psnet"
    source: SourceConfig = dataclasses.field(default_factory=SourceConfig)
    preprocess: PreprocessConfig = dataclasses.field(default_factory=PreprocessConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = dataclasses.field(
        default_factory=lambda: EvaluationConfig(save_instance_outputs=True)
    )
    n_boot: int = 2000

    def __post_init__(self) -> None:
        """Validate HSI inputs and the primary or A3 single-channel configuration."""
        if self.source.kind == "hsi_pixels":
            if not 0 <= self.source.band_start < self.source.band_stop <= 256:  # noqa: PLR2004
                raise ConfigError("invalid HSI band range")
            n_bands = self.source.band_stop - self.source.band_start
        elif self.source.kind in ("micronir_scans", "micronir_mean"):
            n_bands = 125
            available = 5 if self.source.kind == "micronir_scans" else 1
            if (
                self.training.pixels_per_patty != available
                and not self.training.sample_with_replacement
            ):
                raise ConfigError(
                    f"microNIR has {available} spectra per patty; draw exactly that many per "
                    "epoch or set training.sample_with_replacement (ADR-0012)"
                )
        else:
            raise ConfigError("PSNet requires hsi_pixels or microNIR spectra")
        p = self.preprocess
        if p.channels not in (("snv", "sg1"), ("snv",), ("sg1",)):
            raise ConfigError("PSNet channels must be [snv, sg1], [snv] or [sg1]")
        if (
            n_bands < 8  # noqa: PLR2004 - three pooling stages
            or p.sg_window > n_bands
            or p.sg_window % 2 == 0
            or not 1 <= p.sg_polyorder < p.sg_window
        ):
            raise ConfigError("invalid band count or Savitzky-Golay settings")
        if self.n_boot < 0 or self.evaluation.base_seed < 0:
            raise ConfigError("n_boot and base_seed must be non-negative")
