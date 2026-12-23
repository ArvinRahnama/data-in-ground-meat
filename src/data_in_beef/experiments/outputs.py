"""Entry points for exporting, plotting, listing runs and checking the environment."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_in_beef.config import PathsConfig, read_yaml
from data_in_beef.errors import ConfigError, DataInBeefError
from data_in_beef.utils.runs import is_done, read_superseded

__all__ = [
    "Check",
    "Preset",
    "RunSummary",
    "describe_presets",
    "environment_checks",
    "export_from_manifest",
    "export_from_state",
    "find_models",
    "list_runs",
    "plot_runs",
]

_PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "torch", "PyYAML")


@dataclass(frozen=True)
class Check:
    """One environment check: ``status`` is "ok", "warn" or "fail"."""

    status: str
    label: str
    detail: str


@dataclass(frozen=True)
class RunSummary:
    """One run directory with its completion state and headline metrics."""

    name: str
    done: bool
    metrics: dict[str, float]
    superseded: str = ""


@dataclass(frozen=True)
class Preset:
    """An experiment preset that ``evaluate`` or ``audit`` can run.

    ``kind`` is "psnet", "baselines", "aggregation" or "audit".
    """

    path: Path
    kind: str
    title: str
    protocols: tuple[str, ...]


_SOURCES = {
    "hsi_pixels": "HSI pixels",
    "hsi_mean": "HSI mean spectra",
    "micronir_scans": "microNIR scans",
    "micronir_mean": "microNIR mean spectra",
}
_NOT_PRESETS = ("paths.yaml", "full_run.yaml")


def _psnet_title(raw: dict[str, Any]) -> str:
    training = raw.get("training", {})
    notes = []
    if training.get("representation") == "patty_mean":
        notes.append("patty means")
    if training.get("task", "multitask") != "multitask":
        notes.append(f"{training['task']} head only")
    if training.get("augment") is False:
        notes.append("no augmentation")
    channels = raw.get("preprocess", {}).get("channels")
    if channels and list(channels) != ["snv", "sg1"]:
        notes.append("+".join(channels).upper() + " channel only")
    source = _SOURCES.get(raw.get("source", {}).get("kind", "hsi_pixels"), "HSI pixels")
    if training.get("level_output") == "classes":
        notes.insert(0, "19 classes: type x level 1-6%")
        if training.get("level_distance_weight"):
            notes.append(f"level distance weight {training['level_distance_weight']:g}")
        return f"PSNet-19 on {source} ({', '.join(notes)})"
    return f"PSNet on {source}" + (f" ({', '.join(notes)})" if notes else "")


def describe_presets(config_dir: Path) -> list[Preset]:
    """Return the runnable presets in ``config_dir`` and ``config_dir/ablations``."""
    presets = []
    paths = sorted(config_dir.glob("*.yaml")) + sorted((config_dir / "ablations").glob("*.yaml"))
    for path in paths:
        if path.name in _NOT_PRESETS:
            continue
        raw = read_yaml(path)
        protocols = tuple(raw.get("evaluation", {}).get("protocols", ("p1", "p2", "p3")))
        if path.name == "audit.yaml":
            presets.append(Preset(path, "audit", "E0 acquisition-day confound audit", ()))
        elif raw.get("model") == "psnet":
            presets.append(Preset(path, "psnet", _psnet_title(raw), protocols))
        elif raw.get("model") == "psnet_aggregation":
            title = "A5 aggregation rules (replays a completed PSNet P1 run)"
            presets.append(Preset(path, "aggregation", title, ("p1",)))
        elif "models" in raw:
            source = _SOURCES.get(raw.get("source", {}).get("kind", "hsi_mean"), "HSI means")
            models = "/".join(str(m).upper() for m in raw["models"])
            presets.append(Preset(path, "baselines", f"{models} on {source}", protocols))
    return presets


def find_models(runs_dir: Path) -> list[Path]:
    """Return saved final models and selected bundles, newest first."""
    if not runs_dir.is_dir():
        return []
    found = [
        candidate
        for run in runs_dir.iterdir()
        if run.is_dir() and is_done(run)
        for candidate in (run / "model.pt", run / "bundle.json")
        if candidate.is_file()
    ]
    return sorted(found, key=lambda p: p.parent.name, reverse=True)


def export_from_manifest(manifest: dict[str, Any], outputs_dir: Path, name: str) -> Path:
    """Export every figure and table of the completed runs in ``manifest``."""
    from data_in_beef.evaluation.export import export_outputs  # noqa: PLC0415

    return export_outputs(manifest, outputs_dir, name=name)


def export_from_state(state_dir: Path, outputs_dir: Path, name: str) -> Path:
    """Export the runs, reviews and full report recorded by a ``full-run`` state."""
    from data_in_beef.evaluation.export import export_outputs  # noqa: PLC0415
    from data_in_beef.experiments.pipeline import nest_manifest  # noqa: PLC0415

    state_file = state_dir / "state.json"
    if not state_file.is_file():
        raise ConfigError(f"no full-run state in {state_dir}; run full-run or pass --manifest")
    entries: dict[str, Any] = json.loads(state_file.read_text(encoding="utf-8"))["entries"]
    report = Path(entries["report.full"]) if "report.full" in entries else None
    reports = {
        key.removeprefix("reports."): Path(value)
        for key, value in entries.items()
        if key.startswith("reports.")
    }
    return export_outputs(
        nest_manifest(entries), outputs_dir, report=report, reports=reports, name=name
    )


def plot_runs(runs: list[Path], outputs_dir: Path) -> dict[Path, int]:
    """Draw the figures of each run into ``<outputs_dir>/<run name>/``."""
    from data_in_beef.evaluation.figures import run_figures  # noqa: PLC0415

    written = {}
    for run in runs:
        if not run.is_dir():
            raise ConfigError(f"not a run directory: {run}")
        written[run] = len(run_figures(run, outputs_dir / run.name))
    return written


def list_runs(
    runs_dir: Path,
    *,
    contains: str | None = None,
    include_incomplete: bool = False,
    include_superseded: bool = True,
) -> list[RunSummary]:
    """Return run directories, oldest first, with T1/T2/T3 headline means when available.

    Runs listed in ``runs/superseded.json`` carry the reason; ``include_superseded=False``
    leaves them out.
    """
    if not runs_dir.is_dir():
        raise ConfigError(f"no runs directory: {runs_dir}")
    superseded = read_superseded(runs_dir)
    summaries = []
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name != "splits"):
        done = is_done(run)
        if (contains and contains not in run.name) or (not done and not include_incomplete):
            continue
        if run.name in superseded and not include_superseded:
            continue
        metrics: dict[str, float] = {}
        metrics_file = run / "metrics.json"
        if metrics_file.is_file():
            blocks = json.loads(metrics_file.read_text(encoding="utf-8"))
            block: Any = next(iter(blocks.values()), {}) if isinstance(blocks, dict) else {}
            mean = block.get("mean", {}) if isinstance(block, dict) else {}
            metrics = {
                k: float(mean[k])
                for k in ("t1_balanced_accuracy", "t2_rmse", "t3_macro_f1")
                if isinstance(mean.get(k), int | float)
            }
        reason = superseded.get(run.name, {}).get("reason", "")
        summaries.append(RunSummary(run.name, done, metrics, reason))
    return summaries


def environment_checks(paths: PathsConfig, outputs_dir: Path) -> list[Check]:
    """Check Python, packages, CUDA, dataset, cache and output folders."""
    checks = [Check("ok", "python", f"{platform.python_version()} ({platform.system()})")]
    for package in _PACKAGES:
        try:
            checks.append(Check("ok", package, importlib.metadata.version(package)))
        except importlib.metadata.PackageNotFoundError:
            checks.append(Check("fail", package, "not installed"))
    try:
        from data_in_beef.models.psnet import describe_device  # noqa: PLC0415

        cuda, detail = describe_device()
        checks.append(Check("ok" if cuda else "warn", "cuda", detail))
    except ImportError as err:
        checks.append(Check("fail", "cuda", f"torch unavailable: {err}"))
    checks.append(
        Check("ok" if paths.data_root.is_dir() else "fail", "dataset", str(paths.data_root))
    )
    try:
        from data_in_beef.data.cache import open_cache  # noqa: PLC0415

        cache = open_cache(paths.cache_dir, verify=False)
        detail = f"{paths.cache_dir} ({cache.manifest['n_patties']} patties)"
        checks.append(Check("ok", "cache", detail))
    except (DataInBeefError, OSError, KeyError, ValueError) as err:
        checks.append(Check("fail", "cache", f"{err} (build it: python -m data_in_beef cache)"))
    checks.append(Check("ok", "runs", str(paths.runs_dir)))
    checks.append(Check("ok", "outputs", str(outputs_dir.resolve())))
    return checks
