"""End-to-end, resumable project pipeline behind ``full-run`` and ``status``.

The pipeline is an ordered list of stages. Each stage fills one or more entries of the
experiment manifest (``models.psnet_hsi.p1``, ``ablations.A1``, ...) from the entries it
depends on. A stage is skipped when its recorded outputs are complete and were made from
the current inputs. Otherwise it is re-run, unless an ``--adopt`` manifest offers a
completed run that still matches the current preset (see :mod:`.provenance`). Runs that
no longer match, such as the microNIR PSNet runs made before ADR-0012, are re-run
automatically, and every stage downstream of a re-run stage is re-run too.

After the primary evidence, the fixed improvement ladder, its confirmation, the final
models and the full report run through :func:`.complete.run_remaining`. Finally, every
figure and table is exported to a fresh folder under ``outputs/``.

A **fresh** run (``PipelineOptions.fresh``, ADR-0017) reuses nothing: the previous state
is archived, every selected stage and every ladder run is trained again, and the runs it
replaces are indexed as superseded. ``full-run`` asks which of the two the user wants.

The **combined model** (B1 names the protein, PSNet-19 the level, B3 steers it) and the
PSNet-19 runs it needs are part of every full run by default (ADR-0021).
``PipelineOptions.combined=False`` leaves them out; they feed neither the hypotheses nor
the ladder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from data_in_beef.config import (
    AggregationConfig,
    AuditConfig,
    BaselineConfig,
    PathsConfig,
    Protocol,
    PSNetConfig,
    from_mapping,
    read_yaml,
)
from data_in_beef.errors import ConfigError, DataInBeefError
from data_in_beef.utils.runs import RunWriter, create_run_dir, is_done, record_superseded

__all__ = [
    "STAGES",
    "PipelineOptions",
    "ReuseSummary",
    "Stage",
    "StageStatus",
    "active_runs",
    "check_selection",
    "flatten_manifest",
    "nest_manifest",
    "plan",
    "reuse_summary",
    "run_pipeline",
    "stage_keys",
]

logger = logging.getLogger(__name__)

PROTOCOLS: tuple[Protocol, ...] = ("p1", "p2", "p3")
PENDING = "<pending>"
_ACTIVE_SECONDS = 15 * 60


@dataclass
class Context:
    """Everything a stage needs: locations, device and the current manifest entries."""

    paths: PathsConfig
    config_dir: Path
    device: str
    entries: dict[str, Any] = field(default_factory=dict)
    workers: int | str = 1

    def run(self, key: str) -> Path:
        """Return the completed run recorded for ``key``."""
        value = self.entries.get(key)
        if not isinstance(value, str) or value == PENDING:
            raise ConfigError(f"pipeline input {key} is not available")
        return Path(value)

    def psnet(self, preset: str) -> PSNetConfig:
        """Load a PSNet preset from the configuration directory."""
        path = self.config_dir / f"{preset}.yaml"
        return from_mapping(PSNetConfig, read_yaml(path), where=str(path))

    def baseline(self, preset: str) -> BaselineConfig:
        """Load a chemometric baseline preset from the configuration directory."""
        path = self.config_dir / f"{preset}.yaml"
        return from_mapping(BaselineConfig, read_yaml(path), where=str(path))


Executor = Callable[[Context], dict[str, Any]]
Acceptor = Callable[[Context, dict[str, Any]], bool]


@dataclass(frozen=True)
class Stage:
    """One resumable step of the pipeline.

    Attributes
    ----------
    key : str
        Unique stage name, shown by ``status``.
    title : str
        One-line description.
    outputs : tuple of str
        Manifest entries the stage fills (dotted keys).
    inputs : tuple of str
        Manifest entries the stage reads; a change in any of them makes it stale.
    execute : callable
        Runs the stage and returns its outputs.
    accepts : callable
        Decides whether outputs offered by an ``--adopt`` manifest are still valid.
    combined : bool, default False
        Belongs to the combined model, which a run may leave out (ADR-0021).
    """

    key: str
    title: str
    outputs: tuple[str, ...]
    inputs: tuple[str, ...]
    execute: Executor
    accepts: Acceptor
    combined: bool = False


@dataclass(frozen=True)
class StageStatus:
    """Planned action for one stage."""

    stage: Stage
    action: str  # "done", "adopt", "run", "rerun" or "skip" (not selected or left out)
    reason: str
    outputs: dict[str, Any]


@dataclass(frozen=True)
class PipelineOptions:
    """Options of ``full-run``."""

    state_dir: Path
    outputs_dir: Path
    adopt: dict[str, Any] | None = None
    device: str = "auto"
    ladder: bool = True
    force: bool = False
    only: frozenset[str] | None = None
    export: bool = True
    workers: int | str = "auto"
    fresh: bool = False
    combined: bool = True


@dataclass(frozen=True)
class ReuseSummary:
    """What reusing earlier results would save, shown before a run starts (ADR-0017)."""

    earlier: str | None  # when the saved pipeline state was last written, if there is one
    to_run: int  # stages that would (re-)run when earlier results are reused
    reusable: int  # stages that are up to date or adoptable
    total: int  # every stage except the always-verified cache check

    def describe(self, *, selected: bool = False) -> tuple[str, str, str]:
        """Return the context line and the meaning of "reuse" and of "fresh"."""
        scope = "selected stages" if selected else "stages"
        earlier = (
            f"Earlier results were saved on {self.earlier}."
            if self.earlier
            else "No earlier full-run state was found; matching ladder runs can still be reused."
        )
        after = "" if selected else ", then the ladder, report and export"
        reuse = (
            f"{self.to_run} of {self.total} {scope} run{after}. "
            "Only results that still match the current presets are reused."
        )
        fresh = (
            f"All {self.total} {scope}"
            + ("" if selected else " and every ladder run")
            + " are trained again (GPU hours). Earlier runs stay in runs/ and are marked old."
        )
        return earlier, reuse, fresh


# ----------------------------------------------------------------------------- manifests


def flatten_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Map a nested experiment manifest to dotted entry keys.

    ``models``, ``controls``, ``ablations`` and ``auxiliary`` sections are flattened
    down to a run path or an ``{"run", "table"}`` specification; other top-level keys
    (such as ``r1_execution``) are kept as they are.
    """
    flat: dict[str, Any] = {}
    for section, content in manifest.items():
        if section == "models" and isinstance(content, dict):
            for name, protocols in content.items():
                for protocol, path in protocols.items():
                    flat[f"models.{name}.{protocol}"] = str(path)
        elif section in ("controls", "ablations", "auxiliary") and isinstance(content, dict):
            for name, value in content.items():
                flat[f"{section}.{name}"] = value if isinstance(value, dict) else str(value)
        else:
            flat[section] = content
    return flat


def nest_manifest(entries: dict[str, Any]) -> dict[str, Any]:
    """Inverse of :func:`flatten_manifest` for the report and ladder inputs."""
    manifest: dict[str, Any] = {}
    for key, value in entries.items():
        parts = key.split(".")
        if parts[0] == "models" and len(parts) == 3:  # noqa: PLR2004 - models.<name>.<protocol>
            manifest.setdefault("models", {}).setdefault(parts[1], {})[parts[2]] = value
        elif parts[0] in ("controls", "ablations", "auxiliary") and len(parts) == 2:  # noqa: PLR2004
            manifest.setdefault(parts[0], {})[parts[1]] = value
        elif parts[0] in ("data", "reports", "report"):
            continue
        else:
            manifest[key] = value
    return manifest


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- validators


def _environment_ok(ctx: Context, run: Path) -> bool:
    """Return whether a run is complete and was made from the current cache (if recorded)."""
    if not is_done(run):
        return False
    environment = run / "environment.json"
    if not environment.is_file():
        return True
    recorded = json.loads(environment.read_text(encoding="utf-8")).get("cache_digest")
    current = ctx.entries.get("data.cache")
    return recorded is None or current in (None, PENDING) or recorded == current


def _json(run: Path, name: str) -> dict[str, Any]:
    path = run / name
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _psnet_acceptor(preset: str, *, permutation: bool = False) -> Acceptor:
    from data_in_beef.experiments.provenance import psnet_matches  # noqa: PLC0415

    def accepts(ctx: Context, offered: dict[str, Any]) -> bool:
        config = ctx.psnet(preset)
        return all(
            _environment_ok(ctx, Path(v))
            and psnet_matches(Path(v), config, permutation=permutation)
            for v in offered.values()
        )

    return accepts


def _baseline_acceptor(preset: str, *, permutation: bool = False) -> Acceptor:
    from data_in_beef.experiments.provenance import baseline_matches  # noqa: PLC0415

    def accepts(ctx: Context, offered: dict[str, Any]) -> bool:
        config = ctx.baseline(preset)
        return all(
            _environment_ok(ctx, Path(path))
            and baseline_matches(
                Path(path), config, key.split(".")[1].split("_")[0], permutation=permutation
            )
            for key, path in offered.items()
        )

    return accepts


def _reference_acceptor(file: str, field_name: str, input_key: str) -> Acceptor:
    """Accept a derived run whose recorded reference is the current input run."""
    from data_in_beef.experiments.provenance import same_path  # noqa: PLC0415

    def accepts(ctx: Context, offered: dict[str, Any]) -> bool:
        for value in offered.values():
            run = Path(value["run"] if isinstance(value, dict) else value)
            if not is_done(run) or not same_path(
                _json(run, file).get(field_name), ctx.entries.get(input_key)
            ):
                return False
        return True

    return accepts


def _fusion_acceptor(weights: str, a_key: str, b_key: str) -> Acceptor:
    from data_in_beef.experiments.provenance import same_path  # noqa: PLC0415

    def accepts(ctx: Context, offered: dict[str, Any]) -> bool:
        for value in offered.values():
            config = _json(Path(value), "config.json")
            if not (
                is_done(Path(value))
                and config.get("weights") == weights
                and same_path(config.get("run_a"), ctx.entries.get(a_key))
                and same_path(config.get("run_b"), ctx.entries.get(b_key))
            ):
                return False
        return True

    return accepts


def _combined_acceptor(type_key: str, level_key: str, width_key: str | None) -> Acceptor:
    """Accept a combined run of the current input runs, steered with the width rule in force."""
    from data_in_beef.experiments.provenance import same_path  # noqa: PLC0415

    def accepts(ctx: Context, offered: dict[str, Any]) -> bool:
        for value in offered.values():
            run = Path(value)
            config = _json(run, "config.json")
            if not (
                _environment_ok(ctx, run)
                and config.get("model") == "combined"
                and same_path(config.get("type_run"), ctx.entries.get(type_key))
                and same_path(config.get("level_run"), ctx.entries.get(level_key))
            ):
                return False
            if width_key is None:  # the width must have been chosen on inner validation
                if not (run / "level_width_selection.csv").is_file():
                    return False
            elif config.get("level_width") != _chosen_width(ctx, width_key):
                return False
        return True

    return accepts


def _done_acceptor(ctx: Context, offered: dict[str, Any]) -> bool:
    return all(is_done(Path(v)) for v in offered.values())


def _sensitivity_acceptor(ctx: Context, offered: dict[str, Any]) -> bool:
    from data_in_beef.experiments.provenance import psnet_snapshot_matches  # noqa: PLC0415

    run = Path(offered["auxiliary.sensitivity"])
    default = _json(run, "config.json").get("default")
    return (
        _environment_ok(ctx, run)
        and isinstance(default, dict)
        and psnet_snapshot_matches(default, ctx.psnet("psnet_hsi"))
    )


def _never(ctx: Context, offered: dict[str, Any]) -> bool:
    return False


# ----------------------------------------------------------------------------- executors


def _prepare(ctx: Context) -> dict[str, Any]:
    from data_in_beef.experiments.prepare import run_cache, run_catalog  # noqa: PLC0415

    run_catalog(ctx.paths)
    cache = run_cache(ctx.paths)
    return {"data.cache": cache.digest}


def _prepare_acceptor(ctx: Context, offered: dict[str, Any]) -> bool:
    return False  # the cache digest is always recomputed; reusing a valid cache is cheap


def _audit(ctx: Context) -> dict[str, Any]:
    from data_in_beef.experiments.audit import run_audit  # noqa: PLC0415

    path = ctx.config_dir / "audit.yaml"
    config = from_mapping(AuditConfig, read_yaml(path), where=str(path))
    return {"auxiliary.audit": str(run_audit(ctx.paths, config))}


def _baselines(
    preset: str, suffix: str, protocol: Protocol, *, permutation: bool = False
) -> Executor:
    def execute(ctx: Context) -> dict[str, Any]:
        from data_in_beef.experiments.baselines import run_baselines  # noqa: PLC0415

        runs = run_baselines(
            ctx.paths,
            ctx.baseline(preset),
            protocol,
            permutation_control=permutation,
            workers=ctx.workers,
        )
        result = {}
        for run in runs:
            kind = _json(run, "config.json")["model"]
            key = f"controls.{kind}" if permutation else f"models.{kind}_{suffix}.{protocol}"
            result[key] = str(run)
        return result

    return execute


def _psnet(preset: str, key: str, protocol: Protocol, *, permutation: bool = False) -> Executor:
    def execute(ctx: Context) -> dict[str, Any]:
        from data_in_beef.experiments.psnet import run_psnet  # noqa: PLC0415

        run = run_psnet(
            ctx.paths,
            ctx.psnet(preset),
            protocol,
            device=ctx.device,
            permutation_control=permutation,
            workers=ctx.workers,
        )
        return {key: str(run)}

    return execute


def _fusion(key: str, a_key: str, b_key: str, weights: str) -> Executor:
    def execute(ctx: Context) -> dict[str, Any]:
        from data_in_beef.experiments.fuse import run_fusion  # noqa: PLC0415

        return {key: str(run_fusion(ctx.paths, ctx.run(a_key), ctx.run(b_key), weights))}

    return execute


def _chosen_width(ctx: Context, key: str) -> float | None:
    """Return the steering width that the P1 combined run chose on inner validation."""
    config = _json(ctx.run(key), "config.json")
    if "level_width" not in config:
        raise ConfigError(f"{key} does not record its steering width")
    width = config["level_width"]
    return None if width is None else float(width)


def _combined(key: str, type_key: str, level_key: str, width_key: str | None) -> Executor:
    """Combine two runs; without ``width_key`` the steering width is chosen here (ADR-0020)."""

    def execute(ctx: Context) -> dict[str, Any]:
        from data_in_beef.experiments.combine import run_combination  # noqa: PLC0415

        width: float | Literal["inner"] | None = (
            "inner" if width_key is None else _chosen_width(ctx, width_key)
        )
        run = run_combination(ctx.paths, ctx.run(type_key), [ctx.run(level_key)], level_width=width)
        return {key: str(run)}

    return execute


def _aggregation(ctx: Context) -> dict[str, Any]:
    from data_in_beef.experiments.aggregation import run_aggregation  # noqa: PLC0415

    path = ctx.config_dir / "ablations" / "a5_aggregation.yaml"
    config = from_mapping(AggregationConfig, read_yaml(path), where=str(path))
    run = str(run_aggregation(ctx.paths, config, ctx.run("models.psnet_hsi.p1"), device=ctx.device))
    return {
        f"ablations.A5_{rule}": {"run": run, "table": f"{rule}/predictions.csv"}
        for rule in ("mean", "vote", "logit")
    }


def _maps(ctx: Context) -> dict[str, Any]:
    from data_in_beef.experiments.interpret import run_maps  # noqa: PLC0415

    run = run_maps(ctx.paths, ctx.run("models.psnet_hsi.p1"), device=ctx.device)
    return {"auxiliary.maps": str(run)}


def _importance(key: str, reference: str) -> Executor:
    def execute(ctx: Context) -> dict[str, Any]:
        from data_in_beef.experiments.interpret import run_importance  # noqa: PLC0415

        device = ctx.device if "psnet" in reference else "cpu"
        return {key: str(run_importance(ctx.paths, ctx.run(reference), device))}

    return execute


def _sensitivity(ctx: Context) -> dict[str, Any]:
    from data_in_beef.experiments.sensitivity import run_sensitivity  # noqa: PLC0415

    run = run_sensitivity(ctx.paths, ctx.psnet("psnet_hsi"), ctx.device)
    return {"auxiliary.sensitivity": str(run)}


def _report(key: str, name: str, inputs: tuple[str, ...], writer: str) -> Executor:
    def execute(ctx: Context) -> dict[str, Any]:
        from data_in_beef.experiments import report  # noqa: PLC0415

        destination = create_run_dir(ctx.paths.runs_dir, name, "review")
        getattr(report, writer)([ctx.run(k) for k in inputs], destination)
        return {key: str(destination)}

    return execute


# ----------------------------------------------------------------------------- stage table


def _model_key(name: str, protocol: str) -> str:
    return f"models.{name}.{protocol}"


def _combined_stages() -> Iterator[Stage]:
    """Yield PSNet-19 and the combined model for P1-P3, each with its E7 control (ADR-0021)."""
    level, joined = "psnet19_hsi", "combined_hsi"
    for protocol in PROTOCOLS:
        key = _model_key(level, protocol)
        yield Stage(
            f"{level}-{protocol}",
            f"E10 PSNet-19 hsi (type and level class), {protocol.upper()}",
            (key,),
            ("data.cache",),
            _psnet(level, key, protocol),
            _psnet_acceptor(level),
            combined=True,
        )
    yield Stage(
        "control-psnet19",
        "E7 permutation control for PSNet-19",
        ("controls.psnet19",),
        ("data.cache",),
        _psnet(level, "controls.psnet19", "p1", permutation=True),
        _psnet_acceptor(level, permutation=True),
        combined=True,
    )
    # P1 chooses the steering width on inner validation; the other runs use the same width.
    chosen = _model_key(joined, "p1")
    runs = [
        (f"{joined}-{p}", _model_key(joined, p), _model_key("b1_hsi", p), _model_key(level, p))
        for p in PROTOCOLS
    ]
    runs.append(("control-combined", "controls.combined", "controls.b1", "controls.psnet19"))
    for name, key, type_key, level_key in runs:
        width_key = None if key == chosen else chosen
        inputs = (type_key, level_key) if width_key is None else (type_key, level_key, width_key)
        yield Stage(
            name,
            "E7 permutation control for the combined model"
            if key.startswith("controls.")
            else f"E11 combined model (B1 type, PSNet-19 level, B3 steering), {name[-2:].upper()}",
            (key,),
            inputs,
            _combined(key, type_key, level_key, width_key),
            _combined_acceptor(type_key, level_key, width_key),
            combined=True,
        )


def _stages() -> Iterator[Stage]:
    yield Stage(
        "prepare", "catalogue and spectral caches", ("data.cache",), (), _prepare, _prepare_acceptor
    )
    yield Stage(
        "audit",
        "E0 acquisition-day confound audit",
        ("auxiliary.audit",),
        ("data.cache",),
        _audit,
        _done_acceptor,
    )
    for preset, suffix in (
        ("baseline_hsi", "hsi"),
        ("baseline_micronir", "micronir_mean"),
        ("baseline_micronir_scans", "micronir_scans"),
    ):
        for protocol in PROTOCOLS:
            yield Stage(
                f"baselines-{suffix}-{protocol}",
                f"B1/B2/RH on {suffix}, {protocol.upper()}",
                tuple(_model_key(f"{k}_{suffix}", protocol) for k in ("b1", "b2", "rh")),
                ("data.cache",),
                _baselines(preset, suffix, protocol),
                _baseline_acceptor(preset),
            )
    yield Stage(
        "control-b1",
        "E7 permutation control for B1",
        ("controls.b1",),
        ("data.cache",),
        _baselines("baseline_hsi", "hsi", "p1", permutation=True),
        _baseline_acceptor("baseline_hsi", permutation=True),
    )
    for name, presets in (
        ("psnet_hsi", {"p1": "psnet_hsi", "p2": "psnet_hsi", "p3": "psnet_hsi_p3"}),
        ("psnet_micronir", dict.fromkeys(PROTOCOLS, "psnet_micronir")),
        ("psnet_micronir_mean", dict.fromkeys(PROTOCOLS, "psnet_micronir_mean")),
    ):
        for protocol in PROTOCOLS:
            key = _model_key(name, protocol)
            yield Stage(
                f"{name}-{protocol}",
                f"PSNet {name.removeprefix('psnet_')}, {protocol.upper()}",
                (key,),
                ("data.cache",),
                _psnet(presets[protocol], key, protocol),
                _psnet_acceptor(presets[protocol]),
            )
    yield Stage(
        "control-psnet",
        "E7 permutation control for PSNet",
        ("controls.psnet",),
        ("data.cache",),
        _psnet("psnet_hsi", "controls.psnet", "p1", permutation=True),
        _psnet_acceptor("psnet_hsi", permutation=True),
    )
    yield from _combined_stages()
    for name, a, b in (
        ("psnet", "psnet_hsi", "psnet_micronir"),
        ("b1", "b1_hsi", "b1_micronir_mean"),
    ):
        for weights in ("equal", "inner"):
            for protocol in PROTOCOLS:
                key = _model_key(f"fusion_{name}_{weights}", protocol)
                a_key, b_key = _model_key(a, protocol), _model_key(b, protocol)
                yield Stage(
                    f"fusion-{name}-{weights}-{protocol}",
                    f"E8 fusion {a} + {b}, {weights} weights, {protocol.upper()}",
                    (key,),
                    (a_key, b_key),
                    _fusion(key, a_key, b_key, weights),
                    _fusion_acceptor(weights, a_key, b_key),
                )
    for ablation, preset in (
        ("A1", "ablations/a1_patty_mean"),
        ("A2", "ablations/a2_no_augmentation"),
        ("A3_snv", "ablations/a3_snv_only"),
        ("A3_sg1", "ablations/a3_sg1_only"),
        ("A4_type", "ablations/a4_type_only"),
        ("A4_level", "ablations/a4_level_only"),
    ):
        key = f"ablations.{ablation}"
        yield Stage(
            f"ablation-{ablation}",
            f"ablation {ablation} ({preset})",
            (key,),
            ("data.cache",),
            _psnet(preset, key, "p1"),
            _psnet_acceptor(preset),
        )
    yield Stage(
        "ablation-A5",
        "A5 aggregation rules (replay of PSNet HSI P1)",
        tuple(f"ablations.A5_{r}" for r in ("mean", "vote", "logit")),
        ("models.psnet_hsi.p1",),
        _aggregation,
        _reference_acceptor("environment.json", "reference_run", "models.psnet_hsi.p1"),
    )
    yield Stage(
        "maps",
        "E5 chemical maps (out-of-fold PSNet HSI)",
        ("auxiliary.maps",),
        ("models.psnet_hsi.p1",),
        _maps,
        _reference_acceptor("manifest.json", "reference", "models.psnet_hsi.p1"),
    )
    for key, reference in (
        ("auxiliary.importance_psnet", "models.psnet_hsi.p1"),
        ("auxiliary.importance_b1", "models.b1_hsi.p1"),
    ):
        yield Stage(
            key.replace("auxiliary.", "").replace("_", "-"),
            f"E5 band importance from {reference}",
            (key,),
            (reference,),
            _importance(key, reference),
            _reference_acceptor("manifest.json", "reference", reference),
        )
    yield Stage(
        "sensitivity",
        "S1 inner-validation sensitivity",
        ("auxiliary.sensitivity",),
        ("data.cache",),
        _sensitivity,
        _sensitivity_acceptor,
    )
    robustness = tuple(
        _model_key(f"{m}_hsi", p) for m in ("psnet", "b1", "b2", "rh") for p in ("p1", "p3")
    )
    yield Stage(
        "report-robustness",
        "E3 per-day robustness report",
        ("reports.robustness",),
        robustness,
        _report("reports.robustness", "robustness", robustness, "run_robustness_report"),
        _never,
    )
    augmentation = ("models.psnet_hsi.p1", "ablations.A2")
    yield Stage(
        "report-augmentation",
        "A2 augmentation report",
        ("reports.augmentation",),
        augmentation,
        _report("reports.augmentation", "augmentation", augmentation, "run_augmentation_report"),
        _never,
    )
    channels = ("models.psnet_hsi.p1", "ablations.A3_snv", "ablations.A3_sg1")
    yield Stage(
        "report-channels",
        "A3 channel report",
        ("reports.channels",),
        channels,
        _report("reports.channels", "channels", channels, "run_channel_report"),
        _never,
    )


STAGES: tuple[Stage, ...] = tuple(_stages())
PRIMARY_OUTPUTS: tuple[str, ...] = tuple(o for s in STAGES for o in s.outputs)


# ----------------------------------------------------------------------------- planning


def _outputs_complete(values: dict[str, Any]) -> bool:
    for value in values.values():
        if value is None or value == PENDING:
            return False
        if isinstance(value, dict):
            if not is_done(Path(value["run"])):
                return False
        elif (
            isinstance(value, str) and ("/" in value or "\\" in value) and not is_done(Path(value))
        ):
            return False
    return True


def _still_valid(ctx: Context, stage: Stage, outputs: dict[str, Any]) -> bool:
    try:
        return stage.accepts(ctx, outputs)
    except (DataInBeefError, OSError, ValueError, KeyError, TypeError) as err:
        logger.debug("cannot verify %s: %s", stage.key, err)
        return False


def _status(
    ctx: Context, stage: Stage, recorded: dict[str, Any], adopt: dict[str, Any]
) -> StageStatus:
    current_inputs = {k: ctx.entries.get(k) for k in stage.inputs}
    mine = {k: ctx.entries[k] for k in stage.outputs if k in ctx.entries}
    if stage.key == "prepare":
        return StageStatus(stage, "run", "always verified (cheap when the cache is valid)", {})
    if len(mine) == len(stage.outputs) and _outputs_complete(mine):
        if recorded.get(stage.key) == current_inputs:
            # Reviews have no preset of their own; every other stage must still match its
            # preset, so a changed preset (e.g. ADR-0014 calibration) re-runs the stage.
            if stage.accepts is _never or _still_valid(ctx, stage, mine):
                return StageStatus(stage, "done", "complete and up to date", mine)
            reason = "its preset changed since it was made"
        else:
            reason = "inputs changed" if stage.key in recorded else "not made by this pipeline"
    else:
        reason = "not run yet" if not mine else "incomplete"
    offered = {k: adopt[k] for k in stage.outputs if k in adopt}
    if len(offered) == len(stage.outputs) and _outputs_complete(offered):
        try:
            if stage.accepts(ctx, offered):
                return StageStatus(stage, "adopt", "matches the current preset", offered)
        except (DataInBeefError, OSError, ValueError, KeyError, TypeError) as err:
            logger.debug("cannot adopt %s: %s", stage.key, err)
        reason = "offered run no longer matches the current preset or inputs"
    return StageStatus(stage, "rerun" if mine or offered else "run", reason, {})


def _load_state(state_dir: Path) -> dict[str, Any]:
    path = state_dir / "state.json"
    if not path.is_file():
        return {"entries": {}, "inputs": {}, "history": []}
    state: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return state


def _save_state(state_dir: Path, state: dict[str, Any]) -> None:
    writer = RunWriter(state_dir)
    writer.write_json("state.json", state)
    writer.write_json("manifest.json", nest_manifest(state["entries"]))


def _left_out(stage: Stage, options: PipelineOptions) -> bool:
    return stage.combined and not options.combined


def _not_selected(stage: Stage, options: PipelineOptions) -> bool:
    # The cheap catalogue/cache check always runs: every stage records its cache digest.
    if stage.key == "prepare":
        return False
    return _left_out(stage, options) or (options.only is not None and stage.key not in options.only)


FRESH_REASON = "fresh run requested"
LEFT_OUT_REASON = "combined model left out (--no-combined)"


def _starting_state(options: PipelineOptions) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the state to start from and, for a fresh run, the entries it replaces.

    A fresh run forgets the outputs of every selected stage (all stages without
    ``--only``), so each of them is trained again; nothing is deleted from ``runs/``.
    """
    state = _load_state(options.state_dir)
    if not options.fresh:
        return state, {}
    selected = {stage.key for stage in STAGES if not _not_selected(stage, options)}
    forgotten = {key for stage in STAGES if stage.key in selected for key in stage.outputs}
    if options.only is None:
        forgotten.add("report.full")
    replaced = {k: v for k, v in state["entries"].items() if k in forgotten}
    return (
        {
            "entries": {k: v for k, v in state["entries"].items() if k not in forgotten},
            "inputs": {k: v for k, v in state["inputs"].items() if k not in selected},
            "history": list(state["history"]),
        },
        replaced,
    )


def _fresh(status: StageStatus, options: PipelineOptions) -> StageStatus:
    if options.fresh and status.action in ("run", "rerun") and status.stage.key != "prepare":
        return StageStatus(status.stage, "run", FRESH_REASON, {})
    return status


def plan(paths: PathsConfig, config_dir: Path, options: PipelineOptions) -> list[StageStatus]:
    """Return the action each stage would take, without running anything.

    Stages downstream of a stage that will (re-)run are shown as re-running too,
    because their inputs will change. With ``options.only``, stages outside the
    selection that would (re-)run are shown as ``skip``, and so are the stages of the
    combined model when it is left out.
    """
    state, _ = _starting_state(options)
    ctx = Context(
        paths, config_dir, options.device, dict(state["entries"]), workers=options.workers
    )
    adopt = {} if options.fresh else flatten_manifest(options.adopt or {})
    statuses = []
    for stage in STAGES:
        if _left_out(stage, options):
            statuses.append(StageStatus(stage, "skip", LEFT_OUT_REASON, {}))
            continue
        status = _fresh(_status(ctx, stage, state["inputs"], adopt), options)
        if status.action in ("run", "rerun") and _not_selected(stage, options):
            status = StageStatus(stage, "skip", f"not selected ({status.reason})", {})
        if status.action in ("run", "rerun") and stage.key != "prepare":
            for key in stage.outputs:
                ctx.entries[key] = PENDING
        elif status.action == "adopt":
            ctx.entries.update(status.outputs)
        statuses.append(status)
    return statuses


def reuse_summary(paths: PathsConfig, config_dir: Path, options: PipelineOptions) -> ReuseSummary:
    """Count what reusing earlier results would save, to ask reuse-or-fresh (ADR-0017)."""
    from dataclasses import replace  # noqa: PLC0415

    statuses = [
        s
        for s in plan(paths, config_dir, replace(options, fresh=False))
        if s.stage.key != "prepare" and s.action != "skip"
    ]
    state_file = options.state_dir / "state.json"
    earlier = (
        time.strftime("%Y-%m-%d %H:%M", time.localtime(state_file.stat().st_mtime))
        if state_file.is_file()
        else None
    )
    to_run = sum(s.action in ("run", "rerun") for s in statuses)
    return ReuseSummary(earlier, to_run, len(statuses) - to_run, len(statuses))


def stage_keys() -> tuple[str, ...]:
    """Return every stage name, in execution order."""
    return tuple(stage.key for stage in STAGES)


def check_selection(statuses: list[StageStatus], only: frozenset[str]) -> None:
    """Reject a selection whose stages would read inputs that are missing or out of date.

    A selected stage may only run when every stage producing its inputs is up to date,
    adoptable, or selected as well; otherwise it would silently use stale results.
    """
    unknown = sorted(only - set(stage_keys()))
    if unknown:
        raise ConfigError(f"unknown stages {unknown}; see `status` for the stage names")
    producers = {key: status for status in statuses for key in status.stage.outputs}
    problems = []
    for status in statuses:
        if status.stage.key not in only or status.action not in ("run", "rerun"):
            continue
        for key in status.stage.inputs:
            producer = producers.get(key)
            if producer is not None and producer.action == "skip":
                problems.append(f"{status.stage.key} needs {producer.stage.key}")
    if problems:
        raise ConfigError(
            "these selected stages need stages that are out of date; select those too or run "
            "the whole project: " + "; ".join(sorted(set(problems)))
        )


# ----------------------------------------------------------------------------- execution


def active_runs(runs_dir: Path) -> list[Path]:
    """Return incomplete run directories that were written to in the last 15 minutes."""
    if not runs_dir.is_dir():
        return []
    now = time.time()
    active = []
    for run in runs_dir.iterdir():
        if not run.is_dir() or is_done(run) or run.name in ("splits",):
            continue
        newest = max((p.stat().st_mtime for p in run.rglob("*") if p.is_file()), default=0.0)
        if now - newest < _ACTIVE_SECONDS:
            active.append(run)
    return active


def _run_path(value: Any) -> Path | None:
    if isinstance(value, dict):
        value = value.get("run")
    if not isinstance(value, str) or value == PENDING or not ("/" in value or "\\" in value):
        return None
    return Path(value)


def _supersede(
    runs_dir: Path, previous: dict[str, Any], outputs: dict[str, Any], reason: str
) -> None:
    """Index every earlier run that a re-run stage replaced (known issue 14)."""
    for key, old in previous.items():
        before, after = _run_path(old), _run_path(outputs.get(key))
        if before is not None and before.is_dir() and before != after:
            record_superseded(runs_dir, before, f"{key}: {reason}", after)


_LADDER_KEYS = ("ladder", "confirmation_ladder", "confirmation", "final_models")


def _run_dirs(value: Any, runs_dir: Path) -> set[Path]:
    """Collect every run directory under ``runs_dir`` that a manifest value refers to."""
    found: set[Path] = set()
    if isinstance(value, dict):
        for item in value.values():
            found |= _run_dirs(item, runs_dir)
    elif isinstance(value, list):
        for item in value:
            found |= _run_dirs(item, runs_dir)
    elif isinstance(value, str) and ("/" in value or "\\" in value):
        path = Path(value).resolve()
        if path.parent == runs_dir.resolve() and path.is_dir():
            found.add(path)
    return found


def _supersede_ladder(runs_dir: Path, state_dir: Path, old_report: Path, new_report: Path) -> None:
    """Index the ladder runs of a replaced ladder state that the new state does not use."""
    old_state = state_dir / f"ladder-{old_report.name.removeprefix('full-report-')}"
    new_state = state_dir / f"ladder-{new_report.name.removeprefix('full-report-')}"
    try:
        old = json.loads((old_state / "manifest.json").read_text(encoding="utf-8"))
        new = json.loads((new_state / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    replaced = _run_dirs({k: old.get(k) for k in _LADDER_KEYS}, runs_dir)
    replaced |= _run_dirs(old.get("auxiliary", {}).get("attention_maps"), runs_dir)
    replaced |= _run_dirs(str(old_report), runs_dir)
    reason = f"ladder state {old_state.name} replaced by {new_state.name}"
    for run in sorted(replaced - _run_dirs(new, runs_dir)):
        record_superseded(runs_dir, run, reason, new_report)


def _archive_state(state_dir: Path) -> None:
    """Keep a copy of the state a fresh run starts over from."""
    state_file = state_dir / "state.json"
    if state_file.is_file():
        archive = state_dir / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        (archive / f"state-{stamp}.json").write_bytes(state_file.read_bytes())


def run_pipeline(  # noqa: PLR0912, PLR0915 - one ordered pass with selection, ladder and export
    paths: PathsConfig, config_dir: Path, options: PipelineOptions
) -> Path | None:
    """Run every stale stage, the ladder and report, then export everything to ``outputs/``.

    With ``options.only``, only the selected stages run (the catalogue/cache check always
    does), the ladder and report are skipped, and the selection must not depend on
    out-of-date stages (:func:`check_selection`).

    Returns
    -------
    Path or None
        The export folder with every figure and table, or ``None`` without export.
    """
    from data_in_beef.evaluation.export import export_outputs  # noqa: PLC0415
    from data_in_beef.experiments.complete import (  # noqa: PLC0415
        LADDER_RULES,
        run_remaining,
    )

    state_dir = options.state_dir
    busy = [p for p in active_runs(paths.runs_dir) if p.resolve() != state_dir.resolve()]
    if busy and not options.force:
        raise ConfigError(
            "another experiment appears to be running (recently modified, incomplete): "
            + ", ".join(p.name for p in busy)
            + ". Wait for it, or pass --force if it was interrupted."
        )
    left_out = {stage.key: stage.outputs for stage in STAGES if _left_out(stage, options)}
    if options.only is not None:
        if clash := sorted(options.only & set(left_out)):
            raise ConfigError(
                f"{clash} belong to the combined model, which --no-combined leaves out"
            )
        check_selection(plan(paths, config_dir, options), options.only)
    state, replaced = _starting_state(options)
    if options.fresh:
        _archive_state(state_dir)
        _save_state(state_dir, state)
        logger.info("fresh run: earlier results are not reused (state archived)")
    ctx = Context(
        paths, config_dir, options.device, dict(state["entries"]), workers=options.workers
    )
    adopt = {} if options.fresh else flatten_manifest(options.adopt or {})
    total = len(STAGES)
    for index, stage in enumerate(STAGES, start=1):
        if stage.key in left_out:
            logger.info("[%d/%d] %s: skipped (%s)", index, total, stage.key, LEFT_OUT_REASON)
            continue
        status = _fresh(_status(ctx, stage, state["inputs"], adopt), options)
        if status.action == "done":
            logger.info("[%d/%d] %s: up to date", index, total, stage.key)
            continue
        if status.action in ("run", "rerun") and _not_selected(stage, options):
            logger.info("[%d/%d] %s: skipped (not selected)", index, total, stage.key)
            continue
        if status.action == "adopt":
            logger.info("[%d/%d] %s: adopted (%s)", index, total, stage.key, status.reason)
            outputs = status.outputs
        else:
            logger.info("[%d/%d] %s: running (%s)", index, total, stage.key, status.reason)
            started = time.perf_counter()
            previous = {
                k: ctx.entries.get(k) or adopt.get(k) or replaced.get(k) for k in stage.outputs
            }
            outputs = stage.execute(ctx)
            _supersede(paths.runs_dir, previous, outputs, status.reason)
            state["history"].append(
                {
                    "stage": stage.key,
                    "outputs": outputs,
                    "seconds": round(time.perf_counter() - started, 1),
                    "reason": status.reason,
                }
            )
        missing = set(stage.outputs) - set(outputs)
        if missing:
            raise ConfigError(f"stage {stage.key} did not produce {sorted(missing)}")
        ctx.entries.update(outputs)
        state["entries"] = ctx.entries
        state["inputs"][stage.key] = {k: ctx.entries.get(k) for k in stage.inputs}
        _save_state(state_dir, state)
    # Results of an earlier run with the combined model stay in the state, not in this report.
    omitted = {key for outputs in left_out.values() for key in outputs}
    manifest = nest_manifest({k: v for k, v in ctx.entries.items() if k not in omitted})
    if not options.fresh and options.adopt and options.adopt.get("r1_execution"):
        manifest["r1_execution"] = options.adopt["r1_execution"]
    report: Path | None = None
    if options.ladder and options.only is None:
        primary = {
            k: ctx.entries[k]
            for k in PRIMARY_OUTPUTS
            if not k.startswith("reports.") and k not in omitted
        }
        tag = _digest(
            {"primary": primary, "r1": manifest.get("r1_execution"), "rules": LADDER_RULES}
        )[:12]
        logger.info("ladder, confirmation, final models and full report (state %s)", tag)
        report = run_remaining(
            paths,
            {k: v for k, v in manifest.items() if k != "reports"},
            state_dir / f"ladder-{tag}",
            paths.runs_dir / f"full-report-{tag}",
            device=options.device,
            config_dir=config_dir,
            workers=options.workers,
            reuse=not options.fresh,
        )
        previous_report = ctx.entries.get("report.full") or replaced.get("report.full")
        if isinstance(previous_report, str) and Path(previous_report).resolve() != report.resolve():
            _supersede_ladder(paths.runs_dir, state_dir, Path(previous_report), report)
        ctx.entries["report.full"] = str(report)
        state["entries"] = ctx.entries
        _save_state(state_dir, state)
    if not options.export:
        return None
    destination = export_outputs(
        manifest,
        options.outputs_dir,
        report=report,
        reports={
            k.removeprefix("reports."): Path(v)
            for k, v in ctx.entries.items()
            if k.startswith("reports.")
        },
    )
    logger.info("exported every figure and table to %s", destination)
    return destination


def adopt_manifest(path: Path | None) -> dict[str, Any] | None:
    """Read an ``--adopt`` manifest, or return ``None``."""
    return None if path is None else read_yaml(path)
