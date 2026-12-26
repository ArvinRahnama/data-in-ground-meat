"""Command-line interface: argument parsing and dispatch to the experiment entry points.

Every sub-command of the specification (``documentation/06-software-architecture.md``,
section 9) is registered here. A command without a handler is specified but not implemented
yet: it exits with ``EXIT_NOT_IMPLEMENTED`` and names the milestone that delivers it
(``documentation/08-implementation-plan.md``).

``full-run`` runs the whole project end to end and resumes where it stopped; before it
starts, it asks whether to reuse earlier results or start a fresh run (``--reuse`` or
``--fresh`` answer in advance, ADR-0017). ``status`` shows what it would do; ``export``
copies every figure and table into ``outputs/``.
Without a command, an interactive terminal opens the arrow-key menu (:mod:`.menu`).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from data_in_beef import __version__
from data_in_beef.config import (
    AggregationConfig,
    AuditConfig,
    BaselineConfig,
    PathsConfig,
    PSNetConfig,
    from_mapping,
    load_paths,
    read_yaml,
)
from data_in_beef.errors import ConfigError, DataInBeefError
from data_in_beef.utils.logging_setup import LOG_LEVELS, configure_logging

if TYPE_CHECKING:
    from data_in_beef.experiments.pipeline import PipelineOptions, StageStatus

__all__ = [
    "COMMANDS",
    "DEFAULT_PATHS_FILE",
    "EXIT_FAILURE",
    "EXIT_NOT_IMPLEMENTED",
    "EXIT_OK",
    "Command",
    "build_parser",
    "main",
]

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
# argparse already uses exit code 2 for usage errors.
EXIT_NOT_IMPLEMENTED = 3
DEFAULT_PATHS_FILE = Path("configs/paths.yaml")
DEFAULT_CONFIG_DIR = Path("configs")
DEFAULT_STATE_DIR = Path("runs/full-run")
DEFAULT_OUTPUTS_DIR = Path("outputs")
# Commands that can run for hours: they keep the computer awake and run at full speed.
LONG_RUNNING = frozenset({"full-run", "evaluate", "sensitivity", "train-final", "audit", "menu"})
# Native threads of the main process; PSNet speed does not improve beyond this (issue 10).
MAIN_PROCESS_THREADS = 4

PROTOCOLS = ("p1", "p2", "p3")
DEVICES = ("auto", "cuda", "cpu")
FUSION_WEIGHTS = ("equal", "inner")

Handler = Callable[[argparse.Namespace], int]
ArgumentSetup = Callable[[argparse.ArgumentParser], None]


@dataclass(frozen=True, slots=True)
class Command:
    """One sub-command of the command-line interface.

    Attributes
    ----------
    name : str
        Sub-command name as typed on the command line.
    help : str
        One-line description shown by ``--help``.
    milestone : str
        Implementation-plan milestone that delivers the command.
    add_arguments : callable
        Registers the command's options on its sub-parser.
    handler : callable or None
        Runs the command and returns the process exit code; ``None`` while the command is not
        implemented yet.
    """

    name: str
    help: str
    milestone: str
    add_arguments: ArgumentSetup
    handler: Handler | None = None


def _config_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the experiment configuration option."""
    parser.add_argument(
        "--config", type=Path, required=True, metavar="YAML", help="experiment configuration file"
    )


def _data_root_argument(parser: argparse.ArgumentParser) -> None:
    """Register the dataset-root override."""
    parser.add_argument(
        "--data-root",
        type=Path,
        metavar="DIR",
        help="dataset root (default: the paths file, overridden by DIB_DATA_ROOT)",
    )


def _catalog_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``catalog``."""
    _data_root_argument(parser)
    parser.add_argument(
        "--skip-real-checks",
        action="store_true",
        help="skip the checks specific to the real dataset (for other or synthetic datasets)",
    )


def _cache_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``cache``."""
    _data_root_argument(parser)
    parser.add_argument(
        "--force", action="store_true", help="rebuild the caches even if valid ones exist"
    )


def _paths(args: argparse.Namespace) -> PathsConfig:
    """Load the paths configuration and apply a ``--data-root`` override."""
    paths = load_paths(args.paths)
    data_root: Path | None = getattr(args, "data_root", None)
    if data_root is not None:
        paths = dataclasses.replace(paths, data_root=data_root.resolve())
    return paths


def _handle_catalog(args: argparse.Namespace) -> int:
    """Run ``catalog``."""
    from data_in_beef.experiments.prepare import run_catalog  # noqa: PLC0415 - keep --help fast

    catalog = run_catalog(_paths(args), check_real_dataset=not args.skip_real_checks)
    print(f"catalogue: {len(catalog)} patties, {sum(catalog.n_pixels)} pixels")
    return EXIT_OK


def _handle_cache(args: argparse.Namespace) -> int:
    """Run ``cache``."""
    from data_in_beef.experiments.prepare import run_cache  # noqa: PLC0415 - keep --help fast

    cache = run_cache(_paths(args), force=args.force)
    print(
        f"cache: {cache.manifest['n_patties']} patties, {cache.manifest['n_pixels']} pixels, "
        f"{cache.manifest['n_scans']} scans in {cache.root}"
    )
    return EXIT_OK


def _handle_audit(args: argparse.Namespace) -> int:
    """Run the E0 acquisition-day confound audit."""
    from data_in_beef.experiments.audit import run_audit  # noqa: PLC0415 - keep --help fast

    config = from_mapping(AuditConfig, read_yaml(args.config), where=str(args.config))
    path = run_audit(_paths(args), config, log_level=args.log_level)
    print(f"audit: {path / 'audit_report.md'}")
    return EXIT_OK


def _splits_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``splits``."""
    parser.add_argument(
        "--protocol", choices=PROTOCOLS, required=True, help="split protocol (05 section 4)"
    )


def _evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``evaluate``."""
    _config_arguments(parser)
    parser.add_argument(
        "--permutation-control", action="store_true", help="E7: permuted labels on P1 repeat 0"
    )
    parser.add_argument(
        "--protocol", choices=PROTOCOLS, required=True, help="split protocol (05 section 4)"
    )
    parser.add_argument(
        "--repeats", type=int, metavar="N", help="evaluate only the first N repeats of P1"
    )
    parser.add_argument(
        "--device", choices=DEVICES, default="auto", help="compute device (default: auto)"
    )
    parser.add_argument(
        "--reference-run", type=Path, help="completed PSNet P1 run for aggregation ablation A5"
    )
    _workers_argument(parser)


def _workers(value: str) -> int | str:
    """Parse ``--workers``: ``auto`` or a positive number of parallel fold processes."""
    if value == "auto":
        return value
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("use 'auto' or a positive integer")
    return int(value)


def _workers_argument(parser: argparse.ArgumentParser) -> None:
    """Register ``--workers``."""
    parser.add_argument(
        "--workers",
        type=_workers,
        default="auto",
        metavar="N|auto",
        help="parallel fold processes (default: auto; 6 on a GPU, a quarter of the CPUs "
        "otherwise; 1 runs every fold in this process)",
    )


def _handle_evaluate(args: argparse.Namespace) -> int:
    """Run a configured model on saved patty folds."""
    from data_in_beef.experiments.baselines import run_baselines  # noqa: PLC0415

    raw = read_yaml(args.config)
    if raw.get("model") == "psnet_aggregation":
        return _handle_aggregation(args, raw)
    if args.reference_run is not None:
        raise DataInBeefError("--reference-run is only valid for the A5 aggregation configuration")
    if raw.get("model") == "psnet":
        from data_in_beef.experiments.psnet import run_psnet  # noqa: PLC0415

        psnet_config = from_mapping(PSNetConfig, raw, where=str(args.config))
        run = run_psnet(
            _paths(args),
            psnet_config,
            args.protocol,
            device=args.device,
            repeats=args.repeats,
            permutation_control=args.permutation_control,
            log_level=args.log_level,
            workers=args.workers,
        )
        print(f"evaluation: {run}")
        return EXIT_OK
    if args.device == "cuda":
        raise DataInBeefError("chemometric baselines run on CPU; use --device cpu or auto")
    config = from_mapping(BaselineConfig, raw, where=str(args.config))
    runs = run_baselines(
        _paths(args),
        config,
        args.protocol,
        repeats=args.repeats,
        permutation_control=args.permutation_control,
        log_level=args.log_level,
        workers=args.workers,
    )
    for run in runs:
        print(f"evaluation: {run}")
    return EXIT_OK


def _handle_aggregation(args: argparse.Namespace, raw: dict[str, object]) -> int:
    """Replay the three A5 aggregation rules on a complete P1 reference."""
    from data_in_beef.experiments.aggregation import run_aggregation  # noqa: PLC0415

    if (
        args.reference_run is None
        or args.protocol != "p1"
        or args.permutation_control
        or args.repeats is not None
    ):
        raise DataInBeefError("A5 requires --reference-run, P1, and all unpermuted repeats")
    config = from_mapping(AggregationConfig, raw, where=str(args.config))
    run = run_aggregation(_paths(args), config, args.reference_run, device=args.device)
    print(f"aggregation ablation: {run}")
    return EXIT_OK


def _sensitivity_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the fixed inner-only sensitivity options."""
    _config_arguments(parser)
    parser.add_argument("--device", choices=DEVICES, default="auto")


def _handle_sensitivity(args: argparse.Namespace) -> int:
    """Run S1 on the five inner folds of P1 repeat zero."""
    from data_in_beef.experiments.sensitivity import run_sensitivity  # noqa: PLC0415

    config = from_mapping(PSNetConfig, read_yaml(args.config))
    print(f"sensitivity: {run_sensitivity(_paths(args), config, args.device)}")
    return EXIT_OK


def _pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the pipeline state, adoption manifest and configuration directory."""
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE_DIR,
        metavar="DIR",
        help=f"pipeline progress directory (default: {DEFAULT_STATE_DIR.as_posix()})",
    )
    parser.add_argument(
        "--adopt",
        type=Path,
        metavar="YAML",
        help="manifest of completed runs to reuse when they still match the current presets "
        "(e.g. configs/full_run.yaml); runs that no longer match are re-run",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        metavar="DIR",
        help=f"experiment presets (default: {DEFAULT_CONFIG_DIR.as_posix()})",
    )
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument(
        "--reuse",
        action="store_true",
        help="reuse earlier results that are still valid: only missing or outdated stages and "
        "ladder runs are trained (answers the reuse-or-fresh question in advance)",
    )
    reuse.add_argument(
        "--fresh",
        action="store_true",
        help="reuse nothing: every (selected) stage and every ladder run is trained again; "
        "earlier runs stay in runs/ and are marked old",
    )
    parser.add_argument(
        "--no-combined",
        action="store_true",
        help="leave out PSNet-19 and the combined model (B1 type, PSNet-19 level, B3 steering), "
        "which are part of the full run by default",
    )


def _full_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``full-run``."""
    _pipeline_arguments(parser)
    parser.add_argument(
        "--device", choices=DEVICES, default="auto", help="compute device (default: auto)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        metavar="DIR",
        help=f"root of the figure/table exports (default: {DEFAULT_OUTPUTS_DIR.as_posix()})",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="only show which stages would run, then exit"
    )
    parser.add_argument(
        "--no-ladder",
        action="store_true",
        help="stop after the primary evidence: no ladder, confirmation, final models or report",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="start even if another experiment appears to be running",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="STAGE",
        help="run only these stages (names as shown by `status`); skips the ladder and report",
    )
    parser.add_argument(
        "--no-export", action="store_true", help="do not export figures and tables at the end"
    )
    _workers_argument(parser)


def _pipeline_options(args: argparse.Namespace) -> PipelineOptions:
    """Build pipeline options from parsed arguments."""
    from data_in_beef.experiments.pipeline import PipelineOptions  # noqa: PLC0415

    adopt = read_yaml(args.adopt) if args.adopt is not None else None
    return PipelineOptions(
        state_dir=args.state,
        outputs_dir=getattr(args, "out", DEFAULT_OUTPUTS_DIR),
        adopt=adopt,
        device=getattr(args, "device", "auto"),
        ladder=not getattr(args, "no_ladder", False),
        force=getattr(args, "force", False),
        only=frozenset(args.only) if getattr(args, "only", None) else None,
        export=not getattr(args, "no_export", False),
        workers=getattr(args, "workers", "auto"),
        fresh=getattr(args, "fresh", False),
        combined=not getattr(args, "no_combined", False),
    )


def _print_plan(statuses: Sequence[StageStatus]) -> None:
    """Print one line per pipeline stage and a summary of the planned actions."""
    width = max(len(s.stage.key) for s in statuses)
    print(f"{'#':>3}  {'stage':{width}}  {'action':7}  reason")
    for index, status in enumerate(statuses, start=1):
        print(f"{index:3d}  {status.stage.key:{width}}  {status.action:7}  {status.reason}")
    counts: dict[str, int] = {}
    for status in statuses:
        counts[status.action] = counts.get(status.action, 0) + 1
    print("summary: " + ", ".join(f"{n} {a}" for a, n in sorted(counts.items())))
    print(
        "after these stages: ladder (if triggered), confirmation, final models, full report, export"
    )


def _ask_fresh(args: argparse.Namespace, options: PipelineOptions) -> bool | None:
    """Ask whether to start fresh; ``None`` means the user cancelled (ADR-0017)."""
    from data_in_beef.experiments.pipeline import reuse_summary  # noqa: PLC0415

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ConfigError(
            "full-run asks whether to reuse earlier results; without a terminal, "
            "answer in advance with --reuse or --fresh"
        )
    summary = reuse_summary(_paths(args), args.config_dir, options)
    earlier, reuse, fresh = summary.describe(selected=options.only is not None)
    print(earlier)
    print(f"  1) Reuse earlier results: {reuse}")
    print(f"  2) Fresh run: {fresh}")
    while True:
        try:
            answer = input("Reuse earlier results? [1 = reuse, 2 = fresh, q = cancel]: ")
        except EOFError:
            return None
        answer = answer.strip().lower()
        if answer in ("1", "r", "reuse", "y", "yes"):
            return False
        if answer in ("2", "f", "fresh"):
            return True
        if answer in ("q", "quit", "cancel"):
            return None


def _handle_full_run(args: argparse.Namespace) -> int:
    """Run (or resume) the whole project and export every figure and table."""
    from data_in_beef.experiments.pipeline import plan, run_pipeline  # noqa: PLC0415

    options = _pipeline_options(args)
    if options.fresh and options.adopt is not None:
        raise ConfigError("--adopt offers earlier runs for reuse; it cannot be used with --fresh")
    if args.dry_run:
        _print_plan(plan(_paths(args), args.config_dir, options))
        return EXIT_OK
    if not (args.reuse or args.fresh):
        fresh = _ask_fresh(args, options)
        if fresh is None:
            print("cancelled; nothing was run")
            return EXIT_OK
        options = dataclasses.replace(options, fresh=fresh, adopt=None if fresh else options.adopt)
    destination = run_pipeline(_paths(args), args.config_dir, options)
    done = "selected stages complete" if options.only else "full run complete"
    if destination is None:
        print(f"{done}; nothing exported (--no-export)")
    else:
        print(f"{done}; every figure and table is in {destination}")
    return EXIT_OK


def _menu_arguments(parser: argparse.ArgumentParser) -> None:
    """``menu`` has no options of its own; the global ``--paths`` still applies."""


def _handle_menu(args: argparse.Namespace) -> int:
    """Open the interactive arrow-key menu."""
    from data_in_beef.menu import run_menu  # noqa: PLC0415

    base = [] if args.paths == DEFAULT_PATHS_FILE else ["--paths", str(args.paths)]
    if args.log_level != "INFO":
        base += ["--log-level", args.log_level]
    return run_menu(
        main,
        _paths(args),
        base_args=base,
        config_dir=DEFAULT_CONFIG_DIR,
        outputs_dir=DEFAULT_OUTPUTS_DIR,
        state_dir=DEFAULT_STATE_DIR,
    )


def _handle_status(args: argparse.Namespace) -> int:
    """Show which pipeline stages are done, adoptable or still to run."""
    from data_in_beef.experiments.pipeline import plan  # noqa: PLC0415

    _print_plan(plan(_paths(args), args.config_dir, _pipeline_options(args)))
    return EXIT_OK


def _export_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``export``."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE_DIR,
        metavar="DIR",
        help=f"export the runs of a pipeline state (default: {DEFAULT_STATE_DIR.as_posix()})",
    )
    source.add_argument(
        "--manifest", type=Path, metavar="YAML", help="export the runs listed in a manifest"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        metavar="DIR",
        help=f"root of the exports (default: {DEFAULT_OUTPUTS_DIR.as_posix()})",
    )
    parser.add_argument("--name", default="export", help="suffix of the new export folder")


def _handle_export(args: argparse.Namespace) -> int:
    """Copy and draw every figure and table of completed runs into a new export folder."""
    from data_in_beef.experiments.outputs import (  # noqa: PLC0415
        export_from_manifest,
        export_from_state,
    )

    destination = (
        export_from_manifest(read_yaml(args.manifest), args.out, args.name)
        if args.manifest is not None
        else export_from_state(args.state, args.out, args.name)
    )
    print(f"export: {destination}")
    return EXIT_OK


def _plots_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``plots``."""
    parser.add_argument("runs", type=Path, nargs="+", metavar="RUN", help="run directories")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR / "plots",
        metavar="DIR",
        help="output root; each run gets <DIR>/<run name>/ (default: outputs/plots)",
    )


def _handle_plots(args: argparse.Namespace) -> int:
    """Draw the figures supported by each run's saved files."""
    from data_in_beef.experiments.outputs import plot_runs  # noqa: PLC0415

    for run, count in plot_runs(args.runs, args.out).items():
        print(f"{run.name}: {count} figures in {args.out / run.name}")
    return EXIT_OK


def _runs_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``runs``."""
    parser.add_argument("--filter", metavar="TEXT", help="only runs whose name contains TEXT")
    parser.add_argument("--all", action="store_true", help="include incomplete runs")


def _handle_runs(args: argparse.Namespace) -> int:
    """List run directories with their status and headline metrics."""
    from data_in_beef.experiments.outputs import list_runs  # noqa: PLC0415

    runs = list_runs(_paths(args).runs_dir, contains=args.filter, include_incomplete=args.all)
    print(f"{'run':58}  {'done':4}  {'T1 bal.acc':>10}  {'T2 RMSE':>7}  {'T3 F1':>6}")
    for run in runs:
        cells = [
            f"{run.metrics[k]:.3f}" if k in run.metrics else ""
            for k in ("t1_balanced_accuracy", "t2_rmse", "t3_macro_f1")
        ]
        done = "old" if run.superseded else "yes" if run.done else "no"
        print(f"{run.name:58}  {done:4}  {cells[0]:>10}  {cells[1]:>7}  {cells[2]:>6}")
    print(f"{len(runs)} runs (done: old = superseded, see runs/superseded.json)")
    return EXIT_OK


def _doctor_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``doctor``."""
    _data_root_argument(parser)


def _handle_doctor(args: argparse.Namespace) -> int:
    """Check the Python environment, GPU, dataset, cache and output folders."""
    from data_in_beef.experiments.outputs import environment_checks  # noqa: PLC0415

    checks = environment_checks(_paths(args), DEFAULT_OUTPUTS_DIR)
    marks = {"ok": "ok", "warn": "--", "fail": "!!"}
    for check in checks:
        print(f"[{marks[check.status]}] {check.label:14} {check.detail}")
    failures = sum(check.status == "fail" for check in checks)
    print("all required checks passed" if failures == 0 else f"{failures} problem(s) found")
    return EXIT_OK if failures == 0 else EXIT_FAILURE


def _predict_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``predict``."""
    parser.add_argument(
        "--model", type=Path, required=True, metavar="PATH", help="saved model file"
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--codes", nargs="+", metavar="CODE", help="patty codes, e.g. 20304")
    target.add_argument("--all", action="store_true", help="predict all 240 patties")
    parser.add_argument("--device", choices=DEVICES, default="auto", help="compute device")


def _final_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the configuration and P1 reference for final all-patty fitting."""
    _config_arguments(parser)
    _run_arguments(parser)
    parser.add_argument("--device", choices=DEVICES, default="auto", help="compute device")


def _handle_final(args: argparse.Namespace) -> int:
    """Fit the final model using the median best epoch of a completed P1 run."""
    from data_in_beef.experiments.final import run_final  # noqa: PLC0415

    config = from_mapping(PSNetConfig, read_yaml(args.config), where=str(args.config))
    run = run_final(_paths(args), config, args.run, device=args.device, log_level=args.log_level)
    print(f"final model: {run / 'model.pt'}")
    return EXIT_OK


def _handle_predict(args: argparse.Namespace) -> int:
    """Write decisions from a saved checkpoint."""
    from data_in_beef.experiments.final import run_predict  # noqa: PLC0415

    run = run_predict(_paths(args), args.model, args.codes, device=args.device)
    print(f"predictions: {run / 'predictions.csv'}")
    return EXIT_OK


def _run_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the completed-run option."""
    parser.add_argument(
        "--run", type=Path, required=True, metavar="DIR", help="completed run directory"
    )


def _maps_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``maps``."""
    _run_arguments(parser)
    parser.add_argument("--device", choices=DEVICES, default="auto", help="R3 replay device")
    parser.add_argument(
        "--codes", nargs="+", metavar="CODE", help="patty codes to render (default: all)"
    )


def _handle_maps(args: argparse.Namespace) -> int:
    """Render verified out-of-fold chemical maps."""
    from data_in_beef.experiments.interpret import run_maps  # noqa: PLC0415

    print(f"maps: {run_maps(_paths(args), args.run, args.codes, device=args.device)}")
    return EXIT_OK


def _importance_arguments(parser: argparse.ArgumentParser) -> None:
    """Register a completed run and the replay compute device."""
    _run_arguments(parser)
    parser.add_argument("--device", choices=DEVICES, default="auto")


def _handle_importance(args: argparse.Namespace) -> int:
    """Compute held-out wavelength occlusion curves."""
    from data_in_beef.experiments.interpret import run_importance  # noqa: PLC0415

    print(f"importance: {run_importance(_paths(args), args.run, args.device)}")
    return EXIT_OK


def _fuse_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``fuse``."""
    parser.add_argument("run_a", type=Path, metavar="RUN_A", help="first completed run")
    parser.add_argument(
        "run_b", type=Path, metavar="RUN_B", help="second run with identical splits"
    )
    parser.add_argument(
        "--weights",
        choices=FUSION_WEIGHTS,
        default="equal",
        help="equal weights, or weights tuned on inner validation (default: equal)",
    )


def _handle_fuse(args: argparse.Namespace) -> int:
    """Combine paired completed runs using the specified validation rule."""
    from data_in_beef.experiments.fuse import run_fusion  # noqa: PLC0415

    print(f"fusion: {run_fusion(_paths(args), args.run_a, args.run_b, args.weights)}")
    return EXIT_OK


def _level_width(value: str) -> float | str | None:
    """Parse ``--level-width``: ``none``, ``inner`` or a positive width in % w/w."""
    if value in ("none", "inner"):
        return None if value == "none" else value
    try:
        width = float(value)
    except ValueError:
        width = 0.0
    if not 0 < width < float("inf"):
        raise argparse.ArgumentTypeError("use 'none', 'inner' or a positive number")
    return width


def _combine_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``combine``."""
    parser.add_argument(
        "--type-run", type=Path, required=True, metavar="RUN", help="run that names the protein"
    )
    parser.add_argument(
        "--level-run",
        type=Path,
        required=True,
        nargs="+",
        metavar="RUN",
        help="PSNet-19 run that names the level; of several, the best on inner validation is used",
    )
    parser.add_argument(
        "--level-width",
        type=_level_width,
        default=None,
        metavar="none|inner|PCT",
        help="steer the level with the type run's regressed level: a width in %% w/w, or "
        "'inner' to choose it on inner validation (default: none)",
    )


def _handle_combine(args: argparse.Namespace) -> int:
    """Join the type of one run with the level classes of another."""
    from data_in_beef.experiments.combine import run_combination  # noqa: PLC0415

    run = run_combination(_paths(args), args.type_run, args.level_run, level_width=args.level_width)
    print(f"combined: {run}")
    return EXIT_OK


def _report_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``report``."""
    parser.add_argument(
        "runs", type=Path, nargs="*", metavar="RUN", help="completed run directories"
    )
    parser.add_argument("--manifest", type=Path, help="explicit YAML manifest for the full report")
    parser.add_argument(
        "--section",
        choices=("all", "robustness", "augmentation", "channels"),
        default="all",
        help="robustness: E3; augmentation: A2; channels: A3; all: full report (M10)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="new output directory (required for a report section)",
    )


def _handle_report(args: argparse.Namespace) -> int:
    """Write the available report section, leaving the full M10 report explicit."""
    if args.out is None:
        logger.error("--out is required for a report section")
        return EXIT_FAILURE
    if args.section == "all":
        if args.manifest is None or args.runs:
            logger.error("the full report requires --manifest and --out")
            return EXIT_FAILURE
        from data_in_beef.experiments.report import run_full_report  # noqa: PLC0415

        run_full_report(read_yaml(args.manifest), args.out)
        print(f"Full report: {args.out / 'README.md'}")
        return EXIT_OK
    from data_in_beef.experiments.report import (  # noqa: PLC0415
        run_augmentation_report,
        run_channel_report,
        run_robustness_report,
    )

    if args.section == "augmentation":
        run_augmentation_report(args.runs, args.out)
    elif args.section == "channels":
        run_channel_report(args.runs, args.out)
    else:
        run_robustness_report(args.runs, args.out)
    print(f"{args.section.capitalize()} report: {args.out}")
    return EXIT_OK


def _handle_splits(args: argparse.Namespace) -> int:
    """Run ``splits``: print the size and training-class counts of every fold."""
    from data_in_beef.experiments.prepare import run_splits  # noqa: PLC0415 - keep --help fast

    folds, catalog = run_splits(_paths(args), args.protocol)
    print(f"{len(folds)} folds of protocol {args.protocol}")
    print("fold          train  val  test  training patties per type (C/PP/SP/CP)")
    for fold in folds:
        types = [catalog.patty(code).protein.label for code in fold.train]
        counts = "/".join(str(types.count(label)) for label in ("C", "PP", "SP", "CP"))
        print(
            f"{fold.key:12s} {len(fold.train):6d} {len(fold.val):4d} {len(fold.test):5d}  {counts}"
        )
    return EXIT_OK


COMMANDS: tuple[Command, ...] = (
    Command("menu", "open the interactive menu (also: no command in a terminal)", "M10",
            _menu_arguments, _handle_menu),
    Command("full-run", "run the whole project end to end (resumable) and export all figures",
            "M10", _full_run_arguments, _handle_full_run),
    Command("status", "show which full-run stages are done, adoptable or still to run", "M10",
            _pipeline_arguments, _handle_status),
    Command("export", "copy every figure and table of completed runs into outputs/", "M10",
            _export_arguments, _handle_export),
    Command("plots", "draw the figures of one or more completed runs", "M10",
            _plots_arguments, _handle_plots),
    Command("runs", "list run directories with their status and headline metrics", "M10",
            _runs_arguments, _handle_runs),
    Command("doctor", "check the environment, GPU, dataset and cache", "M0",
            _doctor_arguments, _handle_doctor),
    Command("sensitivity", "run inner-validation hyperparameter sensitivity", "M7",
            _sensitivity_arguments, _handle_sensitivity),
    Command("catalog", "index the 240 patties and validate the dataset layout", "M1",
            _catalog_arguments, _handle_catalog),
    Command("cache", "build the HSI pixel cache and the microNIR scan cache", "M1",
            _cache_arguments, _handle_cache),
    Command("splits", "write the folds of a protocol for inspection", "M2", _splits_arguments,
            _handle_splits),
    Command("audit", "run the acquisition-day confound audit (E0)", "M4",
            _config_arguments, _handle_audit),
    Command("evaluate", "evaluate a model configuration over a split protocol", "M3",
            _evaluate_arguments, _handle_evaluate),
    Command("train-final", "train the final model on all 240 patties", "M6", _final_arguments,
            _handle_final),
    Command("predict", "predict patties with a saved model", "M6", _predict_arguments,
            _handle_predict),
    Command("importance", "compute band importance for a completed run", "M8",
            _importance_arguments, _handle_importance),
    Command("maps", "render chemical maps from a completed run", "M8",
            _maps_arguments, _handle_maps),
    Command("fuse", "fuse or stack two completed runs with identical splits", "M9",
            _fuse_arguments, _handle_fuse),
    Command("combine", "join the protein type of one run with the level classes of another", "M12",
            _combine_arguments, _handle_combine),
    Command("report", "build tables, figures, hypothesis tests and targets across runs", "M10",
            _report_arguments, _handle_report),
)  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one sub-parser per command.

    Returns
    -------
    argparse.ArgumentParser
        Parser whose namespace carries the selected :class:`Command` as ``command_spec``.
    """
    parser = argparse.ArgumentParser(
        prog="python -m data_in_beef",
        description="Detection and classification of plant proteins added to beef patties.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level", choices=LOG_LEVELS, default="INFO", help="logging verbosity (default: INFO)"
    )
    parser.add_argument(
        "--paths",
        type=Path,
        default=DEFAULT_PATHS_FILE,
        metavar="YAML",
        help=f"paths configuration (default: {DEFAULT_PATHS_FILE.as_posix()})",
    )
    subparsers = parser.add_subparsers(title="commands", dest="command", metavar="COMMAND")
    for command in COMMANDS:
        sub = subparsers.add_parser(command.name, help=command.help, description=command.help)
        command.add_arguments(sub)
        sub.set_defaults(command_spec=command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name. ``None`` reads them from ``sys.argv``.

    Returns
    -------
    int
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    if args.command is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            parser.error("a command is required (run it in a terminal to get the menu)")
        args.command_spec = next(c for c in COMMANDS if c.name == "menu")
    command: Command = args.command_spec
    if command.handler is None:
        logger.error(
            "command '%s' is specified but not implemented yet; it is delivered in milestone %s "
            "(see documentation/08-implementation-plan.md)",
            command.name,
            command.milestone,
        )
        return EXIT_NOT_IMPLEMENTED
    try:
        if command.name in LONG_RUNNING:
            from data_in_beef.utils.runtime import keep_awake, prepare_process  # noqa: PLC0415

            prepare_process(MAIN_PROCESS_THREADS)
            with keep_awake():
                return command.handler(args)
        return command.handler(args)
    except DataInBeefError as err:
        logger.error("%s: %s", type(err).__name__, err)
        return EXIT_FAILURE
