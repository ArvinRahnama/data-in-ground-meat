"""Command-line interface: argument parsing and dispatch to the experiment entry points.

Every sub-command of the specification (``documentation/06-software-architecture.md``,
section 9) is registered here. A command without a handler is specified but not implemented
yet: it exits with ``EXIT_NOT_IMPLEMENTED`` and names the milestone that delivers it
(``documentation/08-implementation-plan.md``).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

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
from data_in_beef.errors import DataInBeefError
from data_in_beef.utils.logging_setup import LOG_LEVELS, configure_logging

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


def _full_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Register resumable remaining-workflow inputs."""
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True, help="workflow progress directory")
    parser.add_argument("--out", type=Path, required=True, help="new final report directory")
    parser.add_argument("--device", choices=DEVICES, default="auto")


def _handle_full_run(args: argparse.Namespace) -> int:
    """Finish the fixed ladder, fresh confirmation, final fitting and report."""
    from data_in_beef.experiments.complete import run_remaining  # noqa: PLC0415

    out = run_remaining(
        _paths(args), read_yaml(args.manifest), args.state, args.out, device=args.device
    )
    print(f"Completed full evaluation: {out}")
    return EXIT_OK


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
    Command("full-run", "complete the fixed ladder, confirmation and final report", "M10",
            _full_run_arguments, _handle_full_run),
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
    subparsers = parser.add_subparsers(
        title="commands", dest="command", required=True, metavar="COMMAND"
    )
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
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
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
        return command.handler(args)
    except DataInBeefError as err:
        logger.error("%s: %s", type(err).__name__, err)
        return EXIT_FAILURE
