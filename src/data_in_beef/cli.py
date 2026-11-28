"""Command-line interface: argument parsing and dispatch to the experiment entry points.

Every sub-command of the specification (``documentation/06-software-architecture.md``,
section 9) is registered here. A command without a handler is specified but not implemented
yet: it exits with ``EXIT_NOT_IMPLEMENTED`` and names the milestone that delivers it
(``documentation/08-implementation-plan.md``).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from data_in_beef import __version__
from data_in_beef.utils.logging_setup import LOG_LEVELS, configure_logging

__all__ = [
    "COMMANDS",
    "EXIT_NOT_IMPLEMENTED",
    "EXIT_OK",
    "Command",
    "build_parser",
    "main",
]

logger = logging.getLogger(__name__)

EXIT_OK = 0
# argparse already uses exit code 2 for usage errors.
EXIT_NOT_IMPLEMENTED = 3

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


def _catalog_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``catalog``."""
    parser.add_argument(
        "--data-root",
        type=Path,
        metavar="DIR",
        help="dataset root (default: configs/paths.yaml, overridden by DIB_DATA_ROOT)",
    )


def _cache_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``cache``."""
    parser.add_argument(
        "--force", action="store_true", help="rebuild the caches even if valid ones exist"
    )


def _splits_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``splits``."""
    parser.add_argument(
        "--protocol", choices=PROTOCOLS, required=True, help="split protocol (05 section 4)"
    )


def _evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``evaluate``."""
    _config_arguments(parser)
    parser.add_argument(
        "--protocol", choices=PROTOCOLS, required=True, help="split protocol (05 section 4)"
    )
    parser.add_argument(
        "--repeats", type=int, metavar="N", help="evaluate only the first N repeats of P1"
    )
    parser.add_argument(
        "--device", choices=DEVICES, default="auto", help="compute device (default: auto)"
    )


def _predict_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``predict``."""
    parser.add_argument(
        "--model", type=Path, required=True, metavar="PATH", help="saved model file"
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--codes", nargs="+", metavar="CODE", help="patty codes, e.g. 20304")
    target.add_argument("--all", action="store_true", help="predict all 240 patties")


def _run_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the completed-run option."""
    parser.add_argument(
        "--run", type=Path, required=True, metavar="DIR", help="completed run directory"
    )


def _maps_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``maps``."""
    _run_arguments(parser)
    parser.add_argument(
        "--codes", nargs="+", metavar="CODE", help="patty codes to render (default: all)"
    )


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


def _report_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the options of ``report``."""
    parser.add_argument(
        "runs", type=Path, nargs="+", metavar="RUN", help="completed run directories"
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="output directory (default: documentation/results)",
    )


COMMANDS: tuple[Command, ...] = (
    Command("catalog", "index the 240 patties and validate the dataset layout", "M1",
            _catalog_arguments),
    Command("cache", "build the HSI pixel cache and the microNIR scan cache", "M1",
            _cache_arguments),
    Command("splits", "write the folds of a protocol for inspection", "M2", _splits_arguments),
    Command("audit", "run the acquisition-day confound audit (E0)", "M4", _config_arguments),
    Command("evaluate", "evaluate a model configuration over a split protocol", "M3",
            _evaluate_arguments),
    Command("train-final", "train the final model on all 240 patties", "M6", _config_arguments),
    Command("predict", "predict patties with a saved model", "M6", _predict_arguments),
    Command("importance", "compute band importance for a completed run", "M8", _run_arguments),
    Command("maps", "render chemical maps from a completed run", "M8", _maps_arguments),
    Command("fuse", "fuse or stack two completed runs with identical splits", "M9",
            _fuse_arguments),
    Command("report", "build tables, figures, hypothesis tests and targets across runs", "M10",
            _report_arguments),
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
    return command.handler(args)
