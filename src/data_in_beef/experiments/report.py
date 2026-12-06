"""Dispatch completed-run reporting without touching raw spectra."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from data_in_beef.evaluation.ablation_reporting import (
    write_augmentation_report,
    write_channel_report,
)
from data_in_beef.evaluation.reporting import write_full_report
from data_in_beef.evaluation.robustness_reporting import write_robustness_report


def run_full_report(manifest: dict[str, Any], out: Path) -> None:
    """Build the final report from an explicitly resolved experiment manifest."""
    write_full_report(manifest, out)


def run_robustness_report(paths: Sequence[Path], destination: Path) -> None:
    """Produce the E3 per-day and cross-protocol comparison tables."""
    write_robustness_report(paths, destination)


def run_augmentation_report(paths: Sequence[Path], destination: Path) -> None:
    """Produce the A2 comparison from matched reference and unaugmented P1 runs."""
    write_augmentation_report(paths, destination)


def run_channel_report(paths: Sequence[Path], destination: Path) -> None:
    """Produce the A3 comparison from three matched completed P1 runs."""
    write_channel_report(paths, destination)
