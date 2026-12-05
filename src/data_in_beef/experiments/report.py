"""Dispatch completed-run reporting without touching raw spectra."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from data_in_beef.evaluation.robustness_reporting import write_robustness_report


def run_robustness_report(paths: Sequence[Path], destination: Path) -> None:
    """Produce the E3 per-day and cross-protocol comparison tables."""
    write_robustness_report(paths, destination)
