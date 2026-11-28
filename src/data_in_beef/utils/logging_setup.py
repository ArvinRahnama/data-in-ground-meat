"""Logging configuration for command-line runs: stderr, and optionally a log file."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

__all__ = ["LOG_FORMAT", "LOG_LEVELS", "PACKAGE_LOGGER", "configure_logging"]

PACKAGE_LOGGER = "data_in_beef"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

# Handlers installed here carry this name prefix, so repeated calls can replace them.
_HANDLER_PREFIX = "data_in_beef."


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure the package logger to write to stderr and, optionally, to a file.

    Repeated calls replace the handlers installed by earlier calls, so output is never
    duplicated. Records still propagate to the root logger.

    Parameters
    ----------
    level : {"DEBUG", "INFO", "WARNING", "ERROR"}
        Minimum level of the records that are emitted.
    log_file : Path, optional
        Also append records to this file. Its parent directory must exist.

    Returns
    -------
    logging.Logger
        The configured package logger.

    Raises
    ------
    ValueError
        If ``level`` is not one of ``LOG_LEVELS``.
    """
    if level not in LOG_LEVELS:
        raise ValueError(f"unknown log level {level!r}; expected one of {LOG_LEVELS}")
    package_logger = logging.getLogger(PACKAGE_LOGGER)
    for handler in list(package_logger.handlers):
        if (handler.get_name() or "").startswith(_HANDLER_PREFIX):
            package_logger.removeHandler(handler)
            handler.close()

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    formatter = logging.Formatter(LOG_FORMAT)
    for handler in handlers:
        handler.set_name(f"{_HANDLER_PREFIX}{type(handler).__name__}")
        handler.setFormatter(formatter)
        package_logger.addHandler(handler)
    package_logger.setLevel(level)
    return package_logger
