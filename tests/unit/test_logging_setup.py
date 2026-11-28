from __future__ import annotations

import logging
from pathlib import Path

import pytest

from data_in_beef.utils.logging_setup import PACKAGE_LOGGER, configure_logging


def _own_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if (h.get_name() or "").startswith(PACKAGE_LOGGER + ".")]


def test_repeated_configuration_does_not_duplicate_handlers() -> None:
    configure_logging("INFO")
    logger = configure_logging("DEBUG")
    assert len(_own_handlers(logger)) == 1
    assert logger.level == logging.DEBUG


def test_log_file_receives_records(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log"
    logger = configure_logging("INFO", log_file=log_file)
    logging.getLogger(f"{PACKAGE_LOGGER}.test").info("fold 3 finished")
    for handler in logger.handlers:
        handler.flush()
    assert "fold 3 finished" in log_file.read_text(encoding="utf-8")
    # Reconfigure without a file so the file handler is closed before tmp_path is removed.
    configure_logging("INFO")
    assert len(_own_handlers(logger)) == 1


def test_unknown_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown log level"):
        configure_logging("LOUD")
