from __future__ import annotations

import logging
import subprocess
import sys

import pytest

from data_in_beef import __version__
from data_in_beef.cli import COMMANDS, EXIT_NOT_IMPLEMENTED, Command, main

# The command list of 06-software-architecture.md, section 9.
SPECIFIED_COMMANDS = {
    "catalog",
    "cache",
    "splits",
    "audit",
    "evaluate",
    "train-final",
    "predict",
    "importance",
    "maps",
    "fuse",
    "report",
}

# Smallest valid argument list per command.
MINIMAL_ARGUMENTS: dict[str, list[str]] = {
    "catalog": [],
    "cache": [],
    "splits": ["--protocol", "p1"],
    "audit": ["--config", "configs/audit.yaml"],
    "evaluate": ["--config", "configs/psnet_hsi.yaml", "--protocol", "p1"],
    "train-final": ["--config", "configs/psnet_hsi.yaml"],
    "predict": ["--model", "model.pt", "--all"],
    "importance": ["--run", "runs/example"],
    "maps": ["--run", "runs/example"],
    "fuse": ["runs/a", "runs/b"],
    "report": ["runs/a"],
}


def test_commands_match_the_specification() -> None:
    assert {c.name for c in COMMANDS} == SPECIFIED_COMMANDS
    assert set(MINIMAL_ARGUMENTS) == SPECIFIED_COMMANDS


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for command in COMMANDS:
        assert command.name in out


def test_version_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: c.name)
def test_unimplemented_command_names_its_milestone(
    command: Command, caplog: pytest.LogCaptureFixture
) -> None:
    if command.handler is not None:
        pytest.skip(f"{command.name} is implemented")
    with caplog.at_level(logging.ERROR, logger="data_in_beef"):
        code = main([command.name, *MINIMAL_ARGUMENTS[command.name]])
    assert code == EXIT_NOT_IMPLEMENTED
    assert command.milestone in caplog.text


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["nonsense"],
        ["splits", "--protocol", "p4"],
        ["predict", "--model", "model.pt"],
        ["predict", "--model", "model.pt", "--all", "--codes", "20304"],
        ["fuse", "runs/a"],
    ],
    ids=["no-command", "unknown", "bad-protocol", "no-target", "two-targets", "one-run"],
)
def test_invalid_usage_exits_with_code_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


def test_module_entry_point_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "data_in_beef", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "evaluate" in result.stdout
