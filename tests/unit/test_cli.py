from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pytest

from data_in_beef import __version__
from data_in_beef.cli import (
    COMMANDS,
    EXIT_FAILURE,
    EXIT_NOT_IMPLEMENTED,
    EXIT_OK,
    Command,
    main,
)

# The command list of 06-software-architecture.md, section 9.
SPECIFIED_COMMANDS = {
    "full-run",
    "sensitivity",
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
    "full-run": ["--manifest", "manifest.yaml", "--state", "runs/workflow", "--out", "results"],
    "sensitivity": ["--config", "configs/psnet_hsi.yaml"],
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


def _paths_yaml(tmp_path: Path, data_root: Path) -> Path:
    configs = tmp_path / "configs"
    configs.mkdir()
    path = configs / "paths.yaml"
    path.write_text(
        f"data_root: {data_root.as_posix()}\ncache_dir: data/interim\nruns_dir: runs\n",
        encoding="utf-8",
    )
    return path


def test_catalog_and_cache_commands_on_synthetic_data(
    synthetic_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _paths_yaml(tmp_path, synthetic_root)
    assert main(["--paths", str(paths), "catalog", "--skip-real-checks"]) == EXIT_OK
    assert (tmp_path / "data" / "interim" / "catalog.csv").is_file()
    assert main(["--paths", str(paths), "cache"]) == EXIT_OK
    assert "38 patties" in capsys.readouterr().out


def test_dataset_errors_exit_with_failure(
    synthetic_root: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    paths = _paths_yaml(tmp_path, synthetic_root)
    with caplog.at_level(logging.ERROR, logger="data_in_beef"):
        code = main(["--paths", str(paths), "catalog"])
    assert code == EXIT_FAILURE
    assert "expected 240 patties" in caplog.text


def test_module_entry_point_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "data_in_beef", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "evaluate" in result.stdout
