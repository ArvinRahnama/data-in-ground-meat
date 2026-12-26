from __future__ import annotations

import io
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
    build_parser,
    main,
)

# The command list of 06-software-architecture.md, section 9.
SPECIFIED_COMMANDS = {
    "menu",
    "full-run",
    "status",
    "export",
    "plots",
    "runs",
    "doctor",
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
    "combine",
    "report",
}

# Smallest valid argument list per command.
MINIMAL_ARGUMENTS: dict[str, list[str]] = {
    "menu": [],
    "full-run": ["--dry-run"],
    "status": [],
    "export": [],
    "plots": ["runs/a"],
    "runs": [],
    "doctor": [],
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
    "combine": ["--type-run", "runs/a", "--level-run", "runs/b"],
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


def test_full_run_dry_run_lists_every_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state = tmp_path / "state"
    assert main(["full-run", "--dry-run", "--state", str(state)]) == EXIT_OK
    out = capsys.readouterr().out
    for stage in ("prepare", "psnet_hsi-p1", "psnet_micronir-p3", "ablation-A1", "sensitivity"):
        assert stage in out
    assert "left out" not in out  # the combined model is part of the default run
    assert "combined_hsi-p1" in out
    assert main(["full-run", "--dry-run", "--no-combined", "--state", str(state)]) == EXIT_OK
    assert capsys.readouterr().out.count("combined model left out") == 8
    assert "full report" in out
    assert not state.exists()
    assert main(["status", "--state", str(state)]) == EXIT_OK


def test_full_run_rejects_the_former_manifest_interface() -> None:
    # The former remaining-workflow call must not start the new end-to-end pipeline.
    argv = ["full-run", "--manifest", "configs/full_run.yaml", "--state", "s", "--out", "o"]
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


def test_export_without_state_fails_cleanly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="data_in_beef"):
        code = main(["export", "--state", str(tmp_path / "none"), "--out", str(tmp_path)])
    assert code == EXIT_FAILURE
    assert "no full-run state" in caplog.text


class _Console(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_no_command_opens_the_menu_only_in_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    from data_in_beef import menu  # noqa: PLC0415

    calls = []
    monkeypatch.setattr(menu, "run_menu", lambda dispatch, paths, **kw: calls.append(kw) or 0)
    monkeypatch.setattr(sys, "stdin", _Console())
    monkeypatch.setattr(sys, "stdout", _Console())
    assert main([]) == EXIT_OK
    assert main(["--log-level", "DEBUG", "menu"]) == EXIT_OK
    assert calls[0]["base_args"] == []
    assert calls[1]["base_args"] == ["--log-level", "DEBUG"]


def _fake_pipeline(monkeypatch: pytest.MonkeyPatch, *, terminal: bool) -> list[object]:
    from data_in_beef.experiments import pipeline  # noqa: PLC0415

    started: list[object] = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: terminal)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal)
    monkeypatch.setattr(
        pipeline, "reuse_summary", lambda *a, **k: pipeline.ReuseSummary(None, 2, 0, 2)
    )
    monkeypatch.setattr(
        pipeline, "run_pipeline", lambda paths, config_dir, options: started.append(options)
    )
    return started


@pytest.mark.parametrize(("answers", "fresh"), [(["9", "1"], False), (["fresh"], True)])
def test_full_run_asks_whether_to_reuse_earlier_results(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: list[str],
    fresh: bool,
) -> None:
    started = _fake_pipeline(monkeypatch, terminal=True)
    typed = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert main(["full-run", "--state", "s", "--no-export"]) == EXIT_OK
    assert [options.fresh for options in started] == [fresh]  # type: ignore[attr-defined]
    assert "Fresh run" in capsys.readouterr().out


def test_full_run_needs_an_answer_without_a_terminal(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    started = _fake_pipeline(monkeypatch, terminal=False)
    assert main(["full-run", "--state", "s"]) == EXIT_FAILURE
    assert "--reuse or --fresh" in caplog.text
    assert main(["full-run", "--state", "s", "--fresh", "--no-export"]) == EXIT_OK
    assert main(["full-run", "--state", "s", "--fresh", "--adopt", "configs/full_run.yaml"]) == (
        EXIT_FAILURE
    )
    assert [options.fresh for options in started] == [True]  # type: ignore[attr-defined]
    with pytest.raises(SystemExit) as excinfo:
        main(["full-run", "--reuse", "--fresh"])
    assert excinfo.value.code == 2


def test_cancelling_the_question_runs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _fake_pipeline(monkeypatch, terminal=True)
    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    assert main(["full-run", "--state", "s"]) == EXIT_OK
    assert started == []


@pytest.mark.parametrize(("text", "width"), [("none", None), ("inner", "inner"), ("2", 2.0)])
def test_level_width_argument(text, width):
    arguments = ["combine", "--type-run", "a", "--level-run", "b", "--level-width", text]
    assert build_parser().parse_args(arguments).level_width == width


@pytest.mark.parametrize("text", ["0", "-1", "wide", "nan", "inf"])
def test_invalid_level_width_is_rejected(text):
    arguments = ["combine", "--type-run", "a", "--level-run", "b", f"--level-width={text}"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(arguments)
