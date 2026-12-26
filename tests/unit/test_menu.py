from __future__ import annotations

from pathlib import Path

import pytest

from data_in_beef import menu
from data_in_beef.config import PathsConfig
from data_in_beef.experiments import pipeline
from data_in_beef.experiments.outputs import describe_presets
from data_in_beef.menu import (
    BACK,
    DOWN,
    ENTER,
    SPACE,
    UP,
    Choice,
    Terminal,
    checklist,
    run_menu,
    select,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture(autouse=True)
def _summary(monkeypatch):
    """The reuse-or-fresh question counts stages; keep it independent of real runs."""
    summary = pipeline.ReuseSummary("2026-12-07 14:56", 3, 66, 69)
    monkeypatch.setattr(pipeline, "reuse_summary", lambda *a, **k: summary)


CHOICES = [Choice("First", "a"), Choice("Second", "b", "hint b"), Choice("Third", "c")]


def terminal(*keys: str, answers: tuple[str, ...] = (), interactive: bool = True) -> Terminal:
    pressed, typed = iter(keys), iter(answers)
    screen: list[str] = []

    def next_key() -> str:
        try:
            return next(pressed)
        except StopIteration:
            pytest.fail("the menu asked for more key presses than the test provided")

    term = Terminal(
        keys=next_key,
        write=screen.append,
        ask=lambda prompt: next(typed),
        interactive=interactive,
        styled=False,
    )
    term.screen = screen  # type: ignore[attr-defined]
    return term


def test_select_moves_wraps_jumps_and_goes_back():
    assert select(terminal(DOWN, DOWN, ENTER), "t", CHOICES) == "c"
    assert select(terminal(UP, ENTER), "t", CHOICES) == "c"
    assert select(terminal("j", "k", "k", ENTER), "t", CHOICES) == "c"
    assert select(terminal("2", ENTER), "t", CHOICES) == "b"
    assert select(terminal(BACK), "t", CHOICES) is None
    assert select(terminal("q"), "t", CHOICES, default=2) is None
    term = terminal(DOWN, ENTER)
    select(term, "t", CHOICES)
    assert any("hint b" in text for text in term.screen)


def test_select_scrolls_long_lists():
    many = [Choice(f"item {i}", str(i)) for i in range(40)]
    term = terminal(*([DOWN] * 30), ENTER)
    assert select(term, "t", many) == "30"
    assert any("more" in text for text in term.screen)


def test_checklist_ticks_toggles_all_and_requires_one():
    assert checklist(terminal(SPACE, DOWN, DOWN, SPACE, ENTER), "t", CHOICES) == ["a", "c"]
    assert checklist(terminal("a", ENTER), "t", CHOICES) == ["a", "b", "c"]
    assert checklist(terminal("a", "a", SPACE, ENTER), "t", CHOICES) == ["a"]
    term = terminal(ENTER, SPACE, ENTER)
    assert checklist(term, "t", CHOICES) == ["a"]
    assert any("tick at least one" in text for text in term.screen)
    assert checklist(terminal(BACK), "t", CHOICES, selected=["b"]) is None


def test_numbered_fallback_without_a_terminal():
    assert select(terminal(answers=("x", "9", "2"), interactive=False), "t", CHOICES) == "b"
    assert select(terminal(answers=("",), interactive=False), "t", CHOICES) is None
    picked = checklist(terminal(answers=("3 1 1 7",), interactive=False), "t", CHOICES)
    assert picked == ["a", "c"]


class Recorder:
    def __init__(self, codes: dict[str, int] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.codes = codes or {}

    def __call__(self, argv: list[str]) -> int:
        self.calls.append(list(argv))
        return self.codes.get(argv[0], 0)


def _menu(tmp_path: Path, keys: list[str], answers: tuple[str, ...] = ()) -> Recorder:
    dispatch = Recorder()
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    code = run_menu(
        dispatch,
        paths,
        config_dir=CONFIGS,
        outputs_dir=tmp_path / "outputs",
        state_dir=tmp_path / "state",
        terminal=terminal(*keys, answers=answers),
    )
    assert code == 0
    return dispatch


def _main(value: str) -> list[str]:
    """Keys that move from the top of the main menu to ``value`` and select it."""
    index = [c.value for c in menu._MAIN].index(value)
    return [*([DOWN] * index), ENTER]


def test_full_run_shows_the_plan_then_starts_only_after_confirmation(tmp_path):
    keys = [
        *_main("full"),
        DOWN,  # GPU
        ENTER,
        ENTER,  # reuse earlier results (with configs/full_run.yaml)
        ENTER,  # combined model: yes, the default
        DOWN,  # ladder: no
        ENTER,
        "x",  # any key after the plan
        UP,  # start: default is No, move to Yes
        ENTER,
        "x",  # any key after the run
        "q",  # quit from the main menu (the cursor stays on the last action)
    ]
    term = terminal(*keys)
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    dispatch = Recorder()
    run_menu(dispatch, paths, config_dir=CONFIGS, state_dir=tmp_path / "state", terminal=term)
    reuse = ["--reuse", "--adopt", "configs/full_run.yaml"]
    assert dispatch.calls == [
        ["full-run", "--dry-run", *reuse, "--no-ladder"],
        ["full-run", "--device", "cuda", *reuse, "--no-ladder"],
    ]
    text = "".join(term.screen)
    assert "Use earlier results or start a fresh run?" in text
    assert "3 of 69 stages run" in text


def test_declining_the_full_run_runs_nothing_but_the_plan(tmp_path):
    # Fresh, with the combined model and the ladder, then "No".
    keys = [*_main("full"), ENTER, DOWN, ENTER, ENTER, ENTER, "x", ENTER, "q"]
    dispatch = _menu(tmp_path, keys)
    assert dispatch.calls == [["full-run", "--dry-run", "--fresh"]]


def test_the_combined_model_can_be_left_out_of_a_full_run(tmp_path):
    keys = [*_main("full"), ENTER, DOWN, ENTER, DOWN, ENTER, ENTER, "x", UP, ENTER, "x", "q"]
    dispatch = _menu(tmp_path, keys)
    assert dispatch.calls == [
        ["full-run", "--dry-run", "--fresh", "--no-combined"],
        ["full-run", "--device", "auto", "--fresh", "--no-combined"],
    ]


def test_selected_stages_become_an_only_list(tmp_path):
    keys = [
        *_main("stages"),
        DOWN,  # fresh: the ticked stages are trained again
        ENTER,
        SPACE,  # tick the first listed stage (audit)
        DOWN,
        SPACE,  # and the second (HSI baselines, P1)
        ENTER,
        ENTER,  # automatic device
        DOWN,  # no export
        ENTER,
        "x",
        "q",
    ]
    dispatch = _menu(tmp_path, keys)
    assert dispatch.calls == [
        [
            "full-run",
            "--only",
            "audit",
            "baselines-hsi-p1",
            "--device",
            "auto",
            "--fresh",
            "--no-export",
        ]
    ]


def test_one_experiment_uses_the_chosen_preset_protocol_and_device(tmp_path):
    presets = describe_presets(CONFIGS)
    index = next(i for i, p in enumerate(presets) if p.path.name == "psnet_micronir.yaml")
    keys = [
        *_main("experiment"),
        *([DOWN] * index),
        ENTER,
        DOWN,  # P2
        ENTER,
        DOWN,  # GPU
        ENTER,
        "x",
        "q",
    ]
    dispatch = _menu(tmp_path, keys)
    config = (CONFIGS / "psnet_micronir.yaml").as_posix()
    assert dispatch.calls == [
        ["evaluate", "--config", config, "--protocol", "p2", "--device", "cuda"]
    ]


def test_baseline_p1_can_run_as_permutation_control(tmp_path):
    presets = describe_presets(CONFIGS)
    index = next(i for i, p in enumerate(presets) if p.path.name == "baseline_hsi.yaml")
    keys = [*_main("experiment"), *([DOWN] * index), ENTER, ENTER, UP, ENTER, "x", "q"]
    dispatch = _menu(tmp_path, keys)
    config = (CONFIGS / "baseline_hsi.yaml").as_posix()
    assert dispatch.calls == [
        ["evaluate", "--config", config, "--protocol", "p1", "--permutation-control"]
    ]


def test_simple_actions_and_interruptions(tmp_path):
    # The cursor stays on the last action: one step down from "doctor" is "status".
    dispatch = _menu(tmp_path, [*_main("doctor"), "x", DOWN, ENTER, "x", "q"])
    assert dispatch.calls == [["doctor"], ["status", "--adopt", "configs/full_run.yaml"]]

    def interrupted(argv: list[str]) -> int:
        raise KeyboardInterrupt

    term = terminal(*_main("runs"), "x", "q")
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    assert run_menu(interrupted, paths, config_dir=CONFIGS, terminal=term) == 0
    assert any("Stopped." in text for text in term.screen)
    assert any("$ python -m data_in_beef runs" in text for text in term.screen)


def test_actions_without_material_explain_what_is_missing(tmp_path):
    keys = [*_main("predict"), "x", UP, UP, ENTER, "x", "q"]  # predict, then plots
    term = terminal(*keys)
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    (tmp_path / "runs").mkdir()
    assert run_menu(Recorder(), paths, config_dir=CONFIGS, terminal=term) == 0
    text = "".join(term.screen)
    assert "No saved models yet" in text
    assert "No completed runs found" in text


def test_unfinished_runs_require_an_explicit_choice(tmp_path):
    busy = tmp_path / "runs" / "20261206-000000_psnet-hsi_p1"
    busy.mkdir(parents=True)
    (busy / "run.log").write_text("epoch 1", encoding="utf-8")
    start = [*_main("full"), ENTER, DOWN, ENTER, ENTER, ENTER, "x", UP, ENTER]
    waited = _menu(tmp_path, [*start, ENTER, "q"])  # "still running: wait"
    assert waited.calls == [["full-run", "--dry-run", "--fresh"]]
    forced = _menu(tmp_path, [*start, DOWN, ENTER, "x", "q"])  # "interrupted: start anyway"
    assert forced.calls[-1] == ["full-run", "--device", "auto", "--fresh", "--force"]
