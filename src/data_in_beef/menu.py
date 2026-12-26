"""Interactive terminal menu: choose what to run with the arrow keys.

``python -m data_in_beef`` without arguments opens this menu in an interactive terminal
(``python -m data_in_beef menu`` opens it explicitly). Every choice is turned into an
ordinary command line, which is printed and then executed through the same dispatcher as
a typed command, so the menu adds no behaviour of its own and teaches the commands.

Keys: Up/Down (or k/j) move, Enter selects, Space ticks a box, ``a`` ticks all, Esc or q
goes back. Without an interactive terminal the menu falls back to numbered prompts.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from data_in_beef import __version__
from data_in_beef.config import PathsConfig

__all__ = ["Choice", "Menu", "Terminal", "read_key", "run_menu"]

Dispatch = Callable[[list[str]], int]

UP, DOWN, ENTER, SPACE, BACK, HOME, END = "up", "down", "enter", "space", "back", "home", "end"
_PAGE = 14
_WINDOWS_KEYS = {"H": UP, "P": DOWN, "G": HOME, "O": END}
_ANSI_KEYS = {"[A": UP, "[B": DOWN, "[H": HOME, "[F": END}
_REVERSE, _DIM, _BOLD, _RESET = "\x1b[7m", "\x1b[2m", "\x1b[1m", "\x1b[0m"
_FULL_RUN_MANIFEST = "configs/full_run.yaml"
_INTERRUPTED = 130  # conventional exit code after Ctrl+C
_SHOWN = 3  # unfinished runs named before "…"


def _translate(char: str) -> str:
    if char in ("\r", "\n"):
        return ENTER
    if char == " ":
        return SPACE
    if char in ("\x1b", "\x08", "\x7f"):
        return BACK
    if char == "\x03":
        raise KeyboardInterrupt
    return char.lower()


if sys.platform == "win32":
    import msvcrt

    def read_key() -> str:
        """Read one key press from the console and name it (``up``, ``enter``, ``a``, ...)."""
        char = msvcrt.getwch()
        if char in ("\x00", "\xe0"):
            return _WINDOWS_KEYS.get(msvcrt.getwch(), "")
        return _translate(char)

else:
    import select
    import termios
    import tty

    def read_key() -> str:
        """Read one key press from the terminal and name it (``up``, ``enter``, ``a``, ...)."""
        descriptor = sys.stdin.fileno()
        saved = termios.tcgetattr(descriptor)
        try:
            tty.setraw(descriptor)
            char = os.read(descriptor, 1).decode(errors="ignore")
            if char == "\x1b" and select.select([descriptor], [], [], 0.05)[0]:
                return _ANSI_KEYS.get(os.read(descriptor, 2).decode(errors="ignore"), "")
            return _translate(char)
        finally:
            termios.tcsetattr(descriptor, termios.TCSADRAIN, saved)


def _enable_ansi() -> bool:
    """Switch the Windows console to escape-sequence mode; other terminals already are."""
    if sys.platform != "win32":
        return True
    import ctypes  # noqa: PLC0415 - Windows console only

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))


def _write_stdout(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


@dataclass
class Terminal:
    """Key input, line input and screen output. Tests replace all three."""

    keys: Callable[[], str] = read_key
    write: Callable[[str], None] = _write_stdout
    ask: Callable[[str], str] = input
    interactive: bool = True
    styled: bool = True

    def style(self, code: str, text: str) -> str:
        """Wrap ``text`` in an escape sequence when styling is enabled."""
        return f"{code}{text}{_RESET}" if self.styled else text

    def clear(self) -> None:
        """Clear the screen (interactive mode only)."""
        if self.interactive and self.styled:
            self.write("\x1b[2J\x1b[H")

    def line(self, text: str = "") -> None:
        """Write one line."""
        self.write(text + "\n")


@dataclass(frozen=True)
class Choice:
    """One menu entry: what is shown, what is returned, and a one-line explanation."""

    label: str
    value: str
    hint: str = ""


def _header(term: Terminal, title: str, subtitle: str) -> None:
    term.clear()
    term.line(term.style(_BOLD, f"Data in Beef {__version__}") + "  ·  " + title)
    if subtitle:
        term.line(term.style(_DIM, subtitle))
    term.line()


def _numbered(term: Terminal, title: str, choices: Sequence[Choice]) -> int | None:
    term.line(title)
    for number, choice in enumerate(choices, start=1):
        term.line(f"  {number:2d}. {choice.label}" + (f"  ({choice.hint})" if choice.hint else ""))
    while True:
        answer = term.ask("Number (empty = back): ").strip()
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return int(answer) - 1
        term.line(f"Please type a number from 1 to {len(choices)}.")


def _move(key: str, index: int, count: int) -> int | None:
    """Return the new cursor row for a navigation key, or ``None`` for other keys."""
    moves = {UP: index - 1, "k": index - 1, DOWN: index + 1, "j": index + 1}
    if key in moves:
        return moves[key] % count
    if key in (HOME, END):
        return 0 if key == HOME else count - 1
    if key.isdigit() and 1 <= int(key) <= min(9, count):
        return int(key) - 1
    return None


def _draw(term: Terminal, choices: Sequence[Choice], index: int, labels: Sequence[str]) -> None:
    """Draw a scrolling window of rows around the cursor, then the cursor's hint."""
    top = min(max(0, index - _PAGE // 2), max(0, len(choices) - _PAGE))
    if top > 0:
        term.line(term.style(_DIM, f"   ↑ {top} more"))
    for row in range(top, min(top + _PAGE, len(choices))):
        text = labels[row]
        term.line(term.style(_REVERSE, f" > {text} ") if row == index else f"   {text}")
    hidden = len(choices) - top - _PAGE
    if hidden > 0:
        term.line(term.style(_DIM, f"   ↓ {hidden} more"))
    term.line()
    if choices[index].hint:
        term.line(term.style(_DIM, choices[index].hint))


def select(
    term: Terminal,
    title: str,
    choices: Sequence[Choice],
    *,
    subtitle: str = "",
    default: int = 0,
) -> str | None:
    """Let the user pick one choice; return its value, or ``None`` to go back."""
    if not choices:
        return None
    if not term.interactive:
        picked = _numbered(term, title, choices)
        return None if picked is None else choices[picked].value
    index = min(max(default, 0), len(choices) - 1)
    while True:
        _header(term, title, subtitle)
        _draw(term, choices, index, [f"{n:2d}. {c.label}" for n, c in enumerate(choices, 1)])
        term.line(term.style(_DIM, "Up/Down move · Enter select · Esc back"))
        key = term.keys()
        moved = _move(key, index, len(choices))
        if moved is not None:
            index = moved
        elif key == ENTER:
            return choices[index].value
        elif key in (BACK, "q"):
            return None


def checklist(
    term: Terminal,
    title: str,
    choices: Sequence[Choice],
    *,
    subtitle: str = "",
    selected: Sequence[str] = (),
) -> list[str] | None:
    """Let the user tick any number of choices; return their values, or ``None`` to go back."""
    if not choices:
        return None
    if not term.interactive:
        return _numbered_many(term, title, choices)
    ticked = {c.value for c in choices if c.value in selected}
    everything = {c.value for c in choices}
    index, message = 0, ""
    while True:
        _header(term, title, subtitle)
        boxes = [f"[{'x' if c.value in ticked else ' '}] {c.label}" for c in choices]
        _draw(term, choices, index, boxes)
        term.line(f"{len(ticked)} selected" + (f" · {message}" if message else ""))
        term.line(term.style(_DIM, "Space tick · a all/none · Enter confirm · Esc back"))
        key, message = term.keys(), ""
        moved = _move(key, index, len(choices)) if not key.isdigit() else None
        if moved is not None:
            index = moved
        elif key == SPACE:
            ticked ^= {choices[index].value}
        elif key == "a":
            ticked = set() if ticked == everything else set(everything)
        elif key == ENTER and ticked:
            return [c.value for c in choices if c.value in ticked]
        elif key == ENTER:
            message = "tick at least one with Space"
        elif key in (BACK, "q"):
            return None


def _numbered_many(term: Terminal, title: str, choices: Sequence[Choice]) -> list[str] | None:
    term.line(title)
    for number, choice in enumerate(choices, start=1):
        term.line(f"  {number:2d}. {choice.label}")
    answer = term.ask("Numbers separated by spaces (empty = back): ").split()
    picked = {int(a) - 1 for a in answer if a.isdigit() and 1 <= int(a) <= len(choices)}
    return [choices[i].value for i in sorted(picked)] or None


def confirm(term: Terminal, question: str, *, default: bool = True, hint: str = "") -> bool | None:
    """Ask a yes/no question; ``None`` means go back."""
    choices = [Choice("Yes", "yes", hint), Choice("No", "no", hint)]
    answer = select(term, question, choices, default=0 if default else 1)
    return None if answer is None else answer == "yes"


def _open_folder(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.run([opener, str(path)], check=False)


_MAIN = (
    Choice("Check the environment", "doctor", "Python packages, GPU, dataset and cache"),
    Choice(
        "Show the full-run plan",
        "status",
        "Which stages are done, reusable or still to run. Nothing is executed.",
    ),
    Choice(
        "Run the whole project",
        "full",
        "Every experiment, the ladder, the final report, then an export of every figure",
    ),
    Choice(
        "Run selected stages",
        "stages",
        "Tick the pipeline stages you want; nothing else is trained",
    ),
    Choice("Run one experiment", "experiment", "Pick a preset (model, instrument, ablation)"),
    Choice(
        "Export all figures and tables",
        "export",
        "Copy every figure and table into a new folder under outputs/",
    ),
    Choice(
        "Draw the plots of one run",
        "plots",
        "Confusion matrices, level scatter, per-cell accuracy, days, learning curves",
    ),
    Choice("List runs and their scores", "runs", "Every completed run with T1, T2 and T3"),
    Choice("Predict patties with a saved model", "predict", "Final models and selected bundles"),
    Choice("Open the outputs folder", "open", "Show the exported figures in the file explorer"),
    Choice("Quit", "quit", ""),
)
_DEVICES = (
    Choice("Automatic", "auto", "Use the GPU when CUDA is available, otherwise the CPU"),
    Choice("GPU (CUDA)", "cuda", "Fastest; needs an NVIDIA GPU with bfloat16 support"),
    Choice("CPU", "cpu", "Slow for PSNet, fine for the chemometric baselines"),
)


@dataclass
class Menu:
    """The interactive main loop; every action ends in a ``dispatch(argv)`` call."""

    dispatch: Dispatch
    term: Terminal
    paths: PathsConfig
    base_args: list[str] = field(default_factory=list)
    config_dir: Path = Path("configs")
    outputs_dir: Path = Path("outputs")
    state_dir: Path = Path("runs/full-run")

    def run(self) -> int:
        """Show the main menu until the user quits."""
        actions: dict[str, Callable[[], object]] = {
            "doctor": lambda: self._execute(["doctor"]),
            "status": self._status,
            "full": self._full_run,
            "stages": self._stages,
            "experiment": self._experiment,
            "export": self._export,
            "plots": self._plots,
            "runs": lambda: self._execute(["runs"]),
            "predict": self._predict,
            "open": self._open_outputs,
        }
        last = 0
        while True:
            value = select(
                self.term,
                "Main menu",
                _MAIN,
                subtitle="Choose what to run. The equivalent command is shown before it starts.",
                default=last,
            )
            if value in (None, "quit"):
                self.term.line("Bye.")
                return 0
            last = [c.value for c in _MAIN].index(value)
            actions[value]()

    # ------------------------------------------------------------------ helpers

    def _execute(
        self, argv: list[str], *, pause: bool = True, prompt: str = "return to the menu"
    ) -> int:
        command = shlex.join(["python", "-m", "data_in_beef", *self.base_args, *argv])
        self.term.clear()
        self.term.line(self.term.style(_BOLD, f"$ {command}"))
        self.term.line()
        try:
            code = self.dispatch([*self.base_args, *argv])
        except KeyboardInterrupt:
            code = _INTERRUPTED
            self.term.line()
            self.term.line("Stopped. Completed runs are kept; choosing the same action resumes it.")
        except SystemExit as stop:  # argparse usage errors
            code = stop.code if isinstance(stop.code, int) else 1
        if code not in (0, _INTERRUPTED):
            self.term.line(f"The command ended with exit code {code}; see the messages above.")
        if pause:
            self._pause(prompt)
        return code

    def _pause(self, prompt: str = "return to the menu") -> None:
        self.term.line()
        if self.term.interactive:
            self.term.line(self.term.style(_DIM, f"Press any key to {prompt}."))
            self.term.keys()
        else:
            self.term.ask(f"Press Enter to {prompt}.")

    def _device(self) -> str | None:
        return select(self.term, "Compute device", _DEVICES)

    def _adopt(self) -> list[str]:
        """Offer the runs of configs/full_run.yaml whenever earlier results are reused."""
        listed = (self.config_dir / "full_run.yaml").is_file()
        return ["--adopt", _FULL_RUN_MANIFEST] if listed else []

    def _reuse(self, *, selected: bool = False) -> list[str] | None:
        """Ask whether to reuse earlier results or start fresh (ADR-0017).

        Returns the matching ``full-run`` arguments, or ``None`` to go back.
        """
        from data_in_beef.config import read_yaml  # noqa: PLC0415
        from data_in_beef.experiments.pipeline import (  # noqa: PLC0415
            PipelineOptions,
            reuse_summary,
        )

        self.term.clear()
        self.term.line("Checking which earlier results are still valid ...")
        adopt = self._adopt()
        options = PipelineOptions(
            self.state_dir,
            self.outputs_dir,
            adopt=read_yaml(self.config_dir / "full_run.yaml") if adopt else None,
        )
        earlier, reuse, fresh = reuse_summary(self.paths, self.config_dir, options).describe(
            selected=selected
        )
        answer = select(
            self.term,
            "Use earlier results or start a fresh run?",
            [
                Choice("Reuse earlier results", "reuse", reuse),
                Choice("Fresh run", "fresh", fresh),
            ],
            subtitle=earlier,
        )
        if answer is None:
            return None
        return ["--fresh"] if answer == "fresh" else ["--reuse", *adopt]

    def _say(self, text: str) -> None:
        self.term.clear()
        self.term.line(text)
        self._pause()

    # ------------------------------------------------------------------ actions

    def _status(self) -> None:
        self._execute(["status", *self._adopt()])

    def _full_run(self) -> None:
        device = self._device()
        if device is None:
            return
        reuse = self._reuse()
        if reuse is None:
            return
        combined = confirm(
            self.term,
            "Include the combined model (B1 type, PSNet-19 level, steered by B3)?",
            hint="Part of the full run by default. Training PSNet-19 takes about 40 GPU minutes.",
        )
        if combined is None:
            return
        ladder = confirm(
            self.term,
            "Include the improvement ladder, confirmation, final models and full report?",
            hint="Several GPU hours. 'No' stops after the primary experiments.",
        )
        if ladder is None:
            return
        chosen = [
            *reuse,
            *([] if combined else ["--no-combined"]),
            *([] if ladder else ["--no-ladder"]),
        ]
        argv = ["full-run", "--device", device, *chosen]
        plan = ["full-run", "--dry-run", *chosen]
        if self._execute(plan, prompt="continue") != 0:
            return
        start = confirm(
            self.term,
            "Start the full run now?",
            default=False,
            hint="It can be stopped with Ctrl+C and resumed later from the same point.",
        )
        force = self._force() if start else None
        if force is not None:
            self._execute(argv + force)

    def _force(self) -> list[str] | None:
        """Ask before starting beside unfinished runs; return extra arguments or ``None``."""
        from data_in_beef.experiments.pipeline import active_runs  # noqa: PLC0415

        busy = active_runs(self.paths.runs_dir)
        if not busy:
            return []
        names = ", ".join(run.name for run in busy[:_SHOWN]) + (" …" if len(busy) > _SHOWN else "")
        answer = select(
            self.term,
            "Unfinished runs were written to in the last 15 minutes",
            [
                Choice(
                    "Another experiment is still running: wait",
                    "wait",
                    "Nothing starts. Try again when it has finished.",
                ),
                Choice(
                    "They were interrupted (e.g. Ctrl+C): start anyway",
                    "force",
                    "Adds --force. Interrupted stages are simply run again.",
                ),
            ],
            subtitle=names,
        )
        return ["--force"] if answer == "force" else None

    def _stages(self) -> None:
        from data_in_beef.experiments.pipeline import (  # noqa: PLC0415
            PipelineOptions,
            plan,
        )

        reuse = self._reuse(selected=True)
        if reuse is None:
            return
        manifest = None
        if "--adopt" in reuse:
            from data_in_beef.config import read_yaml  # noqa: PLC0415

            manifest = read_yaml(self.config_dir / "full_run.yaml")
        options = PipelineOptions(
            self.state_dir, self.outputs_dir, adopt=manifest, fresh="--fresh" in reuse
        )
        statuses = plan(self.paths, self.config_dir, options)
        choices = [
            Choice(
                f"{s.stage.key:30} {s.action}",
                s.stage.key,
                f"{s.stage.title} — {s.reason}",
            )
            for s in statuses
            if s.stage.key != "prepare"
        ]
        picked = checklist(
            self.term,
            "Run selected stages",
            choices,
            subtitle="done = up to date · adopt = reuse an earlier run · run/rerun = will train",
        )
        if not picked:
            return
        device = self._device()
        if device is None:
            return
        export = confirm(self.term, "Export all figures and tables afterwards?")
        if export is None:
            return
        force = self._force()
        if force is None:
            return
        argv = ["full-run", "--only", *picked, "--device", device, *reuse, *force]
        self._execute(argv + ([] if export else ["--no-export"]))

    def _experiment(self) -> None:
        from data_in_beef.experiments.outputs import describe_presets  # noqa: PLC0415

        presets = describe_presets(self.config_dir)
        chosen = select(
            self.term,
            "Run one experiment: choose a preset",
            [
                Choice(
                    p.title,
                    str(i),
                    p.path.as_posix()
                    + (f" · protocols {', '.join(p.protocols)}" if p.protocols else ""),
                )
                for i, p in enumerate(presets)
            ],
        )
        if chosen is None:
            return
        preset = presets[int(chosen)]
        config = preset.path.as_posix()
        if preset.kind == "audit":
            self._execute(["audit", "--config", config])
            return
        protocol = (
            preset.protocols[0]
            if len(preset.protocols) == 1
            else select(
                self.term,
                "Split protocol",
                [Choice(p.upper(), p, _PROTOCOL_HINTS.get(p, "")) for p in preset.protocols],
            )
        )
        if protocol is None:
            return
        argv = ["evaluate", "--config", config, "--protocol", protocol]
        if preset.kind == "aggregation":
            reference = self._pick_run("Reference PSNet P1 run", "psnet-hsi_p1")
            if reference is None:
                return
            argv += ["--reference-run", reference]
        if preset.kind in ("psnet", "aggregation"):
            device = self._device()
            if device is None:
                return
            argv += ["--device", device]
        if preset.kind in ("psnet", "baselines") and protocol == "p1":
            control = confirm(
                self.term,
                "Run as the permutation control (E7, shuffled labels)?",
                default=False,
                hint="A sanity check that should score at chance level.",
            )
            if control is None:
                return
            if control:
                argv.append("--permutation-control")
        self._execute(argv)

    def _pick_run(self, title: str, contains: str | None = None) -> str | None:
        from data_in_beef.experiments.outputs import list_runs  # noqa: PLC0415

        runs = list(
            reversed(list_runs(self.paths.runs_dir, contains=contains, include_superseded=False))
        )
        if not runs:
            self._say("No completed runs found" + (f" matching '{contains}'." if contains else "."))
            return None
        choices = [
            Choice(
                run.name,
                (self.paths.runs_dir / run.name).as_posix(),
                ", ".join(f"{k} {v:.3f}" for k, v in run.metrics.items()),
            )
            for run in runs
        ]
        return select(self.term, title, choices, subtitle="Newest first.")

    def _export(self) -> None:
        sources = []
        if (self.state_dir / "state.json").is_file():
            sources.append(
                Choice(
                    "Results of the full run",
                    "state",
                    f"Everything recorded in {self.state_dir.as_posix()}, with the full report",
                )
            )
        if (self.config_dir / "full_run.yaml").is_file():
            sources.append(
                Choice(
                    "Runs listed in configs/full_run.yaml",
                    "manifest",
                    "The earlier manifest, including runs superseded by ADR-0012",
                )
            )
        source = select(self.term, "Export: which results?", sources)
        if source is None:
            return
        argv = ["export", "--state", self.state_dir.as_posix()]
        if source == "manifest":
            argv = ["export", "--manifest", _FULL_RUN_MANIFEST]
        if self._execute(argv, pause=False) == 0:
            self._offer_open(self.outputs_dir)
        else:
            self._pause()

    def _plots(self) -> None:
        run = self._pick_run("Draw the plots of one run")
        if run is None:
            return
        if self._execute(["plots", run], pause=False) == 0:
            self._offer_open(self.outputs_dir / "plots" / Path(run).name)
        else:
            self._pause()

    def _predict(self) -> None:
        from data_in_beef.experiments.outputs import find_models  # noqa: PLC0415

        models = find_models(self.paths.runs_dir)
        if not models:
            self._say("No saved models yet. A full run (or train-final) creates them.")
            return
        model = select(
            self.term,
            "Choose a saved model",
            [Choice(f"{m.parent.name}/{m.name}", m.as_posix()) for m in models],
        )
        if model is None:
            return
        target = select(
            self.term,
            "Which patties?",
            [
                Choice("All 240 patties", "all"),
                Choice("Type patty codes", "codes", "Five-digit codes, e.g. 20304 31005"),
            ],
        )
        if target is None:
            return
        if target == "codes":
            codes = self.term.ask("Patty codes separated by spaces: ").split()
            if not codes:
                return
            selection = ["--codes", *codes]
        else:
            selection = ["--all"]
        device = self._device()
        if device is not None:
            self._execute(["predict", "--model", model, *selection, "--device", device])

    def _offer_open(self, folder: Path) -> None:
        self.term.line()
        if not self.term.interactive:
            self._pause()
            return
        answer = confirm(self.term, f"Open {folder.as_posix()} now?", default=True)
        if answer and folder.exists():
            _open_folder(folder)

    def _open_outputs(self) -> None:
        if not self.outputs_dir.exists():
            self._say("There is no outputs folder yet. Export or run the project first.")
            return
        _open_folder(self.outputs_dir)


_PROTOCOL_HINTS = {
    "p1": "Repeated 5 × 5 stratified CV by patty (main estimate)",
    "p2": "Ten random 70:30 splits, as in the published study",
    "p3": "Leave one acquisition day out (day-confound stress test)",
}


def run_menu(  # noqa: PLR0913 - explicit locations and injectable terminal
    dispatch: Dispatch,
    paths: PathsConfig,
    *,
    base_args: Sequence[str] = (),
    config_dir: Path = Path("configs"),
    outputs_dir: Path = Path("outputs"),
    state_dir: Path = Path("runs/full-run"),
    terminal: Terminal | None = None,
) -> int:
    """Open the interactive menu; ``dispatch`` runs a command line and returns its exit code."""
    if terminal is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        terminal = Terminal(interactive=interactive, styled=interactive and _enable_ansi())
    menu = Menu(dispatch, terminal, paths, list(base_args), config_dir, outputs_dir, state_dir)
    try:
        return menu.run()
    except KeyboardInterrupt:
        terminal.line()
        return _INTERRUPTED
