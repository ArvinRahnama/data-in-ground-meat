from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import pytest

from data_in_beef.config import PathsConfig
from data_in_beef.errors import ConfigError
from data_in_beef.experiments import complete
from data_in_beef.utils.runs import RunWriter, record_superseded

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
MODELS = (
    "psnet_hsi",
    "psnet_micronir",
    "b1_hsi",
    "b2_hsi",
    "rh_hsi",
    "b1_micronir_mean",
    "b2_micronir_mean",
    "rh_micronir_mean",
)


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    """Run the ladder workflow with every expensive step replaced by a recorded event."""
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    original = RunWriter(tmp_path / "original")
    original.mark_done()
    initial = {"models": {n: dict.fromkeys(("p1", "p2", "p3"), str(original.path)) for n in MODELS}}
    events: list[object] = []
    calls: dict[str, int] = {"interruptions": 0}
    # Inner-validation (balanced accuracy, log-loss). By default R2 has the lower log-loss
    # but the lower accuracy, as in the real HSI ladder (known issue 16), and R3 is best.
    settings = {
        "met_after": None,
        "interrupt": False,
        "scores": {"R1": (0.85, 0.70), "R2": (0.71, 0.66), "R3": (0.88, 0.5), "R4": (0.87, 0.4)},
    }
    rung_of: dict[str, str] = {}

    def finished(label, rung=None):
        events.append(label)
        run = RunWriter(paths.runs_dir / str(len(events)))
        run.mark_done()
        if rung is not None:
            rung_of[str(run.path)] = rung
        return run.path

    def trigger(manifest, configuration=None):
        if configuration is None:
            return {"missed": ["H1"]}
        reached = {rung_of.get(path) for runs in configuration.values() for path in runs.values()}
        met = settings["met_after"] in reached
        return {"missed": [] if met else ["H1"]}

    def ladder(_paths, config, protocol, rung, **kwargs):
        if settings["interrupt"] and calls["interruptions"] == 0 and len(events) == 1:
            calls["interruptions"] += 1
            raise RuntimeError("simulated interruption")
        return finished((rung, config.source.kind, protocol, kwargs["confirmation"]), rung)

    def fusion(_paths, run_a, run_b, *args, stack=False, **kwargs):
        rung = "R4" if stack else None
        return finished(("stack" if stack else "fusion", str(run_a)), rung)

    def baselines(*args, **kwargs):
        return [finished(("baseline", args[2], k)) for k in ("b1", "b2", "rh")]

    def report(manifest, target):
        run = RunWriter(target)
        run.write_json("run_manifest.json", manifest)
        run.mark_done()

    monkeypatch.setattr(
        complete, "_inner_score", lambda step, instrument: settings["scores"][step["rung"]]
    )
    monkeypatch.setattr(complete, "_existing_rung", lambda *a, **k: None)
    monkeypatch.setattr(complete, "_trigger", trigger)
    monkeypatch.setattr(complete, "run_ladder_rung", ladder)
    monkeypatch.setattr(complete, "run_baselines", baselines)
    monkeypatch.setattr(complete, "read_predictions", lambda _: None)
    monkeypatch.setattr(complete, "run_fusion", fusion)
    monkeypatch.setattr(complete, "run_maps", lambda *a, **k: finished("attention_maps"))
    monkeypatch.setattr(complete, "run_final", lambda *a, **k: finished("final"))
    monkeypatch.setattr(complete, "run_selected_final", lambda *a, **k: finished("selected"))
    monkeypatch.setattr(complete, "predict_selected", lambda *a, **k: finished("prediction"))
    monkeypatch.setattr(complete, "write_full_report", report)
    return paths, initial, events, settings


def test_untriggered_ladder_only_fits_final_models(workflow, tmp_path, monkeypatch):
    paths, initial, events, _ = workflow
    monkeypatch.setattr(complete, "_trigger", lambda manifest, configuration=None: {"missed": []})
    complete.run_remaining(paths, initial, tmp_path / "state", tmp_path / "report")
    saved = json.loads((tmp_path / "state/manifest.json").read_text())
    assert saved["ladder"] == []
    assert "ladder_outcome" not in saved
    assert events == ["final", "final"]


def test_exhausted_ladder_reports_without_confirmation(workflow, tmp_path):
    paths, initial, events, _ = workflow
    unchanged = copy.deepcopy(initial)
    complete.run_remaining(paths, initial, tmp_path / "state", tmp_path / "report")
    assert initial == unchanged
    saved = json.loads((tmp_path / "state/manifest.json").read_text())
    assert [s["rung"] for s in saved["ladder"]] == ["R1", "R2", "R3", "R4"]
    assert saved["ladder_outcome"] == "exhausted"
    assert saved["selected_rung"] is None
    assert "confirmation" not in saved
    assert "confirmation_ladder" not in saved
    assert not any(e == "selected" for e in events)
    setups = {s["rung"]: s["setup"]["hsi"] for s in saved["ladder"]}
    # R2 is less accurate than R1 on inner validation (despite its lower log-loss), so R3
    # extends the unbinned R1 configuration, and R4 stacks the best configuration so far
    # (R3, with its attention member).
    assert setups["R2"] == {"base": "R1", "binned": True, "attention": False, "stack": False}
    assert setups["R3"] == {"base": "R1", "binned": False, "attention": True, "stack": False}
    assert setups["R4"] == {"base": "R3", "binned": False, "attention": True, "stack": True}
    assert saved["ladder"][-1]["best_after"] == {"hsi": "R3", "micronir": "R3"}
    stacked = [e for e in events if isinstance(e, tuple) and e[0] == "stack"]
    r3_runs = {saved["ladder"][2][i][p] for i in ("hsi", "micronir") for p in ("p1", "p2", "p3")}
    assert {e[1] for e in stacked} == r3_runs
    assert "attention_maps" in saved["auxiliary"]


def test_successful_rung_is_confirmed_and_resumes_after_interruption(workflow, tmp_path):
    paths, initial, events, settings = workflow
    settings.update(met_after="R2", interrupt=True)
    settings["scores"] = {"R1": (0.8, 0.5), "R2": (0.9, 0.3), "R3": (0.85, 0.4), "R4": (0.8, 0.4)}
    state, destination = tmp_path / "state", tmp_path / "report"
    with pytest.raises(RuntimeError, match="interruption"):
        complete.run_remaining(paths, initial, state, destination)
    assert not (state / "DONE").exists()
    first = events[0]
    complete.run_remaining(paths, initial, state, destination)
    assert events.count(first) == 1
    saved = json.loads((state / "manifest.json").read_text())
    assert saved["ladder_outcome"] == "met"
    assert saved["selected_rung"] == "R2"
    assert [s["best_after"]["hsi"] for s in saved["ladder"]] == ["R1", "R2"]
    assert [s["rung"] for s in saved["confirmation_ladder"]] == ["R1", "R2"]
    # The confirmed configuration is R2 on fresh repeats; P3 keeps the original day folds.
    confirmed_r2 = saved["confirmation_ladder"][1]["hsi"]
    assert saved["confirmation"]["psnet_hsi"]["p1"] == confirmed_r2["p1"]
    assert saved["confirmation"]["psnet_hsi"]["p3"] == saved["ladder"][1]["hsi"]["p3"]
    count = len(events)
    assert complete.run_remaining(paths, initial, state, destination) == destination
    assert len(events) == count
    with pytest.raises(ConfigError, match="resume request differs"):
        complete.run_remaining(paths, initial, state, tmp_path / "other-report")
    (state / "DONE").unlink()  # a crash after publishing the report is recoverable
    assert complete.run_remaining(paths, initial, state, destination) == destination
    assert len(events) == count


def test_r1_met_selects_and_confirms_only_r1(workflow, tmp_path):
    paths, initial, events, settings = workflow
    settings.update(met_after="R1")
    complete.run_remaining(paths, initial, tmp_path / "state", tmp_path / "report")
    saved = json.loads((tmp_path / "state/manifest.json").read_text())
    assert [s["rung"] for s in saved["ladder"]] == ["R1"]
    assert saved["ladder_outcome"] == "met"
    assert saved["selected_rung"] == "R1"
    assert [s["rung"] for s in saved["confirmation_ladder"]] == ["R1"]
    assert events.count("selected") == 2


def test_rungs_are_compared_by_accuracy_then_log_loss_then_order(monkeypatch):
    scores = {"R1": (0.9, 0.5), "R2": (0.9, 0.4), "R3": (0.9, 0.4), "R4": (0.8, 0.1)}
    monkeypatch.setattr(complete, "_inner_score", lambda step, instrument: scores[step["rung"]])
    steps = [{"rung": rung} for rung in ("R1", "R2", "R3", "R4")]
    # R4 has by far the lowest log-loss but the lowest accuracy; R2 and R3 tie on both
    # accuracy and log-loss, and the earlier rung wins.
    assert complete._best_rung(steps, ("R1", "R2", "R3", "R4"), "hsi") == "R2"
    assert complete._best_rung(steps, ("R1", "R4"), "hsi") == "R1"


def test_fresh_ladder_never_reuses_runs(workflow, tmp_path, monkeypatch):
    paths, initial, events, settings = workflow
    settings.update(met_after="never")  # no reused run counts as meeting the targets
    reused = RunWriter(tmp_path / "earlier-r1")
    reused.mark_done()
    looked_up: list[str] = []

    def existing(*args, **kwargs):
        looked_up.append(args[3])
        return reused.path

    monkeypatch.setattr(complete, "_existing_rung", existing)
    complete.run_remaining(paths, initial, tmp_path / "fresh", tmp_path / "r1", reuse=False)
    assert looked_up == []
    assert sum(isinstance(e, tuple) and e[0] == "R1" for e in events) == 6
    complete.run_remaining(paths, initial, tmp_path / "reuse", tmp_path / "r2")
    assert set(looked_up) == {"R1", "R2", "R3"}
    saved = json.loads((tmp_path / "reuse/manifest.json").read_text())
    assert saved["ladder"][0]["hsi"]["p1"] == str(reused.path)


def _ladder_run(paths, name, rung, preset, splits, *, done=True, **extra):  # noqa: PLR0913
    run = RunWriter(paths.runs_dir / f"{name}_ladder-{rung.lower()}-hsi_pixels_p1")
    snapshot = {**dataclasses.asdict(preset), "model": "psnet_ensemble", "rung": rung}
    run.write_json("config.json", {**snapshot, "confirmation": False, **extra})
    run.write_text("splits.json", splits)
    if done:
        run.mark_done()
    return run


@pytest.fixture
def lookup(tmp_path, monkeypatch):
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    config = complete._psnet_config("hsi", CONFIGS)
    (paths.runs_dir / "splits").mkdir(parents=True)
    (paths.runs_dir / "splits" / "p1.json").write_text("folds-A", encoding="utf-8")
    monkeypatch.setattr(complete.Catalog, "load", staticmethod(lambda path: None))
    monkeypatch.setattr(complete, "load_folds", lambda path, catalog: path.read_text())
    monkeypatch.setattr(complete, "folds_digest", lambda folds: folds)
    return paths, config


def test_existing_r1_is_reused_only_with_matching_preset_and_folds(lookup):
    paths, config = lookup
    other = dataclasses.replace(config, training=dataclasses.replace(config.training, dropout=0.1))
    _ladder_run(paths, "20261201-000000", "R1", config, "folds-B")  # other folds
    _ladder_run(paths, "20261202-000000", "R1", other, "folds-A")  # other preset
    _ladder_run(paths, "20261204-000000", "R1", config, "folds-A", done=False)  # incomplete
    good = _ladder_run(paths, "20261203-000000", "R1", config, "folds-A").path
    found = complete._existing_rung(paths, config, "p1", "R1", confirmation=False)
    assert found == good
    assert complete._existing_rung(paths, config, "p1", "R1", confirmation=True) is None
    record_superseded(paths.runs_dir, good, "replaced", None)
    assert complete._existing_rung(paths, config, "p1", "R1", confirmation=False) is None


def test_existing_replay_needs_the_same_reference_and_binning(lookup, tmp_path):
    paths, config = lookup
    reference, other_reference = tmp_path / "r1-a", tmp_path / "r1-b"

    def replay(name, source, binned):
        run = _ladder_run(paths, name, "R3", config, "folds-A", done=False, binned=binned)
        for fold in ("p1-r0-f0", "p1-r0-f1"):
            run.write_json(
                f"fit_details/{fold}.json",
                {"rung": "R3", "binned": binned, "reference": str(source.resolve())},
            )
        run.mark_done()
        return run.path

    replay("20261201-000000", other_reference, False)  # replays another R1 run
    replay("20261202-000000", reference, True)  # binned inference
    good = replay("20261203-000000", reference, False)

    def find(binned, source=reference):
        return complete._existing_rung(
            paths, config, "p1", "R3", confirmation=False, reference=source, binned=binned
        )

    assert find(False) == good
    assert find(True) == paths.runs_dir / "20261202-000000_ladder-r3-hsi_pixels_p1"
    assert find(False, tmp_path / "r1-c") is None
    assert complete._existing_rung(paths, config, "p1", "R3", confirmation=False) is None
