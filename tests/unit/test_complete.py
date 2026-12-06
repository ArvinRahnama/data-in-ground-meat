from __future__ import annotations

import copy
import json

import pytest

from data_in_beef.config import PathsConfig
from data_in_beef.errors import ConfigError
from data_in_beef.experiments import complete
from data_in_beef.utils.runs import RunWriter


@pytest.mark.parametrize("stop_rung", [None, "R2", "R4"])
def test_workflow_recovers_without_repeating_completed_runs(tmp_path, monkeypatch, stop_rung):  # noqa: PLR0915 - interruption and recovery scenario
    paths = PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")
    state, destination = tmp_path / "state", tmp_path / "report"
    original = RunWriter(tmp_path / "original")
    original.mark_done()
    initial = {
        "models": {
            name: dict.fromkeys(("p1", "p2", "p3"), str(original.path))
            for name in (
                "psnet_hsi",
                "psnet_micronir",
                "b1_hsi",
                "b2_hsi",
                "rh_hsi",
                "b1_micronir_mean",
                "b2_micronir_mean",
                "rh_micronir_mean",
            )
        },
    }
    unchanged = copy.deepcopy(initial)
    events = []
    interrupted = False

    def finished(label):
        events.append(label)
        run = RunWriter(paths.runs_dir / str(len(events)))
        run.mark_done()
        return run.path

    def trigger(_manifest, previous=None):
        met = stop_rung is None or (previous and previous["rung"] == stop_rung)
        return {"missed": [] if met else ["H1"]}

    def ladder(_paths, config, protocol, rung, **kwargs):
        nonlocal interrupted
        key = (rung, config.source.kind, protocol, kwargs["confirmation"])
        if not interrupted and len(events) == 1:
            interrupted = True
            raise RuntimeError("simulated interruption")
        return finished(key)

    def baselines(*args, **kwargs):
        return [finished(("baseline", args[2], k)) for k in ("b1", "b2", "rh")]

    def report(manifest, target):
        run = RunWriter(target)
        run.write_json("run_manifest.json", manifest)
        run.mark_done()

    monkeypatch.setattr(complete, "_trigger", trigger)
    monkeypatch.setattr(complete, "run_ladder_rung", ladder)
    monkeypatch.setattr(complete, "run_baselines", baselines)
    monkeypatch.setattr(complete, "read_predictions", lambda _: None)
    monkeypatch.setattr(complete, "run_fusion", lambda *a, **k: finished(("fusion", str(a[1]))))
    monkeypatch.setattr(complete, "run_maps", lambda *a, **k: finished("attention_maps"))
    monkeypatch.setattr(complete, "run_final", lambda *a, **k: finished("final"))
    monkeypatch.setattr(complete, "run_selected_final", lambda *a, **k: finished("selected"))
    monkeypatch.setattr(complete, "predict_selected", lambda *a, **k: finished("prediction"))
    monkeypatch.setattr(complete, "write_full_report", report)
    if stop_rung is not None:
        with pytest.raises(RuntimeError, match="interruption"):
            complete.run_remaining(paths, initial, state, destination)
        assert not (state / "DONE").exists()
        first_event = events[0]
        complete.run_remaining(paths, initial, state, destination)
        assert events.count(first_event) == 1
    else:
        complete.run_remaining(paths, initial, state, destination)
    assert initial == unchanged
    saved = json.loads((state / "manifest.json").read_text())
    assert (state / "DONE").exists()
    assert saved.get("selected_rung") == stop_rung
    if stop_rung:
        assert saved["ladder"][-1]["rung"] == stop_rung
        assert saved["confirmation_ladder"][-1]["rung"] == stop_rung
        assert saved["confirmation"]["psnet_hsi"]["p3"] == saved["ladder"][-1]["hsi"]["p3"]
        assert ("attention_maps" in saved.get("auxiliary", {})) == (stop_rung == "R4")
    count = len(events)
    assert complete.run_remaining(paths, initial, state, destination) == destination
    assert len(events) == count
    with pytest.raises(ConfigError, match="resume request differs"):
        complete.run_remaining(paths, initial, state, tmp_path / "other-report")
    # A crash after report publication but before the state marker must also be recoverable.
    (state / "DONE").unlink()
    assert complete.run_remaining(paths, initial, state, destination) == destination
    assert len(events) == count


def test_r1_ledger_adopts_only_complete_runs_matching_current_presets(tmp_path, monkeypatch):
    import dataclasses  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    configs = Path(__file__).resolve().parents[2] / "configs"
    current = {
        instrument: complete._psnet_config(instrument, configs)
        for instrument in ("hsi", "micronir")
    }

    def run_with(name, config, *, done=True):
        writer = RunWriter(tmp_path / name)
        snapshot = {**dataclasses.asdict(config), "model": "psnet_ensemble", "rung": "R1"}
        writer.write_json("config.json", {**snapshot, "permutation_control": False})
        if done:
            writer.mark_done()
        return str(writer.path)

    outdated = dataclasses.replace(
        current["micronir"],
        training=dataclasses.replace(
            current["micronir"].training, pixels_per_patty=5, sample_with_replacement=False
        ),
    )
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "runs.json").write_text(
        json.dumps(
            {
                "hsi": {
                    "p1": run_with("hsi_p1", current["hsi"]),
                    "p2": run_with("hsi_p2", current["hsi"], done=False),
                },
                "micronir": {"p1": run_with("micronir_p1", outdated)},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(complete, "_trigger", lambda manifest, previous=None: {"missed": ["G1"]})
    step = complete._import_r1_ledger(ledger, {}, configs)
    assert step["rung"] == "R1"
    assert step["trigger"] == {"missed": ["G1"]}
    assert set(step["hsi"]) == {"p1"}
    assert step["micronir"] == {}
    assert complete._import_r1_ledger(tmp_path / "missing", {}, configs) is None
