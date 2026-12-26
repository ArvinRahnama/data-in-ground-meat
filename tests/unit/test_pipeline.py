from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest
import yaml

from data_in_beef.config import PathsConfig
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation import export, reporting
from data_in_beef.experiments import combine, pipeline
from data_in_beef.utils.runs import RunWriter, read_superseded

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
OUTDATED: set[str] = set()  # fake runs whose preset changed since they were made


def test_stage_table_is_ordered_unique_and_complete():
    produced: set[str] = set()
    keys = [stage.key for stage in pipeline.STAGES]
    assert len(keys) == len(set(keys))
    for stage in pipeline.STAGES:
        assert set(stage.inputs) <= produced, stage.key
        assert not set(stage.outputs) & produced, stage.key
        produced |= set(stage.outputs)
    manifest = pipeline.nest_manifest(dict.fromkeys(produced, "x"))
    assert set(manifest["models"]) >= reporting._REQUIRED_MODELS
    assert set(manifest["ablations"]) >= reporting._REQUIRED_ABLATIONS
    assert {"audit", "maps", "importance_psnet", "importance_b1", "sensitivity"} <= set(
        manifest["auxiliary"]
    )
    assert set(manifest["controls"]) == {"b1", "psnet", "psnet19", "combined"}
    assert {"psnet19_hsi", "combined_hsi"} <= set(manifest["models"])


def test_only_the_combined_model_is_optional_and_nothing_else_depends_on_it():
    combined = {s.key for s in pipeline.STAGES if s.combined}
    assert combined == {
        *(f"{name}-{p}" for name in ("psnet19_hsi", "combined_hsi") for p in ("p1", "p2", "p3")),
        "control-psnet19",
        "control-combined",
    }
    outputs = {o for s in pipeline.STAGES if s.combined for o in s.outputs}
    assert not any(outputs & set(s.inputs) for s in pipeline.STAGES if not s.combined)


def test_combined_stages_choose_the_width_once_and_reuse_it(tmp_path, monkeypatch):
    calls = []

    def fake_combination(paths, type_run, level_runs, *, level_width=None):
        run = RunWriter(tmp_path / f"combined-{len(calls)}")
        calls.append((type_run.name, [r.name for r in level_runs], level_width))
        chosen = 1.5 if level_width == "inner" else level_width
        sources = {"type_run": str(type_run), "level_run": str(level_runs[0])}
        run.write_json("config.json", {"model": "combined", "level_width": chosen, **sources})
        if level_width == "inner":
            run.write_text("level_width_selection.csv", "level_width\n1.5\n")
        run.mark_done()
        return run.path

    monkeypatch.setattr(combine, "run_combination", fake_combination)
    stages = {s.key: s for s in pipeline.STAGES}
    names = ("combined_hsi-p1", "combined_hsi-p2", "control-combined")
    entries = {k: str(tmp_path / k) for name in names for k in stages[name].inputs}
    ctx = pipeline.Context(_paths(tmp_path), CONFIGS, "cpu", entries)
    for name in names:
        outputs = stages[name].execute(ctx)
        ctx.entries.update(outputs)
        assert stages[name].accepts(ctx, outputs)
    assert calls == [
        ("models.b1_hsi.p1", ["models.psnet19_hsi.p1"], "inner"),
        ("models.b1_hsi.p2", ["models.psnet19_hsi.p2"], 1.5),
        ("controls.b1", ["controls.psnet19"], 1.5),
    ]
    # A run steered with another width, or made from another type run, is not reused.
    p2 = stages["combined_hsi-p2"]
    offered = {"models.combined_hsi.p2": ctx.entries["models.combined_hsi.p2"]}
    ctx.entries["models.b1_hsi.p2"] = str(tmp_path / "another")
    assert not p2.accepts(ctx, offered)
    ctx.entries["models.b1_hsi.p2"] = entries["models.b1_hsi.p2"] = str(
        tmp_path / "models.b1_hsi.p2"
    )
    assert p2.accepts(ctx, offered)
    ctx.entries["models.combined_hsi.p1"] = offered["models.combined_hsi.p2"]
    assert not stages["combined_hsi-p1"].accepts(
        ctx, {"models.combined_hsi.p1": offered["models.combined_hsi.p2"]}
    )


def test_manifest_round_trip_keeps_specifications():
    manifest = yaml.safe_load((CONFIGS / "full_run.yaml").read_text(encoding="utf-8"))
    flat = pipeline.flatten_manifest(manifest)
    assert flat["models.psnet_hsi.p3"] == manifest["models"]["psnet_hsi"]["p3"]
    assert flat["ablations.A5_vote"]["table"] == "vote/predictions.csv"
    assert pipeline.nest_manifest(flat) == manifest


def _paths(tmp_path: Path) -> PathsConfig:
    return PathsConfig(tmp_path / "data", tmp_path / "cache", tmp_path / "runs")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    calls: list[str] = []
    OUTDATED.clear()

    def make(name: str, inputs: tuple[str, ...]) -> pipeline.Stage:
        key = f"models.{name}.p1"

        def execute(ctx: pipeline.Context) -> dict[str, str]:
            calls.append(name)
            run = RunWriter(ctx.paths.runs_dir / f"{name}-{len(calls)}")
            run.mark_done()
            return {key: str(run.path)}

        def accepts(ctx: pipeline.Context, offered: dict[str, str]) -> bool:
            return all("bad" not in v and v not in OUTDATED for v in offered.values())

        return pipeline.Stage(name, name, (key,), inputs, execute, accepts)

    stages = (make("a", ()), make("b", ("models.a.p1",)))
    monkeypatch.setattr(pipeline, "STAGES", stages)
    monkeypatch.setattr(pipeline, "PRIMARY_OUTPUTS", ("models.a.p1", "models.b.p1"))
    exports: list[dict] = []

    def fake_export(manifest, outputs_dir, **kwargs):
        exports.append(manifest)
        return outputs_dir / "export"

    monkeypatch.setattr(export, "export_outputs", fake_export)
    options = pipeline.PipelineOptions(tmp_path / "state", tmp_path / "outputs", ladder=False)
    return calls, exports, options


def test_pipeline_resumes_and_reruns_stale_downstream_stages(tmp_path, fake):
    calls, exports, options = fake
    paths = _paths(tmp_path)
    assert [s.action for s in pipeline.plan(paths, CONFIGS, options)] == ["run", "run"]
    assert pipeline.run_pipeline(paths, CONFIGS, options) == tmp_path / "outputs" / "export"
    assert calls == ["a", "b"]
    assert set(exports[-1]["models"]) == {"a", "b"}
    assert [s.action for s in pipeline.plan(paths, CONFIGS, options)] == ["done", "done"]
    pipeline.run_pipeline(paths, CONFIGS, options)
    assert calls == ["a", "b"]
    # An interrupted or deleted upstream run is re-run, and so is everything after it.
    (paths.runs_dir / "a-1" / "DONE").unlink()
    statuses = pipeline.plan(paths, CONFIGS, options)
    assert [(s.action, s.reason) for s in statuses] == [
        ("rerun", "incomplete"),
        ("rerun", "inputs changed"),
    ]
    pipeline.run_pipeline(paths, CONFIGS, options)
    assert calls == ["a", "b", "a", "b"]
    # The replaced runs are indexed as superseded (known issue 14).
    superseded = read_superseded(paths.runs_dir)
    assert set(superseded) == {"a-1", "b-2"}
    assert superseded["a-1"]["replaced_by"] == "a-3"


def test_pipeline_adopts_only_runs_that_still_match(tmp_path, fake):
    calls, _, options = fake
    paths = _paths(tmp_path)
    good, bad = RunWriter(tmp_path / "good"), RunWriter(tmp_path / "bad")
    good.mark_done()
    bad.mark_done()
    adopted = pipeline.PipelineOptions(
        options.state_dir,
        options.outputs_dir,
        adopt={"models": {"a": {"p1": str(good.path)}, "b": {"p1": str(bad.path)}}},
        ladder=False,
    )
    statuses = pipeline.plan(paths, CONFIGS, adopted)
    assert [s.action for s in statuses] == ["adopt", "rerun"]
    pipeline.run_pipeline(paths, CONFIGS, adopted)
    assert calls == ["b"]
    state = yaml.safe_load((options.state_dir / "state.json").read_text(encoding="utf-8"))
    assert state["entries"]["models.a.p1"] == str(good.path)
    assert [h["stage"] for h in state["history"]] == ["b"]


def test_pipeline_refuses_to_start_beside_an_active_experiment(tmp_path, fake):
    calls, _, options = fake
    paths = _paths(tmp_path)
    active = paths.runs_dir / "20261206-000000_psnet-hsi_p1"
    active.mkdir(parents=True)
    (active / "run.log").write_text("epoch 3", encoding="utf-8")
    with pytest.raises(ConfigError, match="appears to be running"):
        pipeline.run_pipeline(paths, CONFIGS, options)
    old = 3600 * 24
    os.utime(active / "run.log", (os.path.getatime(active / "run.log") - old,) * 2)
    pipeline.run_pipeline(paths, CONFIGS, options)
    assert calls == ["a", "b"]


def test_only_runs_the_selection_and_rejects_stale_inputs(tmp_path, fake):
    calls, exports, options = fake
    paths = _paths(tmp_path)
    only_b = dataclasses.replace(options, only=frozenset({"b"}))
    statuses = pipeline.plan(paths, CONFIGS, only_b)
    assert [s.action for s in statuses] == ["skip", "run"]
    with pytest.raises(ConfigError, match="b needs a"):
        pipeline.run_pipeline(paths, CONFIGS, only_b)
    with pytest.raises(ConfigError, match="unknown stages"):
        pipeline.check_selection(statuses, frozenset({"nope"}))
    only_a = dataclasses.replace(options, only=frozenset({"a"}), export=False)
    assert pipeline.run_pipeline(paths, CONFIGS, only_a) is None
    assert calls == ["a"]
    assert exports == []
    pipeline.run_pipeline(paths, CONFIGS, only_b)
    assert calls == ["a", "b"]
    assert pipeline.stage_keys() == ("a", "b")


def test_the_combined_model_runs_by_default_and_can_be_left_out(tmp_path, fake, monkeypatch):
    calls, exports, options = fake
    paths = _paths(tmp_path)
    a, b = pipeline.STAGES
    monkeypatch.setattr(pipeline, "STAGES", (a, dataclasses.replace(b, combined=True)))
    without = dataclasses.replace(options, combined=False)
    assert [s.action for s in pipeline.plan(paths, CONFIGS, without)] == ["run", "skip"]
    pipeline.run_pipeline(paths, CONFIGS, without)
    assert calls == ["a"]
    assert set(exports[-1]["models"]) == {"a"}
    with pytest.raises(ConfigError, match="--no-combined leaves out"):
        pipeline.run_pipeline(paths, CONFIGS, dataclasses.replace(without, only=frozenset({"b"})))
    assert options.combined
    pipeline.run_pipeline(paths, CONFIGS, options)
    assert calls == ["a", "b"]
    assert set(exports[-1]["models"]) == {"a", "b"}
    # Its results stay recorded, but a later run without it does not report them.
    pipeline.run_pipeline(paths, CONFIGS, without)
    assert calls == ["a", "b"]
    assert set(exports[-1]["models"]) == {"a"}
    assert [s.action for s in pipeline.plan(paths, CONFIGS, options)] == ["done", "done"]


def test_a_changed_preset_reruns_a_completed_stage(tmp_path, fake):
    calls, _, options = fake
    paths = _paths(tmp_path)
    pipeline.run_pipeline(paths, CONFIGS, options)
    state = yaml.safe_load((options.state_dir / "state.json").read_text(encoding="utf-8"))
    OUTDATED.add(state["entries"]["models.a.p1"])
    statuses = pipeline.plan(paths, CONFIGS, options)
    assert [(s.action, s.reason) for s in statuses] == [
        ("rerun", "its preset changed since it was made"),
        ("rerun", "inputs changed"),
    ]
    pipeline.run_pipeline(paths, CONFIGS, options)
    assert calls == ["a", "b", "a", "b"]


def test_fresh_run_retrains_everything_and_keeps_the_old_state(tmp_path, fake):
    calls, _, options = fake
    paths = _paths(tmp_path)
    assert pipeline.reuse_summary(paths, CONFIGS, options).earlier is None
    pipeline.run_pipeline(paths, CONFIGS, options)
    summary = pipeline.reuse_summary(paths, CONFIGS, options)
    assert (summary.to_run, summary.reusable, summary.total) == (0, 2, 2)
    assert summary.earlier is not None
    fresh = dataclasses.replace(options, fresh=True, adopt={"models": {"a": {"p1": "x"}}})
    assert [(s.action, s.reason) for s in pipeline.plan(paths, CONFIGS, fresh)] == [
        ("run", pipeline.FRESH_REASON),
        ("run", pipeline.FRESH_REASON),
    ]
    pipeline.run_pipeline(paths, CONFIGS, fresh)
    assert calls == ["a", "b", "a", "b"]
    assert len(list((options.state_dir / "archive").glob("state-*.json"))) == 1
    assert set(read_superseded(paths.runs_dir)) == {"a-1", "b-2"}
    # Afterwards, reusing continues from the fresh results.
    assert [s.action for s in pipeline.plan(paths, CONFIGS, options)] == ["done", "done"]


def test_fresh_selection_only_forgets_the_selected_stages(tmp_path, fake):
    calls, _, options = fake
    paths = _paths(tmp_path)
    pipeline.run_pipeline(paths, CONFIGS, options)
    only_a = dataclasses.replace(options, fresh=True, only=frozenset({"a"}), export=False)
    assert [s.action for s in pipeline.plan(paths, CONFIGS, only_a)] == ["run", "skip"]
    pipeline.run_pipeline(paths, CONFIGS, only_a)
    assert calls == ["a", "b", "a"]
    statuses = pipeline.plan(paths, CONFIGS, options)
    assert [(s.action, s.reason) for s in statuses] == [
        ("done", "complete and up to date"),
        ("rerun", "inputs changed"),
    ]


def test_a_replaced_ladder_state_marks_its_unused_runs_old(tmp_path):
    runs, state = tmp_path / "runs", tmp_path / "state"
    made = {}
    for name in ("primary", "r1", "r2-old", "r2-new", "maps-old", "final-old"):
        made[name] = RunWriter(runs / name)
        made[name].mark_done()
    old_report, new_report = runs / "full-report-aaa", runs / "full-report-bbb"
    old_report.mkdir()
    shared = {"models": {"psnet_hsi": {"p1": str(made["primary"].path)}}}
    old = {
        **shared,
        "ladder": [
            {"hsi": {"p1": str(made["r1"].path)}},
            {"hsi": {"p1": str(made["r2-old"].path)}},
        ],
        "confirmation": {"b1_hsi": {"p3": str(made["primary"].path)}},
        "auxiliary": {"attention_maps": str(made["maps-old"].path)},
        "final_models": {"hsi": str(made["final-old"].path)},
    }
    new = {
        **shared,
        "ladder": [
            {"hsi": {"p1": str(made["r1"].path)}},
            {"hsi": {"p1": str(made["r2-new"].path)}},
        ],
    }
    for tag, manifest in (("aaa", old), ("bbb", new)):
        RunWriter(state / f"ladder-{tag}").write_json("manifest.json", manifest)
    pipeline._supersede_ladder(runs, state, old_report, new_report)
    marked = read_superseded(runs)
    assert set(marked) == {"r2-old", "maps-old", "final-old", "full-report-aaa"}
    assert marked["r2-old"]["replaced_by"] == "full-report-bbb"
