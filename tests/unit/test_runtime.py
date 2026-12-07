from __future__ import annotations

import os

import numpy as np
import pytest
from scipy.special import softmax

from data_in_beef.cli import main
from data_in_beef.experiments.outputs import list_runs
from data_in_beef.models.chemometrics import fit_temperature
from data_in_beef.utils import runtime
from data_in_beef.utils.parallel import resolve_workers, threads_per_worker
from data_in_beef.utils.runs import RunWriter, read_superseded, record_superseded


def test_worker_resolution(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 28)
    assert resolve_workers("auto", 25, gpu=True) == 6
    assert resolve_workers("auto", 25, gpu=False) == 7
    assert resolve_workers("auto", 3, gpu=True) == 3  # never more workers than folds
    assert resolve_workers(4, 25, gpu=True) == 4
    assert resolve_workers(1, 25, gpu=True) == 1
    with pytest.raises(ValueError, match="at least 1"):
        resolve_workers(0, 25, gpu=True)
    assert threads_per_worker(6) == 4
    assert threads_per_worker(100) == 1


def test_thread_limit_is_inherited_through_the_environment(monkeypatch):
    for name in runtime.THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    runtime.limit_native_threads(3)
    assert all(os.environ[name] == "3" for name in runtime.THREAD_VARIABLES)
    with pytest.raises(ValueError, match="positive"):
        runtime.limit_native_threads(0)
    with runtime.keep_awake():  # must not fail on any system
        pass
    assert isinstance(runtime.opt_out_of_power_throttling(), bool)


def test_fit_temperature_recovers_a_known_temperature():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(4000, 4))
    labels = np.asarray([rng.choice(4, p=p) for p in softmax(scores / 0.25, axis=1)])
    assert fit_temperature(scores, labels.astype(float)) == pytest.approx(0.25, rel=0.1)


def test_superseded_runs_are_indexed_and_filtered(tmp_path):
    runs = tmp_path / "runs"
    old, new = RunWriter(runs / "20261201-000000_a_p1"), RunWriter(runs / "20261202-000000_a_p1")
    old.mark_done()
    new.mark_done()
    record_superseded(runs, old.path, "models.a.p1: preset changed", new.path)
    index = read_superseded(runs)
    assert index[old.path.name]["replaced_by"] == new.path.name
    listed = list_runs(runs)
    assert [r.superseded for r in listed] == ["models.a.p1: preset changed", ""]
    assert [r.name for r in list_runs(runs, include_superseded=False)] == [new.path.name]


@pytest.mark.parametrize("value", ["0", "-2", "many"])
def test_invalid_workers_are_rejected(value):
    with pytest.raises(SystemExit) as excinfo:
        main(["full-run", "--dry-run", "--workers", value])
    assert excinfo.value.code == 2
