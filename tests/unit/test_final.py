from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from data_in_beef.config import EvaluationConfig, P1Config, PSNetConfig
from data_in_beef.errors import ConfigError
from data_in_beef.experiments.final import select_final_epochs
from data_in_beef.utils.runs import RunWriter


def _reference(path, *, permutation=False, protocol="p1", epochs=(12, 24, 18)):
    config = PSNetConfig(evaluation=EvaluationConfig(p1=P1Config(3, 1)))
    run = RunWriter(path)
    run.write_json(
        "config.json", {**dataclasses.asdict(config), "permutation_control": permutation}
    )
    run.write_csv(
        "fold_metrics.csv",
        pd.DataFrame(
            {
                "protocol": protocol,
                "repeat": 0,
                "fold": range(len(epochs)),
                "best_epoch": epochs,
                "t1_balanced_accuracy": float("nan"),
            }
        ),
    )
    run.mark_done()
    return config


def test_final_epoch_selection_ignores_test_metrics(tmp_path):
    config = _reference(tmp_path / "p1")
    assert select_final_epochs(tmp_path / "p1", config) == 18
    with pytest.raises(ConfigError, match="configuration"):
        select_final_epochs(tmp_path / "p1", dataclasses.replace(config, n_boot=0))
    with pytest.raises(ConfigError, match="incomplete"):
        select_final_epochs(tmp_path / "absent", config)


@pytest.mark.parametrize(
    "settings",
    [
        {"permutation": True},
        {"protocol": "p2"},
        {"epochs": (12, 24)},
        {"epochs": (0, 24, 18)},
        {"epochs": (12, float("nan"), 18)},
        {"epochs": (12, 24.5, 18)},
    ],
)
def test_final_rejects_unsuitable_reference(tmp_path, settings):
    config = _reference(tmp_path / "reference", **settings)
    with pytest.raises(ConfigError):
        select_final_epochs(tmp_path / "reference", config)
