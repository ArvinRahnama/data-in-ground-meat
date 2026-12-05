from __future__ import annotations

import pandas as pd
import pytest

from data_in_beef.cli import main
from data_in_beef.config import AggregationConfig, from_mapping
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.ablation_reporting import verify_mean_replay, write_aggregation_report
from data_in_beef.utils.runs import RunWriter


def _row():
    return pd.DataFrame(
        [
            {
                "protocol": "p1",
                "repeat": 0,
                "fold": 0,
                "code": "10101",
                "cell": "C-0",
                "day": "day_a",
                "true_type": "C",
                "true_level": 0,
                "true_compliance": "C",
                "pred_type": "C",
                "pred_compliance": "C",
                "n_instances": 3,
                "p_C": 0.7,
                "p_PP": 0.1,
                "p_SP": 0.1,
                "p_CP": 0.1,
                "lvl_PP": 1.0,
                "lvl_SP": 2.0,
                "lvl_CP": 3.0,
                "pred_level": 0.0,
            }
        ]
    )


@pytest.mark.parametrize(
    "problem", ["identity", "probability", "decision", "duplicate", "nonfinite"]
)
def test_replay_check_rejects_differences(problem):
    original = _row()
    changed = original.copy()
    if problem == "duplicate":
        changed = pd.concat([changed, changed], ignore_index=True)
    else:
        field, value = {
            "identity": ("code", "10102"),
            "probability": ("p_C", 0.6),
            "decision": ("pred_type", "PP"),
            "nonfinite": ("lvl_PP", float("nan")),
        }[problem]
        changed.loc[0, field] = value
    with pytest.raises(ConfigError, match="replay"):
        verify_mean_replay(original, changed)


def test_replay_check_accepts_row_order_and_integer_dtypes():
    original = pd.concat([_row(), _row().assign(code="10102")], ignore_index=True)
    replay = original.iloc[::-1].copy()
    replay["n_instances"] = replay.n_instances.astype("int32")
    assert verify_mean_replay(original, replay) == 0


def test_report_requires_all_rules(tmp_path):
    with pytest.raises(ConfigError, match="all three"):
        write_aggregation_report(RunWriter(tmp_path), {"mean": _row()}, n_boot=0, seed=0)
    assert not (tmp_path / "ablation_summary.csv").exists()


def test_aggregation_config_and_cli_requirements(tmp_path):
    with pytest.raises(ConfigError, match="non-negative"):
        AggregationConfig(n_boot=-1)
    with pytest.raises(ConfigError, match="unknown"):
        from_mapping(AggregationConfig, {"choose_best": True})
    path = tmp_path / "a5.yaml"
    path.write_text("model: psnet_aggregation\n")
    for extra in (
        [],
        ["--reference-run", "absent", "--repeats", "1"],
        ["--reference-run", "absent", "--permutation-control"],
    ):
        assert main(["evaluate", "--config", str(path), "--protocol", "p1", *extra]) == 1
    assert (
        main(["evaluate", "--config", str(path), "--protocol", "p3", "--reference-run", "absent"])
        == 1
    )
