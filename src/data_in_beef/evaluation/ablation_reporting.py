"""A5 aggregation replay checks and descriptive ablation tables."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.utils.runs import RunWriter

_KEYS = ["protocol", "repeat", "fold", "code"]
_VALUES = ["p_C", "p_PP", "p_SP", "p_CP", "lvl_PP", "lvl_SP", "lvl_CP", "pred_level"]


def verify_mean_replay(reference: pd.DataFrame, replay: pd.DataFrame) -> float:
    """Require matching test identities, metadata, decisions and numerical predictions.

    Returns the largest absolute output difference. A replay may differ by at
    most 1e-6 (absolute plus relative tolerance); categorical decisions must
    match exactly before the other aggregation rules are reported.
    """
    a, b = [t.copy() for t in (reference, replay)]
    for table in (a, b):
        table["code"] = table.code.astype(str)
    a, b = [t.sort_values(_KEYS).reset_index(drop=True) for t in (a, b)]
    fixed = [
        *_KEYS,
        "cell",
        "day",
        "true_type",
        "true_level",
        "true_compliance",
        "pred_type",
        "pred_compliance",
        "n_instances",
    ]
    if (
        a.duplicated(_KEYS).any()
        or b.duplicated(_KEYS).any()
        or not np.array_equal(a[fixed].to_numpy(dtype=object), b[fixed].to_numpy(dtype=object))
    ):
        raise ConfigError("mean replay differs from reference identities, metadata or decisions")
    av, bv = (t[_VALUES].to_numpy(dtype=np.float64) for t in (a, b))
    if not np.allclose(av, bv, rtol=1e-6, atol=1e-6):
        raise ConfigError(
            "mean replay predictions differ from the reference; check device and data"
        )
    return float(np.max(np.abs(av - bv)))


def write_aggregation_report(
    run: RunWriter,
    tables: Mapping[str, pd.DataFrame],
    *,
    n_boot: int,
    seed: int,
) -> None:
    """Write all A5 variants together without choosing a winner from test scores."""
    if set(tables) != {"mean", "vote", "logit"}:
        raise ConfigError("A5 report requires all three aggregation rules")
    rows = []
    for method, table in tables.items():
        summary = summarize_predictions(table, n_boot=n_boot, seed=seed)
        run.write_csv(f"{method}/predictions.csv", table)
        run.write_json(f"{method}/metrics.json", summary)
        mean = summary["p1"]["mean"]
        assert isinstance(mean, dict)
        rows.append({"aggregation": method, **mean})
    frame = pd.DataFrame(rows)
    baseline = float(frame.loc[frame.aggregation == "mean", "t1_balanced_accuracy"].iloc[0])
    frame["balanced_accuracy_change_pp"] = 100 * (frame.t1_balanced_accuracy - baseline)
    run.write_csv("ablation_summary.csv", frame)
    lines = [
        "# A5 aggregation ablation",
        "",
        "Every rule uses the same saved P1 checkpoints and all held-out pixels. "
        "There is no retraining or selection of a preferred rule from these test results.",
        "",
        "Mean-logit probabilities are softmax of the mean raw logits. Majority vote "
        "uses pixel argmax counts; ties use the fixed C/PP/SP/CP order. Per-protein "
        "levels retain the median for every rule.",
        "",
        "| Aggregation | T1 balanced accuracy | Change (pp) | T2 RMSE (% w/w) | T3 macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.aggregation} | {row.t1_balanced_accuracy:.2%} | "
            f"{row.balanced_accuracy_change_pp:+.2f} | {row.t2_rmse:.3f} | {row.t3_macro_f1:.4f} |"
        )
    lines.extend(
        [
            "",
            "P1 metrics pool out-of-fold predictions within each repeat, then average "
            "repeats. Variant metrics.json files retain uncertainty intervals. "
            "A1–A4 and inner-only S1 sensitivity remain separate experiments.",
            "",
            AUDIT_CAVEAT,
            "",
        ]
    )
    run.write_text("ablation_report.md", "\n".join(lines))
