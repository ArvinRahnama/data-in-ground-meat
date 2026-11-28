"""Statistics for model comparison and uncertainty (05 section 7)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from data_in_beef.evaluation.metrics import compute_metrics, headline_metrics

__all__ = [
    "cluster_bootstrap",
    "corrected_resampled_ttest",
    "holm",
    "mcnemar_exact",
    "summarize_predictions",
    "wilson_interval",
]


def cluster_bootstrap(
    table: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], Mapping[str, float]] = headline_metrics,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Percentile confidence intervals by a cluster bootstrap over patties, stratified by cell.

    Each draw resamples patty codes with replacement within every cell and keeps *all* rows of
    each drawn patty, so predictions of one patty pooled over repeats stay together.

    Returns
    -------
    dict
        Metric name -> (low, high).
    """
    rng = np.random.default_rng(seed)
    rows_by_code = {code: np.asarray(idx) for code, idx in table.groupby("code").indices.items()}
    codes_by_cell = {
        cell: np.asarray(sorted(group["code"].unique())) for cell, group in table.groupby("cell")
    }
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        chosen = [
            rng.choice(codes, size=codes.size, replace=True) for codes in codes_by_cell.values()
        ]
        rows = np.concatenate([rows_by_code[c] for c in np.concatenate(chosen)])
        for name, value in statistic(table.iloc[rows]).items():
            draws.setdefault(name, []).append(value)
    tail = (1.0 - level) / 2.0 * 100.0
    return {
        name: (float(np.nanpercentile(v, tail)), float(np.nanpercentile(v, 100.0 - tail)))
        for name, v in draws.items()
    }


def corrected_resampled_ttest(
    differences: Sequence[float], n_train: int, n_test: int
) -> dict[str, float]:
    """Nadeau–Bengio corrected resampled t-test on per-fold differences of a metric.

    ``t = mean(d) / sqrt((1/k + n_test/n_train) · var(d))`` with ``k`` folds and ``k - 1``
    degrees of freedom.

    Returns
    -------
    dict
        ``mean``, ``t``, ``df``, ``p_greater`` (one-sided, mean > 0) and ``p_two_sided``.
    """
    d = np.asarray(differences, dtype=np.float64)
    k = d.size
    if k < 2:  # noqa: PLR2004 - a variance needs two folds
        raise ValueError("the corrected t-test needs at least two folds")
    variance = float(np.var(d, ddof=1))
    mean = float(d.mean())
    scale = np.sqrt((1.0 / k + n_test / n_train) * variance)
    if scale == 0:
        t = float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
    else:
        t = mean / scale
    df = k - 1
    return {
        "mean": mean,
        "t": float(t),
        "df": float(df),
        "p_greater": float(stats.t.sf(t, df)),
        "p_two_sided": float(2 * stats.t.sf(abs(t), df)),
    }


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test on paired correctness of two models (two-sided binomial test)."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(only_a, n, 0.5).pvalue)
    return {"only_a": float(only_a), "only_b": float(only_b), "p_value": p}


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjustment of a family of p-values."""
    order = sorted(p_values, key=lambda name: p_values[name])
    m = len(order)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion (95 % by default)."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return float(centre - half), float(centre + half)


def summarize_predictions(
    predictions: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0
) -> dict[str, dict[str, object]]:
    """Summarise a run's predictions per protocol (05 section 7).

    For every repeat, its out-of-fold predictions are pooled and all metrics computed; the
    summary is the mean and SD over repeats, plus cluster-bootstrap CIs of the headline metrics
    on the predictions pooled over repeats.

    Returns
    -------
    dict
        Protocol -> {"n_repeats", "mean", "sd", "per_repeat", "ci95"}.
    """
    summary: dict[str, dict[str, object]] = {}
    for protocol, group in predictions.groupby("protocol", sort=True):
        per_repeat = {
            int(cast(Any, repeat)): compute_metrics(part)
            for repeat, part in group.groupby("repeat", sort=True)
        }
        frame = pd.DataFrame(per_repeat).T
        summary[str(protocol)] = {
            "n_repeats": len(per_repeat),
            "mean": frame.mean(axis=0, skipna=True).to_dict(),
            "sd": frame.std(axis=0, ddof=1).to_dict() if len(frame) > 1 else {},
            "per_repeat": {str(k): v for k, v in per_repeat.items()},
            "ci95": {
                k: list(v) for k, v in cluster_bootstrap(group, n_boot=n_boot, seed=seed).items()
            }
            if n_boot > 0
            else {},
        }
    return summary
