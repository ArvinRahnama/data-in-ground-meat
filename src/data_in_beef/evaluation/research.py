"""Predeclared targets, paired hypothesis tests, and patty-cluster uncertainty."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.metrics import (
    COMPLIANCE_LABELS,
    TYPE_LABELS,
    compute_metrics,
    t1_metrics,
)
from data_in_beef.evaluation.statistics import corrected_resampled_ttest, holm, wilson_interval

ALPHA = 0.05
H1_MARGIN = 0.02
H2_MARGIN = -0.01
H4_THRESHOLD = 0.8


def _inner_fold_mean(validation: pd.DataFrame, metric: str) -> float:
    if validation.empty:
        raise ConfigError("inner-validation predictions are required to compare rungs")
    values = [
        t1_metrics(part)[metric] for _, part in validation.groupby(["protocol", "repeat", "fold"])
    ]
    return float(np.mean(values))


def inner_log_loss(validation: pd.DataFrame) -> float:
    """Mean over folds of the T1 log-loss of inner-validation predictions.

    Breaks exact accuracy ties between ladder rungs (ADR-0016); it never reads
    outer-test patties.
    """
    return _inner_fold_mean(validation, "t1_log_loss")


def inner_balanced_accuracy(validation: pd.DataFrame) -> float:
    """Mean over folds of the T1 balanced accuracy of inner-validation predictions.

    Chooses the base configuration of a ladder rung (ADR-0016). Unlike log-loss, it does
    not reward probabilities that are merely sharper, so an uncalibrated model cannot
    win by confidence alone. It never reads outer-test patties.
    """
    return _inner_fold_mean(validation, "t1_balanced_accuracy")


def repeat_mean(table: pd.DataFrame) -> dict[str, float]:
    """Average metrics computed on complete out-of-fold predictions per repeat."""
    means = pd.DataFrame([compute_metrics(part) for _, part in table.groupby("repeat")]).mean()
    return {str(k): float(v) for k, v in means.items()}


# G7 ("new result; aim RPD >= 3") is a reported aim, not a target (ADR-0014): it can
# never stop the ladder. G8's own target is the H4 threshold 0.80; its 0.95 aim is reported.
AIMS = frozenset({"G7"})


def target_table(hsi: pd.DataFrame, micronir: pd.DataFrame) -> pd.DataFrame:
    """Apply G1–G8 to mean P2 metrics, retaining every protein-specific value.

    The ``role`` column separates targets, which can trigger the ladder, from aims,
    which are reported only (ADR-0014).
    """
    if set(hsi.protocol) != {"p2"} or set(micronir.protocol) != {"p2"}:
        raise ConfigError("published-result targets require P2 predictions")
    summaries = {"HSI": repeat_mean(hsi), "microNIR": repeat_mean(micronir)}
    rows = []
    for instrument, metric in summaries.items():
        offset = 0 if instrument == "HSI" else 1
        rows.append(
            {
                "target": f"G{1 + offset}",
                "instrument": instrument,
                "metric": "t1_accuracy",
                "value": metric["t1_accuracy"],
                "threshold": 0.974 if offset == 0 else 0.986,
                "published": "97.42%" if offset == 0 else "98.61%",
            }
        )
        for label in ("PP", "SP", "CP"):
            rows.append(
                {
                    "target": f"G{3 + offset}",
                    "instrument": instrument,
                    "metric": f"within_compliance_{label}",
                    "value": metric[f"within_compliance_{label}"],
                    "threshold": 0.95,
                    "published": (
                        "PP 100%; SP 83.34%; CP 88.89%"
                        if offset == 0
                        else "PP 94.44%; SP 94.44%; CP 100%"
                    ),
                }
            )
            rows.append(
                {
                    "target": f"G{5 + offset}",
                    "instrument": instrument,
                    "metric": f"per_protein_t3_{label}",
                    "value": metric[f"per_protein_t3_{label}"],
                    "threshold": 0.97,
                    "published": "100% PP/SP/CP"
                    if offset == 0
                    else ">89.42% overall; LDA 100% SP/CP",
                }
            )
        rows.append(
            {
                "target": "G7",
                "instrument": instrument,
                "metric": "t2_rpd",
                "value": metric["t2_rpd"],
                "threshold": 3.0,
                "published": "not reported",
            }
        )
        rows.append(
            {
                "target": "G8",
                "instrument": instrument,
                "metric": "t0_sensitivity_1",
                "value": metric["t0_sensitivity_1"],
                "threshold": 0.8,
                "published": "1% detectable; no per-level figure",
            }
        )
    table = pd.DataFrame(rows)
    table["met"] = table.value >= table.threshold
    table["role"] = ["aim" if target in AIMS else "target" for target in table.target]
    return table


def paired_ttest(a: pd.DataFrame, b: pd.DataFrame, margin: float = 0) -> dict[str, float]:
    """Compare paired P1 fold balanced accuracies with the outer split correction."""
    keys = ["protocol", "repeat", "fold", "code"]
    first, second = [t.assign(code=t.code.astype(str)).sort_values(keys) for t in (a, b)]
    if not first[keys].reset_index(drop=True).equals(second[keys].reset_index(drop=True)) or set(
        first.protocol
    ) != {"p1"}:
        raise ConfigError("hypothesis tests require identical P1 patty/fold membership")
    left, right = [
        np.asarray(
            [
                compute_metrics(part)["t1_balanced_accuracy"]
                for _, part in table.groupby(["repeat", "fold"], sort=True)
            ]
        )
        for table in (first, second)
    ]
    sizes = first.groupby(["repeat", "fold"]).size()
    n_test = int(sizes.iloc[0])
    if not (sizes == n_test).all():
        raise ConfigError("corrected P1 test requires equal fold sizes")
    result = corrected_resampled_ttest(
        (left - right - margin).tolist(), first.code.nunique() - n_test, n_test
    )
    return {**result, "difference": float((left - right).mean()), "margin": margin}


def _encoded(
    table: pd.DataFrame, codes: list[str], task: str
) -> tuple[NDArray[np.int64], NDArray[np.int64], int, int]:
    labels = TYPE_LABELS if task == "type" else COMPLIANCE_LABELS
    mapping = {c: i for i, c in enumerate(codes)}
    membership = np.asarray([mapping[str(c)] for c in table.code], dtype=np.int64)
    _, repeat = np.unique(table["repeat"], return_inverse=True)
    truth = np.asarray([labels.index(str(v)) for v in table[f"true_{task}"]])
    predicted = np.asarray([labels.index(str(v)) for v in table[f"pred_{task}"]])
    count = len(labels)
    index = ((repeat * count + truth) * count + predicted).astype(np.int64)
    return membership, index, len(np.unique(repeat)), count


def _weighted_score(
    encoded: tuple[NDArray[np.int64], NDArray[np.int64], int, int],
    weights: NDArray[np.float64],
    metric: str,
) -> float:
    membership, indices, repeats, count = encoded
    matrix = np.bincount(
        indices, weights=weights[membership], minlength=repeats * count * count
    ).reshape(repeats, count, count)
    diagonal = np.diagonal(matrix, axis1=1, axis2=2)
    total = matrix.sum(axis=2) if metric == "ba" else matrix.sum(axis=2) + matrix.sum(axis=1)
    numerator = diagonal if metric == "ba" else 2 * diagonal
    values = np.divide(numerator, total, out=np.zeros_like(numerator), where=total > 0)
    if metric == "ba":
        return float(np.mean(values.sum(axis=1) / (total > 0).sum(axis=1)))
    return float(values.mean())


def paired_bootstrap(
    tables: Mapping[str, pd.DataFrame], n_boot: int = 2000, seed: int = 0
) -> dict[str, NDArray[np.float64]]:
    """Resample the same patties within cells for all P1/P3 model comparisons."""
    first = next(iter(tables.values()))
    catalog = first.assign(code=first.code.astype(str)).drop_duplicates("code")
    codes = sorted(catalog.code)
    reference = catalog.set_index("code")[["cell", "true_type", "true_level"]].sort_index()
    for table in tables.values():
        truth = (
            table.assign(code=table.code.astype(str))
            .drop_duplicates("code")
            .set_index("code")[["cell", "true_type", "true_level"]]
            .sort_index()
        )
        if not truth.equals(reference):
            raise ConfigError("paired bootstrap requires matching patty truths and coverage")
    cells = reference.cell.to_numpy()
    strata = [np.flatnonzero(cells == cell) for cell in sorted(set(cells))]
    encoded = {
        (name, task): _encoded(table, codes, task)
        for name, table in tables.items()
        for task in ("type", "compliance")
    }
    results = {f"{name}_{metric}": np.empty(n_boot) for name in tables for metric in ("ba", "f1")}
    rng = np.random.default_rng(seed)
    for draw in range(n_boot):
        chosen = np.concatenate(
            [rng.choice(indices, len(indices), replace=True) for indices in strata]
        )
        weights = np.bincount(chosen, minlength=len(codes)).astype(np.float64)
        for name in tables:
            results[f"{name}_ba"][draw] = _weighted_score(encoded[name, "type"], weights, "ba")
            results[f"{name}_f1"][draw] = _weighted_score(
                encoded[name, "compliance"], weights, "f1"
            )
    return results


def hypothesis_table(
    tables: Mapping[str, pd.DataFrame], n_boot: int = 2000
) -> tuple[pd.DataFrame, str]:
    """Evaluate H1–H5 using their predeclared tests and decision rules."""
    means = {name: repeat_mean(table) for name, table in tables.items()}
    best = max(("b1", "b2"), key=lambda name: means[name]["t1_balanced_accuracy"])
    single = max(("psnet", "micronir"), key=lambda name: means[name]["t1_balanced_accuracy"])
    h1 = paired_ttest(tables["psnet"], tables[best], 0.02)
    h5 = paired_ttest(tables["fusion"], tables[single])
    # CI/threshold hypotheses have no p-value in the preregistered rules.
    # Padding them by 1 retains a conservative family of five for H1 and H5.
    adjusted = holm({"H1": h1["p_greater"], "H2": 1.0, "H3": 1.0, "H4": 1.0, "H5": h5["p_greater"]})
    boot = paired_bootstrap(
        {
            "psnet": tables["psnet"],
            "rh": tables["rh"],
            "baseline": tables[best],
            "psnet_p3": tables["psnet_p3"],
            "baseline_p3": tables[f"{best}_p3"],
        },
        n_boot=n_boot,
    )
    h2 = boot["psnet_f1"] - boot["rh_f1"]
    h3 = (boot["psnet_ba"] - boot["psnet_p3_ba"]) - (boot["baseline_ba"] - boot["baseline_p3_ba"])
    h2_ci, h3_ci = np.percentile(h2, [2.5, 97.5]), np.percentile(h3, [2.5, 97.5])
    first_repeat = int(tables["psnet"]["repeat"].min())
    at_one = tables["psnet"].query("repeat == @first_repeat and true_level == 1")
    if at_one.code.duplicated().any():
        raise ConfigError("Wilson interval requires one prediction per patty")
    wilson = wilson_interval(int((at_one.pred_type != "C").sum()), len(at_one))
    sensitivity = means["psnet"]["t0_sensitivity_1"]
    rows = [
        {
            "hypothesis": "H1",
            "estimate": h1["difference"],
            "p_raw": h1["p_greater"],
            "p_holm": adjusted["H1"],
            "met": adjusted["H1"] < ALPHA and h1["difference"] >= H1_MARGIN,
            "test": f"corrected one-sided t-test, margin .02; comparator {best}",
        },
        {
            "hypothesis": "H2",
            "estimate": means["psnet"]["t3_macro_f1"] - means["rh"]["t3_macro_f1"],
            "ci_low": h2_ci[0],
            "ci_high": h2_ci[1],
            "met": h2_ci[0] > H2_MARGIN,
            "test": "paired patty-cluster CI, margin -.01",
        },
        {
            "hypothesis": "H3",
            "estimate": means["psnet"]["t1_balanced_accuracy"]
            - means["psnet_p3"]["t1_balanced_accuracy"]
            - means[best]["t1_balanced_accuracy"]
            + means[f"{best}_p3"]["t1_balanced_accuracy"],
            "ci_low": h3_ci[0],
            "ci_high": h3_ci[1],
            "met": h3_ci[1] <= 0,
            "test": "paired patty-cluster CI of PSNet drop minus baseline drop",
        },
        {
            "hypothesis": "H4",
            "estimate": sensitivity,
            "ci_low": wilson[0],
            "ci_high": wilson[1],
            "met": sensitivity >= H4_THRESHOLD,
            "test": (
                "mean-repeat sensitivity threshold .80; Wilson interval on "
                f"repeat {first_repeat}, n={len(at_one)} unique patties"
            ),
        },
        {
            "hypothesis": "H5",
            "estimate": h5["difference"],
            "p_raw": h5["p_greater"],
            "p_holm": adjusted["H5"],
            "met": adjusted["H5"] < ALPHA and h5["difference"] > 0,
            "test": f"corrected one-sided t-test; comparator {single}",
        },
    ]
    decisions = {r["hypothesis"]: bool(r["met"]) for r in rows}
    if not decisions["H1"]:
        recommendation = f"Recommend {best.upper()} for protein typing; H1 was not supported."
        if means[best]["t1_balanced_accuracy"] - means["psnet"]["t1_balanced_accuracy"] > H1_MARGIN:
            recommendation += (
                " PSNet also falls outside the 2 percentage point map-model "
                "retention criterion; its maps are exploratory."
            )
    elif decisions["H3"]:
        recommendation = "Recommend PSNet: H1 and H3 were supported."
    else:
        choice = (
            "PSNet"
            if means["psnet_p3"]["t1_balanced_accuracy"]
            >= means[f"{best}_p3"]["t1_balanced_accuracy"]
            else best.upper()
        )
        recommendation = (
            f"H3 was not supported; recommend {choice} by the higher P3 balanced accuracy."
        )
    return pd.DataFrame(rows), recommendation


def ladder_trigger(  # noqa: PLR0913 - explicit paired evidence
    hsi_p1: pd.DataFrame,
    hsi_p2: pd.DataFrame,
    micronir_p2: pd.DataFrame,
    b1: pd.DataFrame,
    b2: pd.DataFrame,
    *,
    h5_p: float = 1.0,
) -> dict[str, Any]:
    """Determine whether the next predeclared rung is required, without tuning within it."""
    targets = target_table(hsi_p2, micronir_p2)
    best = max((b1, b2), key=lambda table: repeat_mean(table)["t1_balanced_accuracy"])
    h1 = paired_ttest(hsi_p1, best, 0.02)
    is_target = targets.role == "target"
    missed = sorted(set(targets.loc[is_target & ~targets.met, "target"]))
    adjusted = holm({"H1": h1["p_greater"], "H2": 1.0, "H3": 1.0, "H4": 1.0, "H5": h5_p})
    if h1["difference"] < H1_MARGIN or adjusted["H1"] >= ALPHA:
        missed.append("H1")
    return {
        "missed": missed,
        "aims_missed": sorted(set(targets.loc[~is_target & ~targets.met, "target"])),
        "h1": h1,
        "targets": targets.to_dict(orient="records"),
    }
