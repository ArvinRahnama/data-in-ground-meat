"""Descriptive white-reference drift, figures and the E0 audit report."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import NDArray

from data_in_beef.config import AuditConfig
from data_in_beef.errors import DatasetLayoutError
from data_in_beef.utils.runs import RunWriter

__all__ = ["AUDIT_CAVEAT", "reference_drift", "write_audit_report"]

AUDIT_CAVEAT = (
    "All patties come from one animal and one pilot batch, measured with one instrument "
    "of each type. Protein type is confounded with acquisition day; leave-one-day-out "
    "results (P3) are the more conservative estimate."
)
PROBE_ACCURACY_TRIGGER = 0.80
PROBE_P_TRIGGER = 0.01


def reference_drift(
    profiles: NDArray[np.float64], days: tuple[str, ...], wavelengths_nm: NDArray[np.float64]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe white-signal drift relative to the equally weighted across-day mean.

    Parameters
    ----------
    profiles : (n_days, n_bands) float64
        White-reference signals averaged across camera columns, in detector units.
    days : tuple of str
        Acquisition folders in profile order.
    wavelengths_nm : (n_bands,) float64
        Band centres in nm; all 256 HSI bands are retained for this diagnostic.

    Returns
    -------
    curves, summary : DataFrame
        Per-band signal and relative drift (%), and per-day relative RMS drift (%).
        This measures reference-signal variation, not residual reflectance error.
    """
    if profiles.shape != (len(days), len(wavelengths_nm)) or not np.isfinite(profiles).all():
        raise DatasetLayoutError("white-reference profiles must be finite and aligned with days")
    mean = profiles.mean(axis=0)
    if np.any(mean <= 0):
        raise DatasetLayoutError("mean white-reference signal must be positive in every band")
    relative = 100.0 * (profiles - mean) / mean
    curves = pd.DataFrame(
        {
            "day": np.repeat(days, len(wavelengths_nm)),
            "wavelength_nm": np.tile(wavelengths_nm, len(days)),
            "white_signal": profiles.ravel(),
            "relative_drift_pct": relative.ravel(),
        }
    )
    summary = pd.DataFrame(
        {
            "day": days,
            "mean_signal": profiles.mean(axis=1),
            "relative_rms_drift_pct": 100.0
            * np.linalg.norm(profiles - mean, axis=1)
            / np.linalg.norm(mean),
            "max_abs_band_drift_pct": np.abs(relative).max(axis=1),
        }
    )
    return curves, summary


def _white_figure(run: RunWriter, curves: pd.DataFrame) -> None:
    figure = Figure(figsize=(10, 7), layout="constrained")
    signal, drift = figure.subplots(2, 1, sharex=True)
    for day, rows in curves.groupby("day", sort=True):
        signal.plot(rows.wavelength_nm, rows.white_signal, label=str(day))
        drift.plot(rows.wavelength_nm, rows.relative_drift_pct, label=str(day))
    signal.set(ylabel="White signal (detector units)", title="White-reference variation by day")
    signal.legend(ncols=4, fontsize=8)
    drift.axhline(0, color="black", linewidth=0.6)
    drift.set(xlabel="Wavelength (nm)", ylabel="Deviation from across-day mean (%)")
    figure.savefig(run.file("figures/white_reference_drift.png"), dpi=160)


def _pca_figure(run: RunWriter, tables: dict[str, pd.DataFrame], config: AuditConfig) -> None:
    figure = Figure(figsize=(11, 3.4 * len(config.pca_cells)), layout="constrained")
    axes = figure.subplots(len(config.pca_cells), 2, squeeze=False)
    for row, cell in enumerate(config.pca_cells):
        for col, preprocessing in enumerate(("raw", "b1")):
            axis = axes[row, col]
            scores = tables["pca_scores"]
            scores = scores[(scores.cell == cell) & (scores.preprocessing == preprocessing)]
            variance = tables["pca_variance"]
            variance = variance[(variance.cell == cell) & (variance.preprocessing == preprocessing)]
            for day, group in scores.groupby("day", sort=True):
                axis.scatter(group.pc1, group.pc2, label=f"{day} (n={len(group)})", s=22)
            axis.set(
                title=f"{cell}: {preprocessing.upper()} (descriptive PCA)",
                xlabel=f"PC1 ({float(variance.iloc[0].pc1):.1%} variance)",
                ylabel=f"PC2 ({float(variance.iloc[0].pc2):.1%} variance)",
            )
            axis.legend(fontsize=8)
    figure.savefig(run.file("figures/pca_by_day.png"), dpi=160)


def _probe_figure(run: RunWriter, tables: dict[str, pd.DataFrame]) -> None:
    figure = Figure(figsize=(10, 4), layout="constrained")
    axes = figure.subplots(1, 2)
    for axis, preprocessing in zip(axes, ("raw", "b1"), strict=True):
        null = tables["probe_permutations"]
        null = null[null.preprocessing == preprocessing]
        summary = tables["probe_summary"]
        observed = summary[summary.preprocessing == preprocessing].iloc[0]
        axis.hist(null.accuracy, bins=20, color="#7da7bf", edgecolor="white")
        axis.axvline(observed.accuracy_mean, color="#a52a2a", label="Observed accuracy")
        axis.set(
            xlabel="Mean accuracy over repeats",
            ylabel="Label permutations",
            title=f"{preprocessing.upper()}: p = {observed.p_value:.4g}",
            xlim=(-0.02, 1.02),
        )
        axis.legend(fontsize=8)
    figure.savefig(run.file("figures/day_probe_permutation.png"), dpi=160)


def _report_text(tables: dict[str, pd.DataFrame], config: AuditConfig) -> str:
    summary = tables["probe_summary"]
    triggered = bool(summary.require_p3_alongside.any())
    lines = [
        "# E0 acquisition-day confound audit",
        "",
        "## Day probe",
        "",
        f"Controls from {config.probe_days[0]} (label 0) and {config.probe_days[1]} (label 1). "
        f"Repeated stratified {config.n_splits}-fold CV, {config.n_repeats} repeats, "
        f"{config.n_permutations} label permutations; seed {config.base_seed}.",
        "",
        f"PLS uses {config.n_components} fixed components, scale=False and a 0.5 decision "
        "threshold. The continuous score is used for ROC AUC; it is not a calibrated probability. "
        "Each repeat pools all out-of-fold predictions before computing accuracy and AUC. "
        "SD is over repeats, not a confidence interval.",
        "",
        "| Preprocessing | Patties | Accuracy (mean +/- SD) | AUC (mean +/- SD) | Permutation p |",
        "|---|---:|---:|---:|---:|",
    ]
    for result in summary.itertuples():
        lines.append(
            f"| {result.preprocessing} | {result.n_patties} | "
            f"{result.accuracy_mean:.2%} +/- {result.accuracy_sd:.2%} | "
            f"{result.auc_mean:.4f} +/- {result.auc_sd:.4f} | {result.p_value:.6f} |"
        )
    lines += [
        "",
        "## Method and interpretation",
        "",
        "Both variants use bands 32:256. RAW uses fold-fitted mean centring. B1 applies "
        f"SG second derivative (window {config.sg_window}, order 2, interp), SNV, then "
        "fold-fitted mean centring. No component count or preprocessing is chosen "
        "from these results.",
        "",
        "The observed and null folds and labels were generated once and saved in splits.json "
        "before fitting. Each permutation shuffles day labels across whole patties and has its "
        "own stratified folds. Both variants reuse the same design and refit every model. "
        "The one-sided accuracy p-value is (1 + count(null >= observed))/(1 + permutations). "
        "The two p-values are reported separately without multiplicity adjustment; the reporting "
        "trigger is diagnostic, not a claim about protein classification.",
        "",
        "**Reporting trigger: " + ("MET" if triggered else "NOT MET") + ".** "
        "The rule is accuracy >= 0.80 and p < 0.01 for either preprocessing. "
        + (
            "Show P3 alongside every P1/P2 headline number in the same table."
            if triggered
            else "P3 remains mandatory under the evaluation protocol even without this trigger."
        ),
        "",
        "This probe distinguishes acquisition groups among controls. It cannot separate "
        "illumination, storage/ageing, preparation or other day-associated effects, nor establish "
        "that protein classifiers exploit them.",
        "",
        "## White-reference drift",
        "",
        "Profiles are averaged across camera columns. Relative RMS drift is "
        "100 * norm(day profile - across-day mean) / norm(across-day mean), using all 256 bands. "
        "This is variation in the raw white signal; it is not the residual error "
        "after normalisation.",
        "",
        "| Day | Relative RMS drift (%) | Maximum absolute band drift (%) |",
        "|---|---:|---:|",
    ]
    for drift in tables["white_reference_summary"].itertuples():
        lines.append(
            f"| {drift.day} | {drift.relative_rms_drift_pct:.3f} | "
            f"{drift.max_abs_band_drift_pct:.3f} |"
        )
    lines += [
        "",
        "## PCA and figures",
        "",
        "PCA is fitted separately within each selected cell and preprocessing variant on all "
        "its patties. These plots are descriptive; they are not held-out predictions and never "
        "feed the probe. Scores and explained variance are saved as CSV.",
        "",
        "![White-reference drift](figures/white_reference_drift.png)",
        "",
        "![Control day probe](figures/day_probe_permutation.png)",
        "",
        "![PCA by acquisition day](figures/pca_by_day.png)",
        "",
        "## Scope",
        "",
        AUDIT_CAVEAT,
        "",
    ]
    return "\n".join(lines)


def write_audit_report(
    run: RunWriter, tables: dict[str, pd.DataFrame], config: AuditConfig
) -> None:
    """Write audit CSVs, standalone figures and Markdown from the computed tables."""
    summary = tables["probe_summary"].copy()
    summary["require_p3_alongside"] = (summary.accuracy_mean >= PROBE_ACCURACY_TRIGGER) & (
        summary.p_value < PROBE_P_TRIGGER
    )
    tables = {**tables, "probe_summary": summary}
    for name, table in tables.items():
        run.write_csv(f"{name}.csv", table)
    run.write_json(
        "metrics.json",
        {
            "probe": summary.to_dict(orient="records"),
            "require_p3_alongside": bool(summary.require_p3_alongside.any()),
            "white_reference": tables["white_reference_summary"].to_dict(orient="records"),
        },
    )
    _white_figure(run, tables["white_reference_curves"])
    _pca_figure(run, tables, config)
    _probe_figure(run, tables)
    run.write_text("audit_report.md", _report_text(tables, config))
