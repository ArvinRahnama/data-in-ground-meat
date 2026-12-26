"""Reproducible final tables and figures from an explicit completed-run manifest."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import (
    COMPLIANCE_LABELS,
    TYPE_LABELS,
    compute_metrics,
    confusion,
)
from data_in_beef.evaluation.research import (
    hypothesis_table,
    ladder_trigger,
    repeat_mean,
    target_table,
)
from data_in_beef.evaluation.statistics import summarize_predictions
from data_in_beef.utils.runs import RunWriter, is_done, read_run_json, read_run_table

SENSITIVITY_NOTE = (
    "`validation_loss` is the early-stopping criterion: type NLL plus λ times the level "
    "Huber loss, on inner validation, lower is better. Because λ (`level_loss_weight`) scales "
    "the loss itself, compare the λ settings on the unweighted `type_nll` and `level_huber` "
    "columns (also lower is better) and on `t1_balanced_accuracy` (higher is better). "
    "Runs made before these columns existed report `validation_loss` only."
)
_SENSITIVITY_SCORES = ("validation_loss", "type_nll", "level_huber", "t1_balanced_accuracy")

_KEYS = ["protocol", "repeat", "fold", "code"]

# Metrics added after some completed runs were saved (T4, ADR-0018). Completed runs are
# immutable, so their files may lack these; the report then uses the recomputed values.
_LATER_METRICS = "t4_"


def summarise_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Return per-setting mean, SD and count of every recorded S1 inner-validation score."""
    scores = [c for c in _SENSITIVITY_SCORES if c in frame]
    summary = frame.groupby("setting", sort=False)[scores].agg(["mean", "std"])
    summary.columns = ["_".join(map(str, column)) for column in summary.columns]
    summary["count"] = frame.groupby("setting", sort=False).size()
    return summary.reset_index()


_REQUIRED_MODELS = {
    "psnet_hsi",
    "b1_hsi",
    "b2_hsi",
    "rh_hsi",
    "psnet_micronir",
    "psnet_micronir_mean",
    "b1_micronir_mean",
    "b2_micronir_mean",
    "rh_micronir_mean",
    "b1_micronir_scans",
    "b2_micronir_scans",
    "rh_micronir_scans",
    "fusion_psnet_equal",
    "fusion_psnet_inner",
    "fusion_b1_equal",
    "fusion_b1_inner",
}
# Models compared on exact levels (T4) when a run includes the combined model (ADR-0021).
_LEVEL_CLASS_MODELS = ("psnet_hsi", "b1_hsi", "psnet19_hsi", "combined_hsi")
_REQUIRED_ABLATIONS = {
    "A1",
    "A2",
    "A3_snv",
    "A3_sg1",
    "A4_type",
    "A4_level",
    "A5_mean",
    "A5_vote",
    "A5_logit",
}


def read_predictions(
    path: Path, name: str = "predictions.csv", *, permutation: bool = False
) -> pd.DataFrame:
    """Require completed, finite predictions matching every saved test identity."""
    config = read_run_json(path, "config.json")
    if bool(config.get("permutation_control", False)) != permutation:
        raise ConfigError("report permutation status does not match the requested evidence")
    table = read_run_table(path, name)
    table["code"] = table.code.astype(str)
    splits = read_run_json(path, "splits.json")
    expected = {
        (f["protocol"], f["repeat"], f["fold"], str(c)) for f in splits["folds"] for c in f["test"]
    }
    if (
        table.duplicated(_KEYS).any()
        or set(table[_KEYS].itertuples(index=False, name=None)) != expected
    ):
        raise ConfigError("report predictions do not match complete saved test membership")
    for fold in splits["folds"]:
        groups = [set(fold[k]) for k in ("train", "val", "test")]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ConfigError("report source has overlapping training/validation/test patties")
    task = str(table.task.iloc[0]) if "task" in table else "multitask"
    if task not in ("multitask", "type", "level") or (
        "task" in table and set(table.task) != {task}
    ):
        raise ConfigError("report predictions mix incompatible task definitions")
    numeric = ([f"p_{p}" for p in TYPE_LABELS] if task != "level" else []) + (
        [f"lvl_{p}" for p in TYPE_LABELS[1:]] if task != "type" else []
    )
    if not np.isfinite(table[numeric].to_numpy(dtype=float)).all():
        raise ConfigError("report predictions contain non-finite task outputs")
    if task != "level":
        proba = table[[f"p_{p}" for p in TYPE_LABELS]].to_numpy()
        if (proba < 0).any() or not np.allclose(proba.sum(axis=1), 1, atol=1e-4):
            raise ConfigError("report probabilities are not normalized")
    return table.sort_values(_KEYS).reset_index(drop=True)


def _markdown(table: pd.DataFrame) -> str:
    def formatted(value: Any) -> str:
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "/")

    return "\n".join(
        [
            "| " + " | ".join(map(str, table.columns)) + " |",
            "| " + " | ".join("---" for _ in table.columns) + " |",
            *(
                "| " + " | ".join(formatted(v) for v in row) + " |"
                for row in table.itertuples(index=False, name=None)
            ),
        ]
    )


def _summary(path: Path, table: pd.DataFrame) -> dict[str, Any]:
    protocol = str(table.protocol.iloc[0])
    computed = summarize_predictions(table, n_boot=0)[protocol]
    saved = read_run_json(path, "metrics.json")[protocol]
    for key, value in cast(dict[str, float], computed["mean"]).items():
        original = saved["mean"].get(key)
        if original is None and key.startswith(_LATER_METRICS):
            continue
        if np.isfinite(value) and (
            original is None or not np.isclose(value, original, rtol=1e-8, atol=1e-10)
        ):
            raise ConfigError(f"saved metrics differ from predictions: {path}, {key}")
    return {**computed, "ci95": saved.get("ci95", {})}


def _headline(
    name: str, runs: Mapping[str, str], tables: Mapping[str, pd.DataFrame]
) -> dict[str, Any]:
    summaries = {p: _summary(Path(runs[p]), tables[p]) for p in ("p1", "p2", "p3")}
    p1, p2, p3 = (summaries[p] for p in ("p1", "p2", "p3"))
    first = str(int(tables["p2"].repeat.min()))
    ci = p1["ci95"].get("t1_balanced_accuracy", [np.nan, np.nan])
    return {
        "model": name,
        "p1_ba": p1["mean"]["t1_balanced_accuracy"],
        "p1_sd": p1["sd"].get("t1_balanced_accuracy", np.nan),
        "p1_ci_low": ci[0],
        "p1_ci_high": ci[1],
        "p2_first_seed": int(first),
        "p2_first_accuracy": p2["per_repeat"][first]["t1_accuracy"],
        "p2_accuracy": p2["mean"]["t1_accuracy"],
        "p2_sd": p2["sd"].get("t1_accuracy", np.nan),
        "p3_ba": p3["mean"]["t1_balanced_accuracy"],
        "p1_rmse": p1["mean"]["t2_rmse"],
        "p1_t3_f1": p1["mean"]["t3_macro_f1"],
        "p1_sensitivity_1": p1["mean"]["t0_sensitivity_1"],
    }


def _hypothesis_inputs(models: Mapping[str, Mapping[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    names = {
        "psnet": "psnet_hsi",
        "micronir": "psnet_micronir",
        "b1": "b1_hsi",
        "b2": "b2_hsi",
        "rh": "rh_hsi",
        "fusion": "fusion_psnet_equal",
    }
    tables = {name: models[key]["p1"] for name, key in names.items()}
    tables.update(
        {
            name + "_p3": models[key]["p3"]
            for name, key in names.items()
            if name in ("psnet", "b1", "b2")
        }
    )
    return tables


def _figures(run: RunWriter, models: Mapping[str, Mapping[str, pd.DataFrame]]) -> None:
    p1 = models["psnet_hsi"]["p1"]
    figure = Figure(figsize=(10, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    for ax, task, labels in zip(
        figure.subplots(1, 2), ("type", "compliance"), (TYPE_LABELS, COMPLIANCE_LABELS), strict=True
    ):
        matrix = confusion(p1[f"true_{task}"], p1[f"pred_{task}"], labels)
        values = matrix / matrix.sum(axis=1, keepdims=True)
        artist = ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"P1 {task} · row-normalized")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center")
        figure.colorbar(artist, ax=ax)
    figure.savefig(run.file("figures/confusion.png"), dpi=180)
    figure.clear()
    figure = Figure(figsize=(11, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    scatter, detection = figure.subplots(1, 2)
    for label in TYPE_LABELS[1:]:
        part = p1[p1.true_type == label]
        scatter.scatter(part.true_level, part.pred_level, s=8, alpha=0.25, label=label)
    scatter.plot([0, 6], [0, 6], color="gray", linestyle=":")
    scatter.set(
        xlabel="Formulated level (% w/w)",
        ylabel="Predicted level (% w/w)",
        title="P1 end-to-end level estimates",
    )
    scatter.legend()
    for name in ("psnet_hsi", "b1_hsi", "psnet_micronir", "fusion_psnet_equal"):
        metrics = repeat_mean(models[name]["p1"])
        detection.plot(
            range(1, 7),
            [metrics[f"t0_sensitivity_{i}"] for i in range(1, 7)],
            marker="o",
            label=name,
        )
    detection.set(
        xlabel="Formulated level (% w/w)",
        ylabel="Detection sensitivity",
        ylim=(0, 1.05),
        title="P1 detection by level",
    )
    detection.legend(fontsize=7)
    figure.savefig(run.file("figures/levels_detection.png"), dpi=180)
    figure.clear()
    figure = Figure(figsize=(11, 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    days = sorted(models["psnet_hsi"]["p3"].day.unique())
    for offset, name in enumerate(("psnet_hsi", "b1_hsi", "b2_hsi")):
        table = models[name]["p3"]
        ax.bar(
            np.arange(len(days)) + offset * 0.25,
            [compute_metrics(table[table.day == day])["t1_balanced_accuracy"] for day in days],
            width=0.25,
            label=name,
        )
    ax.set_xticks(np.arange(len(days)) + 0.25, days, rotation=30)
    ax.set(
        ylabel="Balanced accuracy over classes present",
        ylim=(0, 1.05),
        title="P3 held-out acquisition days",
    )
    ax.legend()
    figure.savefig(run.file("figures/day_robustness.png"), dpi=180)
    figure.clear()


def _level_class_table(models: Mapping[str, Mapping[str, pd.DataFrame]]) -> pd.DataFrame:
    """Compare exact levels (T4, 19 classes) of the combined model and its parts.

    Regressed levels are rounded to the nearest class, as in 05 section 5.
    """
    rows = []
    for name in _LEVEL_CLASS_MODELS:
        if name not in models:
            continue
        means = {p: repeat_mean(models[name][p]) for p in ("p1", "p2", "p3")}
        rows.append(
            {
                "model": name,
                **{f"{p}_t4_ba": means[p]["t4_balanced_accuracy"] for p in means},
                "p1_type_ba": means["p1"]["t1_balanced_accuracy"],
                "p1_level_accuracy": means["p1"]["t4_level_accuracy"],
                "p1_level_within_1": means["p1"]["t4_level_within_1"],
                "p1_rmse": means["p1"]["t2_rmse"],
                "p1_t3_f1": means["p1"]["t3_macro_f1"],
            }
        )
    return pd.DataFrame(rows)


def _ablation_table(manifest: Mapping[str, Any], reference: pd.DataFrame) -> pd.DataFrame:
    rows = [{"ablation": "primary", **repeat_mean(reference)}]
    for name, item in manifest.items():
        spec = {"run": item, "table": "predictions.csv"} if isinstance(item, str) else item
        table = read_predictions(Path(spec["run"]), spec.get("table", "predictions.csv"))
        if not table[_KEYS].equals(reference[_KEYS]):
            raise ConfigError("ablation test identities differ from the primary model")
        rows.append({"ablation": name, **repeat_mean(table)})
    oracle = reference.copy()
    oracle["oracle_level"] = [
        0 if p == "C" else row[f"lvl_{p}"]
        for p, (_, row) in zip(reference.true_type, reference.iterrows(), strict=True)
    ]
    oracle["oracle_level"] = np.clip(oracle.oracle_level, 0, 6)
    oracle["task"] = "level"
    rows[0].update(repeat_mean(oracle))
    return pd.DataFrame(rows)[
        [
            "ablation",
            "t1_balanced_accuracy",
            "t2_rmse",
            "t2_oracle_rmse",
            "t3_macro_f1",
            "t0_sensitivity_1",
        ]
    ]


def write_full_report(  # noqa: PLR0912, PLR0915 - complete evidence validation and report assembly
    manifest: dict[str, Any], destination: Path, *, n_boot: int = 2000
) -> None:
    """Generate tables A–H (and I with the combined model) and figures from checked runs."""
    specifications = manifest.get("models", {})
    if (
        not set(specifications) >= _REQUIRED_MODELS
        or not set(manifest.get("ablations", {})) >= _REQUIRED_ABLATIONS
    ):
        raise ConfigError("full report requires every primary, instrument, fusion and ablation run")
    auxiliary = manifest.get("auxiliary", {})
    if not {"audit", "maps", "importance_psnet", "importance_b1", "sensitivity"} <= set(auxiliary):
        raise ConfigError("full report requires audit, interpretation and sensitivity outputs")
    for path in auxiliary.values():
        if not is_done(Path(path)):
            raise ConfigError(f"auxiliary run is incomplete: {path}")
    controls = manifest.get("controls", {})
    required = {"b1", "psnet"}
    if "combined_hsi" in specifications:
        required |= {"psnet19", "combined"}
    if not required <= set(controls):
        raise ConfigError(f"E7 controls are required before final reporting: {sorted(required)}")
    for path in controls.values():
        chance = repeat_mean(read_predictions(Path(path), permutation=True))["t1_balanced_accuracy"]
        if not 0.18 <= chance <= 0.32:  # noqa: PLR2004 - preregistered chance gate
            raise ConfigError("E7 chance gate failed; reporting is blocked")
    models: dict[str, dict[str, pd.DataFrame]] = {}
    fingerprints = {}
    catalog_digest = None
    headline = []
    for name, protocols in specifications.items():
        if not {"p1", "p2", "p3"} <= set(protocols):
            raise ConfigError(f"{name} requires P1, P2 and P3 in the same headline table")
        models[name] = {}
        for protocol in ("p1", "p2", "p3"):
            path = Path(protocols[protocol])
            table = read_predictions(path)
            if set(table.protocol) != {protocol} or "task" in table.columns:
                raise ConfigError("headline model must have complete multitask protocol outputs")
            environment = read_run_json(path, "environment.json")
            if not environment.get("catalog_digest") or catalog_digest not in (
                None,
                environment["catalog_digest"],
            ):
                raise ConfigError("report catalogue digests differ")
            catalog_digest = environment["catalog_digest"]
            models[name][protocol] = table
            fingerprints[str(path)] = {
                filename: hashlib.sha256((path / filename).read_bytes()).hexdigest()
                for filename in ("predictions.csv", "splits.json", "config.json", "metrics.json")
            }
        headline.append(_headline(name, protocols, models[name]))
    hypotheses, recommendation = hypothesis_table(_hypothesis_inputs(models), n_boot=n_boot)
    targets = target_table(models["psnet_hsi"]["p2"], models["psnet_micronir"]["p2"])
    h5_p = float(cast(Any, hypotheses.set_index("hypothesis").loc["H5", "p_raw"]))
    trigger = ladder_trigger(
        models["psnet_hsi"]["p1"],
        models["psnet_hsi"]["p2"],
        models["psnet_micronir"]["p2"],
        models["b1_hsi"]["p1"],
        models["b2_hsi"]["p1"],
        h5_p=h5_p,
    )
    steps = manifest.get("ladder", [])
    if trigger["missed"] and not steps:
        raise ConfigError("missed targets require the completed ladder and confirmation")
    if [s["rung"] for s in steps] != ["R1", "R2", "R3", "R4"][: len(steps)] or len(steps) > 4:  # noqa: PLR2004 - four fixed rungs
        raise ConfigError("ladder must follow R1, R2, R3, R4 without omissions")
    if len(steps) >= 3 and "attention_maps" not in auxiliary:  # noqa: PLR2004 - R3 map requirement
        raise ConfigError("R3/R4 reporting requires out-of-fold attention maps")
    ablations = _ablation_table(manifest["ablations"], models["psnet_hsi"]["p1"])
    per_class: list[dict[str, Any]] = []
    per_cell: list[dict[str, Any]] = []
    per_day: list[dict[str, Any]] = []
    for name, protocols in models.items():
        metrics = repeat_mean(protocols["p1"])
        per_class.extend(
            {
                "model": name,
                "protein": p,
                "sensitivity": metrics[f"t1_se_{p}"],
                "specificity": metrics[f"t1_sp_{p}"],
            }
            for p in TYPE_LABELS
        )
        per_cell.extend(
            {"model": name, "cell": key.removeprefix("cell_acc_"), "accuracy": value}
            for key, value in metrics.items()
            if key.startswith("cell_acc_")
        )
        per_day.extend(
            {
                "model": name,
                "day": day,
                "n": len(part),
                "classes_present": ",".join(sorted(set(part.true_type))),
                **compute_metrics(part),
            }
            for day, part in protocols["p3"].groupby("day")
        )
    run = RunWriter(destination)
    tables = {
        "A_headline": pd.DataFrame(headline),
        "B_per_class": pd.DataFrame(per_class),
        "C_per_cell": pd.DataFrame(per_cell),
        "D_per_day": pd.DataFrame(per_day),
        "E_ablations": ablations,
        "F_hypotheses": hypotheses,
        "G_targets": targets,
    }
    if "combined_hsi" in models:
        tables["I_level_classes"] = _level_class_table(models)
    ladder_rows = []
    rungs = {step["rung"]: step for step in steps}
    for step in steps:
        setups = step.get("setup", {})
        for instrument in ("hsi", "micronir"):
            paths = step[instrument]
            data = {p: read_predictions(Path(paths[p])) for p in ("p1", "p2", "p3")}
            setup = setups.get(instrument, {})
            ladder_rows.append(
                {
                    "rung": step["rung"],
                    "instrument": instrument,
                    "base": setup.get("base"),
                    "binned": setup.get("binned"),
                    "attention": setup.get("attention"),
                    "stack": setup.get("stack"),
                    "best_after": step.get("best_after", {}).get(instrument),
                    **_headline(step["rung"] + "_" + instrument, paths, data),
                }
            )
    outcome = manifest.get("ladder_outcome")
    if steps:
        best = steps[-1].get("best_after")
        if best is None:
            raise ConfigError("ladder steps must record their best configuration (ADR-0014)")
        final = {
            i: {p: read_predictions(Path(rungs[best[i]][i][p])) for p in ("p1", "p2")}
            for i in ("hsi", "micronir")
        }
        trigger = ladder_trigger(
            final["hsi"]["p1"],
            final["hsi"]["p2"],
            final["micronir"]["p2"],
            models["b1_hsi"]["p1"],
            models["b2_hsi"]["p1"],
            h5_p=h5_p,
        )
        if outcome == "exhausted":
            if not trigger["missed"] or len(steps) != 4 or manifest.get("selected_rung"):  # noqa: PLR2004 - four fixed rungs
                raise ConfigError("an exhausted ladder runs all four rungs and selects none")
        elif outcome == "met":
            if trigger["missed"] or manifest.get("selected_rung") != steps[-1]["rung"]:
                raise ConfigError("a successful ladder stops at its first successful rung")
        else:
            raise ConfigError("a triggered ladder must record its outcome (met or exhausted)")
    if ladder_rows:
        tables["H_ladder"] = pd.DataFrame(ladder_rows)
    if steps and outcome == "met":
        if not manifest.get("confirmation"):
            raise ConfigError("a successful ladder requires confirmation runs")
        confirmed = {
            name: {p: read_predictions(Path(paths[p])) for p in ("p1", "p2", "p3")}
            for name, paths in manifest["confirmation"].items()
        }
        for data in confirmed.values():
            if set(data["p1"].repeat) != set(range(5, 10)) or set(data["p2"].repeat) != set(
                range(10, 20)
            ):
                raise ConfigError("confirmation requires fresh P1 repeats 5–9 and P2 seeds 10–19")
        confirmation_hypotheses, recommendation = hypothesis_table(
            _hypothesis_inputs(confirmed), n_boot=n_boot
        )
        tables["F_confirmation_hypotheses"] = confirmation_hypotheses
        tables["G_confirmation_targets"] = target_table(
            confirmed["psnet_hsi"]["p2"], confirmed["psnet_micronir"]["p2"]
        )
        tables["A_confirmation_headline"] = pd.DataFrame(
            [
                _headline(name, manifest["confirmation"][name], data)
                for name, data in confirmed.items()
            ]
        )
        components = manifest.get("confirmation_ladder", [])
        if [s["rung"] for s in components] != [s["rung"] for s in steps]:
            raise ConfigError("confirmation component rungs differ from the selected ladder")
        component_rows = []
        for step in components:
            for instrument in ("hsi", "micronir"):
                paths = step[instrument]
                data = {p: read_predictions(Path(paths[p])) for p in ("p1", "p2", "p3")}
                component_rows.append(
                    {
                        "rung": step["rung"],
                        "instrument": instrument,
                        **_headline(step["rung"] + "_" + instrument, paths, data),
                    }
                )
        tables["H_confirmation_components"] = pd.DataFrame(component_rows)
    for name, table in tables.items():
        run.write_csv(f"tables/{name}.csv", table)
        run.write_text(
            f"tables/{name}.md",
            f"# {name.replace('_', ' ')}\n\n{_markdown(table)}\n\n{AUDIT_CAVEAT}\n",
        )
    _figures(run, models)
    figure_kinds = ["audit", "maps", "importance_psnet", "importance_b1"]
    if "attention_maps" in auxiliary:
        figure_kinds.append("attention_maps")
    for kind in figure_kinds:
        root = Path(auxiliary[kind])
        sources = (
            list((root / "figures").glob("*.png"))
            if kind == "audit"
            else list((root / "cells").glob("*.png"))
            if kind in ("maps", "attention_maps")
            else [root / "importance.png"]
        )
        if not sources or any(not p.is_file() for p in sources):
            raise ConfigError(f"required {kind} figures are missing")
        for source in sources:
            shutil.copyfile(source, run.file(f"figures/{kind}_{source.name}"))
    sensitivity = read_run_table(Path(auxiliary["sensitivity"]), "summary.csv").rename(
        columns={"mean": "validation_loss_mean", "std": "validation_loss_std"}
    )
    run.write_csv("tables/S1_sensitivity.csv", sensitivity)
    run.write_text(
        "tables/S1_sensitivity.md",
        f"# S1 sensitivity\n\n{_markdown(sensitivity)}\n\n{SENSITIVITY_NOTE}\n",
    )
    run.write_json("run_manifest.json", manifest)
    run.write_json("source_hashes.json", fingerprints)
    notes = [
        "# Full evaluation report",
        "",
        recommendation,
        "",
        AUDIT_CAVEAT,
        "",
        "## Evidence and interpretation",
        "",
        "P1/P2 describe within-batch prediction; the adjacent P3 column is the more "
        "conservative day-held-out estimate. All comparisons use patty-level splits. "
        "No published 100% result can be beaten; matching or superiority claims "
        "require the complete target and hypothesis rules.",
        "",
        "A1 uses 16 augmented mean spectra per patty versus 256 instances for the "
        "primary model, so it also changes the number of optimisation updates. A4 "
        "level-only results use known protein types (oracle-type); unavailable tasks "
        "are blank. S1 uses inner validation only and does not change primary "
        "settings.",
        "",
        "H1 tests an improvement beyond 2 percentage points. H2/H3 use paired, "
        "cell-stratified patty-cluster intervals. H4 reports mean-repeat sensitivity; "
        "its Wilson interval uses only the first repeat, avoiding counting a patty "
        "repeatedly. Holm adjustment for H1/H5 conservatively retains five "
        "hypotheses, assigning p=1 to the CI/threshold hypotheses. Fusion requires "
        "both instruments at inspection time.",
        "",
        "## Tables",
        "",
        *(f"- [{name.replace('_', ' ')}](tables/{name}.md)" for name in tables),
        "",
        "## Reproduction",
        "",
        "Regenerate with `python -m data_in_beef report --manifest <manifest.yaml> "
        "--out <new-directory>`. The resolved manifest and source hashes are "
        "included. Completed inputs and this report are immutable; use a new output "
        "directory.",
    ]
    if "I_level_classes" in tables:
        section = notes.index("## Tables")
        notes[section:section] = [
            "## Combined model (exploratory)",
            "",
            "`combined_hsi` takes the protein type from B1 and the level class from PSNet-19, "
            "steered by the level that B3 regresses (ADR-0019, ADR-0020). Table I compares "
            "exact levels. The idea came after the test results of its parts were known, so it "
            "is exploratory: it does not enter H1–H5, the targets, the ladder or the "
            "recommendation above. Its P3 column shows that naming the exact level on a new "
            "measuring day remains unsolved.",
            "",
        ]
    if ladder_rows and outcome == "met":
        notes[2:2] = [
            f"The selected rung is {manifest.get('selected_rung')}; "
            f"{len(manifest['ladder'])} rungs were tried. Headline estimates are in "
            f"A_confirmation_headline. Original results remain in A_headline. "
            f"Confirmation uses P1 repeats 5–9 and P2 seeds 10–19 on the same patties; "
            f"it limits but cannot remove selection bias. P3 retains the original "
            f"fixed day folds.",
            "",
        ]
    elif ladder_rows:
        notes[2:2] = [
            "The improvement ladder is exhausted: all four rungs were run and none met "
            "every target. As fixed by ADR-0014, no configuration is selected or "
            "confirmed, and the original results in A_headline remain the headline. "
            "Table H reports every rung, the configuration each one extended (chosen by "
            "inner-validation balanced accuracy, ADR-0016), and the best configuration "
            "after it.",
            "",
        ]
    finals = manifest.get("final_models") or {}
    if finals:
        selected = any(name.startswith("selected_") for name in finals)
        notes.extend(["", "## Final fitted models", ""])
        if selected:
            notes.extend(
                [
                    "The run manifest lists the final all-patty checkpoints and prediction "
                    "runs. These fits are for subsequent use and demonstration, not "
                    "performance estimates. Selected bundles include the reference models. "
                    "For deployment, follow the recommendation above rather than assuming "
                    "the neural model is preferable.",
                    "",
                    "Use `python -m data_in_beef predict --model <selected-run>/bundle.json "
                    "--all --device cpu` to load a selected bundle. Training durations and "
                    "stacking weights are fixed from confirmation-fold validation choices.",
                ]
            )
        else:
            notes.extend(
                [
                    "The run manifest lists the final all-patty checkpoints of the primary "
                    "PSNet models. These fits are for subsequent use and demonstration, not "
                    "performance estimates. No ladder configuration was selected, so no "
                    "selected bundle was fitted. For deployment, follow the recommendation "
                    "above rather than assuming the neural model is preferable.",
                    "",
                    "Use `python -m data_in_beef predict --model <final-run>/model.pt --all "
                    "--device cpu` to load a final model. Its training duration is the "
                    "median best epoch of the primary P1 run.",
                ]
            )
    run.write_text("README.md", "\n".join(notes) + "\n")
    run.mark_done()
