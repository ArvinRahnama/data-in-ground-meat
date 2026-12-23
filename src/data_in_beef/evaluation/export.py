"""Export every figure and table of a set of completed runs into one browsable folder.

The export is a copy: it never changes a run. Each call writes a new folder
``outputs/<YYYYmmdd-HHMMSS>_<name>/`` with this layout::

    README.md                 index, headline table and caveats
    manifest.json             the runs the export was made from
    figures/comparison/       cross-model bar and line charts
    figures/models/<model>/<protocol>/   per-run confusion, level, cell, day, training plots
    figures/controls/, figures/ablations/, figures/ladder/, figures/confirmation/
    figures/audit/, figures/maps/, figures/importance/
    tables/                   metrics of every model and protocol, ablations, S1, importance
    data/models/<model>/<protocol>/      predictions.csv and metrics.json of each run
    report/                   the full report (tables A–H and its figures), when available
    reports/<name>/           the E3 robustness, A2 augmentation and A3 channel reviews
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.figures import comparison_figures, metrics_table, run_figures
from data_in_beef.evaluation.research import repeat_mean
from data_in_beef.utils.runs import is_done

__all__ = ["COMPARISON_METRICS", "export_outputs"]

COMPARISON_METRICS = (
    "t1_accuracy",
    "t1_balanced_accuracy",
    "t1_macro_f1",
    "t0_sensitivity",
    "t0_specificity",
    *(f"t0_sensitivity_{level}" for level in range(1, 7)),
    "t2_rmse",
    "t2_rpd",
    "t2_r2",
    "t3_accuracy",
    "t3_macro_f1",
    "t4_accuracy",
    "t4_balanced_accuracy",
    "t4_level_accuracy",
    "t4_level_within_1",
    "within_compliance_PP",
    "within_compliance_SP",
    "within_compliance_CP",
    "per_protein_t3_PP",
    "per_protein_t3_SP",
    "per_protein_t3_CP",
)
_ABLATION_METRICS = ("t1_balanced_accuracy", "t2_rmse", "t3_macro_f1", "t0_sensitivity_1")


def _new_folder(root: Path, name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path, suffix = root / f"{stamp}_{name}", 1
    while path.exists():
        suffix += 1
        path = root / f"{stamp}_{name}-{suffix}"
    path.mkdir(parents=True)
    return path


def _markdown(table: pd.DataFrame, digits: int = 3) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "—" if not np.isfinite(value) else f"{value:.{digits}f}"
        return str(value)

    lines = [
        "| " + " | ".join(map(str, table.columns)) + " |",
        "| " + " | ".join("---" for _ in table.columns) + " |",
    ]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(False)]
    return "\n".join(lines)


def _write_table(table: pd.DataFrame, path: Path, title: str, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path.with_suffix(".csv"), index=False, lineterminator="\n")
    text = f"# {title}\n\n{_markdown(table)}\n" + (f"\n{note}\n" if note else "")
    path.with_suffix(".md").write_text(text, encoding="utf-8")


def _copy(source: Path, target: Path) -> bool:
    if not source.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return True


def _copy_tree(source: Path, target: Path) -> bool:
    if not source.is_dir():
        return False
    shutil.copytree(source, target, dirs_exist_ok=True)
    return True


def _done_runs(section: Mapping[str, Any]) -> dict[str, dict[str, Path]]:
    return {
        name: {p: Path(path) for p, path in protocols.items() if is_done(Path(path))}
        for name, protocols in section.items()
        if isinstance(protocols, dict)
    }


def _run_metrics(run: Path, table: str | None = None) -> dict[str, float]:
    if table is not None:
        frame = pd.read_csv(run / table, dtype={"code": str})
        return repeat_mean(frame)
    summary = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    block = next(iter(summary.values()))
    return dict(block.get("mean", {}))


def _ablation_table(manifest: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    primary = manifest.get("models", {}).get("psnet_hsi", {}).get("p1")
    if primary and is_done(Path(primary)):
        rows.append({"ablation": "primary", **_run_metrics(Path(primary))})
    for name, item in manifest.get("ablations", {}).items():
        run = Path(item["run"] if isinstance(item, dict) else item)
        if is_done(run):
            table = item.get("table") if isinstance(item, dict) else None
            rows.append({"ablation": name, **_run_metrics(run, table)})
    frame = pd.DataFrame(rows)
    columns = ["ablation", *(c for c in _ABLATION_METRICS if c in frame)]
    return frame[columns] if not frame.empty else frame


def _ladder_runs(report: Path) -> dict[str, dict[str, dict[str, Path]]]:
    manifest_file = report / "run_manifest.json"
    if not manifest_file.is_file():
        return {}
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    groups: dict[str, dict[str, dict[str, Path]]] = {"ladder": {}, "confirmation": {}}
    for section in ("ladder", "confirmation_ladder"):
        target = "ladder" if section == "ladder" else "confirmation"
        for step in manifest.get(section, []):
            for instrument in ("hsi", "micronir"):
                runs = step.get(instrument, {})
                name = f"{step['rung']}_{instrument}" + ("" if target == "ladder" else "_confirm")
                groups[target][name] = {p: Path(v) for p, v in runs.items() if is_done(Path(v))}
    for name, runs in manifest.get("confirmation", {}).items():
        groups["confirmation"][name] = {p: Path(v) for p, v in runs.items() if is_done(Path(v))}
    return groups


def _figures_for(groups: Mapping[str, Mapping[str, Path]], root: Path) -> int:
    count = 0
    for name, protocols in groups.items():
        for protocol, run in protocols.items():
            count += len(
                run_figures(run, root / name / protocol, label=f"{name} · {protocol.upper()}")
            )
    return count


def _readme(  # noqa: PLR0913 - one index page assembled from the export parts
    destination: Path,
    metrics: pd.DataFrame,
    counts: Mapping[str, int],
    *,
    report: Path | None,
    reports: Mapping[str, Path],
    manifest: Mapping[str, Any],
) -> None:
    lines = [
        "# Data in Beef — exported results",
        "",
        f"Exported {datetime.now().isoformat(timespec='seconds')}. Every file here is a copy; "
        "the source runs are listed in `manifest.json` and stay unchanged in `runs/`.",
        "",
        AUDIT_CAVEAT,
        "",
    ]
    if not metrics.empty:
        wide = metrics.pivot(index="model", columns="protocol", values="t1_balanced_accuracy_mean")
        wide = wide.reindex(list(dict.fromkeys(metrics.model)))
        headline = pd.DataFrame(
            {
                "model": wide.index,
                **{
                    f"T1 balanced accuracy {p.upper()}": wide.get(p, pd.Series(np.nan, wide.index))
                    for p in ("p1", "p2", "p3")
                },
            }
        )
        p1 = metrics[metrics.protocol == "p1"].set_index("model")
        headline["T2 RMSE P1"] = headline.model.map(p1.get("t2_rmse_mean", pd.Series(dtype=float)))
        headline["T3 macro-F1 P1"] = headline.model.map(
            p1.get("t3_macro_f1_mean", pd.Series(dtype=float))
        )
        lines += [
            "## Headline",
            "",
            "Means over repeats. P2 matches the published 70:30 design; P3 (leave one "
            "acquisition day out) is the conservative estimate.",
            "",
            _markdown(headline.reset_index(drop=True)),
            "",
        ]
    lines += [
        "## Contents",
        "",
        "| Folder | What it holds |",
        "| --- | --- |",
        "| `figures/comparison/` | T1, T2 and T3 by model and protocol; detection by level; "
        "ablations; S1 sensitivity |",
        f"| `figures/models/` | {counts.get('models', 0)} per-run figures: confusion matrices, "
        "level scatter, per-cell accuracy, held-out days (P3), learning curves |",
        f"| `figures/controls/`, `figures/ablations/` | {counts.get('controls', 0)} + "
        f"{counts.get('ablations', 0)} per-run figures |",
        f"| `figures/ladder/` | {counts.get('ladder', 0)} figures of the improvement-ladder "
        "rungs |",
        *(
            [
                f"| `figures/confirmation/` | {counts['confirmation']} figures of the selected "
                "ladder's fresh-repeat confirmation |"
            ]
            if counts.get("confirmation")
            else []
        ),
        f"| `figures/audit/` | {counts.get('audit', 0)} E0 day-confound audit figures |",
        f"| `figures/maps/` | {counts.get('maps', 0)} chemical maps (per patty and per cell) |",
        f"| `figures/importance/` | {counts.get('importance', 0)} band-importance curves |",
        "| `tables/` | `metrics_by_model` (every model × protocol), ablations, S1, importance |",
        "| `data/models/` | predictions and metrics of each run |",
    ]
    if report is not None:
        lines.append("| `report/` | full report: tables A–H, hypotheses, targets, figures |")
    for name in reports:
        lines.append(f"| `reports/{name}/` | {name} review |")
    if "r1_execution" in manifest:
        lines += ["", f"R1 ledger: `{manifest['r1_execution']}`."]
    (destination / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _update_index(root: Path) -> None:
    exports = sorted((p for p in root.iterdir() if (p / "README.md").is_file()), reverse=True)
    lines = [
        "# Exported results",
        "",
        "Newest first. Each folder is a complete, self-contained export; open its `README.md`.",
        "",
        *(f"- [{p.name}]({p.name}/README.md)" for p in exports),
    ]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_outputs(  # noqa: PLR0912 - one pass over every optional evidence type
    manifest: Mapping[str, Any],
    outputs_dir: Path,
    *,
    report: Path | None = None,
    reports: Mapping[str, Path] | None = None,
    name: str = "full-run",
) -> Path:
    """Copy and draw every available figure and table into a new export folder.

    Parameters
    ----------
    manifest : mapping
        Nested experiment manifest (``models``, ``controls``, ``ablations``, ``auxiliary``).
        Incomplete or missing runs are skipped, so partial pipelines export too.
    outputs_dir : Path
        Root of all exports, usually ``outputs/``.
    report : Path, optional
        Completed full report to include under ``report/``.
    reports : mapping of str to Path, optional
        Further review folders to include under ``reports/<name>/``.
    name : str, default "full-run"
        Suffix of the export folder name.

    Returns
    -------
    Path
        The new export folder.
    """
    destination = _new_folder(outputs_dir, name)
    figures, tables = destination / "figures", destination / "tables"
    counts: dict[str, int] = {}
    models = _done_runs(manifest.get("models", {}))
    counts["models"] = _figures_for(models, figures / "models")
    for model, protocols in models.items():
        for protocol, run in protocols.items():
            for file in ("predictions.csv", "metrics.json", "fold_metrics.csv"):
                _copy(run / file, destination / "data" / "models" / model / protocol / file)
    controls = {
        n: {"p1": Path(p)} for n, p in manifest.get("controls", {}).items() if is_done(Path(p))
    }
    counts["controls"] = _figures_for(controls, figures / "controls")
    ablations = {
        n: {"p1": Path(p)}
        for n, p in manifest.get("ablations", {}).items()
        if isinstance(p, str) and is_done(Path(p))
    }
    counts["ablations"] = _figures_for(ablations, figures / "ablations")
    metrics = metrics_table(models, COMPARISON_METRICS) if models else pd.DataFrame()
    if not metrics.empty:
        _write_table(metrics, tables / "metrics_by_model", "Metrics by model and protocol")
    ablation = _ablation_table(manifest)
    if not ablation.empty:
        _write_table(ablation, tables / "ablations", "PSNet ablations (HSI, P1)")
    auxiliary = {k: Path(v) for k, v in manifest.get("auxiliary", {}).items() if is_done(Path(v))}
    sensitivity = None
    if "sensitivity" in auxiliary:
        sensitivity = pd.read_csv(auxiliary["sensitivity"] / "summary.csv").rename(
            columns={"mean": "validation_loss_mean", "std": "validation_loss_std"}
        )
        _write_table(sensitivity, tables / "sensitivity_s1", "S1 inner-validation sensitivity")
    if not metrics.empty:
        comparison_figures(
            metrics, figures / "comparison", ablations=ablation, sensitivity=sensitivity
        )
    counts["audit"] = sum(
        _copy(png, figures / "audit" / png.name)
        for key in ("audit",)
        if key in auxiliary
        for png in sorted((auxiliary[key] / "figures").glob("*.png"))
    )
    counts["maps"] = 0
    for key in ("maps", "attention_maps"):
        if key in auxiliary:
            for part in ("patties", "cells"):
                for png in sorted((auxiliary[key] / part).glob("*.png")):
                    counts["maps"] += _copy(png, figures / key / part / png.name)
    counts["importance"] = 0
    for key in ("importance_psnet", "importance_b1"):
        if key in auxiliary:
            label = key.removeprefix("importance_")
            counts["importance"] += _copy(
                auxiliary[key] / "importance.png", figures / "importance" / f"{label}.png"
            )
            _copy(auxiliary[key] / "importance.csv", tables / f"importance_{label}.csv")
    counts["ladder"] = counts["confirmation"] = 0
    if report is not None and is_done(report):
        _copy_tree(report, destination / "report")
        for group, runs in _ladder_runs(report).items():
            counts[group] += _figures_for(runs, figures / group)
    else:
        report = None
    copied = {}
    for key, path in (reports or {}).items():
        if is_done(path) and _copy_tree(path, destination / "reports" / key):
            copied[key] = path
    (destination / "manifest.json").write_text(
        json.dumps({**dict(manifest), "report": str(report) if report else None}, indent=2),
        encoding="utf-8",
    )
    _readme(destination, metrics, counts, report=report, reports=copied, manifest=manifest)
    _update_index(outputs_dir)
    return destination
