"""Interpretation orchestration using only completed, matched out-of-fold runs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from data_in_beef.config import PathsConfig, PSNetConfig, SourceConfig, from_mapping
from data_in_beef.data.cache import open_cache
from data_in_beef.data.hsi_files import hsi_paths, read_cube, read_mask
from data_in_beef.data.sources import HsiMeanSource, make_source
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.ablation_reporting import verify_mean_replay
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from data_in_beef.evaluation.metrics import TYPE_LABELS, compute_metrics
from data_in_beef.experiments.evaluate import prediction_rows
from data_in_beef.interpretation.band_importance import occlusion_windows, plot_importance
from data_in_beef.interpretation.maps import contact_sheet, render_map, validate_map_provenance
from data_in_beef.models.baselines import BaselineModel
from data_in_beef.models.psnet import PSNet
from data_in_beef.models.psnet_ensemble import PSNetEnsemble
from data_in_beef.models.psnet_mil import PSNetMIL
from data_in_beef.splits import load_folds
from data_in_beef.utils.runs import (
    RunWriter,
    create_run_dir,
    read_run_arrays,
    read_run_json,
    read_run_table,
)


def run_maps(  # noqa: PLR0915 - shared spatial rendering and checkpoint provenance
    paths: PathsConfig,
    reference: Path,
    codes: Sequence[str] | None = None,
    *,
    device: str = "auto",
) -> Path:
    """Render repeat-zero held-out maps, retaining fold and coordinate provenance."""
    config = read_run_json(reference, "config.json")
    environment = read_run_json(reference, "environment.json")
    attention_run = config.get("model") == "psnet_ensemble" and config.get("rung") == "R3"
    if (
        (config.get("model") != "psnet" and not attention_run)
        or config.get("permutation_control")
        or config.get("source", {}).get("kind") != "hsi_pixels"
    ):
        raise ConfigError("maps require an unpermuted pixel PSNet or R3 run")
    cache = open_cache(paths.cache_dir)
    if environment.get("cache_digest") != cache.digest:
        raise ConfigError("map cache differs from the prediction run")
    folds = [
        f
        for f in load_folds(reference / "splits.json", cache.catalog)
        if f.protocol == "p1" and f.repeat == 0
    ]
    mapping = {c: f for f in folds for c in f.test}
    selected = tuple(codes) if codes is not None else cache.catalog.codes
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(mapping):
        raise ConfigError("maps require unique codes with saved P1 repeat-zero test predictions")
    table = read_run_table(reference, "predictions.csv")
    table["code"] = table.code.astype(str)
    table = table[table.repeat == 0].set_index("code")
    name = "attention-maps" if attention_run else "chemical-maps"
    run = RunWriter(create_run_dir(paths.runs_dir, name, "e5"))
    attention_models: dict[str, PSNetMIL] = {}
    source = make_source(cache, **asdict(from_mapping(SourceConfig, config["source"])))
    by_cell: dict[str, list[Path]] = defaultdict(list)
    metadata = []
    band = int(np.argmin(np.abs(cache.hsi_wavelengths_nm - 1248)))
    for code in selected:
        fold = mapping[code]
        details = read_run_json(reference, f"fit_details/{fold.key}.json")
        if details["fold"] != fold.to_dict():
            raise ConfigError("map model provenance differs from saved splits")
        validate_map_provenance(code, details["fold"])
        patty = cache.catalog.patty(code)
        raw_paths = hsi_paths(paths.data_root, code, patty.day)
        mask, cube = read_mask(raw_paths.mask), read_cube(raw_paths.cube)
        start, stop = cache.pixel_ranges[code]
        coords = np.array(cache.coords[start:stop])
        attention = None
        if attention_run:
            if fold.key not in attention_models:
                ensemble = PSNetEnsemble.load(reference / f"models/r0_f{fold.fold}.pt", device)
                if ensemble.provenance.get("fold") != fold.to_dict() or any(
                    member.provenance.get("fold") != fold.to_dict() for member in ensemble.members
                ):
                    raise ConfigError("attention checkpoint provenance differs from saved splits")
                first = ensemble.members[0]
                if not isinstance(first, PSNetMIL):
                    raise ConfigError("R3 maps require an attention-pooled first member")
                attention_models[fold.key] = first
            model = attention_models[fold.key]
            raw = source.instances(code)
            model.predict_arrays({code: raw})
            attention = model.attention_weights[code]
            proba, levels = model.raw_outputs(raw)
            run.write_arrays(f"attention/{code}.npz", {"weights": attention, "coords": coords})
        else:
            outputs = read_run_arrays(reference, f"instance_outputs/r0_{code}.npz")
            if int(outputs["fold"][0]) != fold.fold:
                raise ConfigError("map instance outputs belong to a different fold")
            proba, levels = outputs["type_proba"], outputs["level_by_protein"]
        destination = run.file(f"patties/{code}.png")
        render_map(
            destination,
            code,
            cube[:, :, band],
            mask,
            coords,
            proba.astype(np.float32),
            levels.astype(np.float32),
            TYPE_LABELS.index(str(table.loc[code, "pred_type"])),
            fold.to_dict(),
            attention=attention,
        )
        by_cell[patty.cell].append(destination)
        metadata.append(
            {
                "code": code,
                "cell": patty.cell,
                "fold": fold.to_dict(),
                "background_nm": float(cache.hsi_wavelengths_nm[band]),
                "coordinate_order": "row-major mask",
                "n_pixels": len(coords),
            }
        )
    for cell, images in by_cell.items():
        contact_sheet(images, run.file(f"cells/{cell}.png"))
    run.write_json(
        "manifest.json",
        {
            "reference": str(reference.resolve()),
            "cache_digest": cache.digest,
            "pixel_model": "R3 first attention member" if attention_run else "primary PSNet",
            "maps": metadata,
        },
    )
    run.write_text(
        "README.md",
        "# Out-of-fold chemical maps\n\nPixel predictions use weak patty labels; "
        "they are not validated pixel ground truth. "
        + (
            "R3 layers diagnose only the first attention member, not the ensemble's "
            "binned predictions. Attention weights sum to one over each patty; they "
            "are not calibrated probabilities of adulteration.\n\n"
            if attention_run
            else "\n\n"
        )
        + f"{AUDIT_CAVEAT}\n",
    )
    run.mark_done()
    return run.path


def run_importance(paths: PathsConfig, reference: Path, device: str = "auto") -> Path:  # noqa: PLR0912 - provenance gates precede inference
    """Occlude standardized spectral inputs of the five repeat-zero held-out models."""
    config = read_run_json(reference, "config.json")
    environment = read_run_json(reference, "environment.json")
    if config.get("model") not in ("psnet", "b1") or config.get("permutation_control"):
        raise ConfigError("importance requires an unpermuted PSNet or B1 run")
    cache = open_cache(paths.cache_dir)
    if environment.get("cache_digest") != cache.digest:
        raise ConfigError("importance cache differs from the prediction run")
    source = (
        make_source(cache, **asdict(from_mapping(SourceConfig, config["source"])))
        if config["model"] == "psnet"
        else HsiMeanSource(cache)
    )
    if source.name not in ("hsi_pixels", "hsi_mean"):
        raise ConfigError("E5 importance requires HSI")
    if config["model"] == "psnet":
        parsed = from_mapping(
            PSNetConfig, {k: v for k, v in config.items() if k != "permutation_control"}
        )
        if parsed.training.task != "multitask" or parsed.training.representation != "instances":
            raise ConfigError("E5 requires the primary multitask pixel model")
    folds = [
        f
        for f in load_folds(reference / "splits.json", cache.catalog)
        if f.protocol == "p1" and f.repeat == 0
    ]
    if not folds or {c for f in folds for c in f.test} != set(cache.catalog.codes):
        raise ConfigError("importance requires complete P1 repeat zero")
    run = RunWriter(create_run_dir(paths.runs_dir, f"importance-{config['model']}", "e5"))
    rows = []
    saved_predictions = read_run_table(reference, "predictions.csv")
    for fold in folds:
        model = (
            PSNet.load(reference / f"models/r0_f{fold.fold}.pt", device)
            if config["model"] == "psnet"
            else BaselineModel.load(reference / f"models/r0_f{fold.fold}.pt")
        )
        if isinstance(model, PSNet):
            if model.provenance.get("fold") != fold.to_dict():
                raise ConfigError("importance checkpoint provenance differs from saved folds")
        elif set(model.type_model.details["training_codes"]) != set(fold.outer_train):
            raise ConfigError("importance baseline training provenance differs from saved folds")
        replay = prediction_rows(model.predict(fold.test, source), fold, cache.catalog)
        verify_mean_replay(
            saved_predictions[
                (saved_predictions.repeat == 0) & (saved_predictions.fold == fold.fold)
            ],
            replay,
        )
        original = compute_metrics(replay)
        for start, stop, centre in occlusion_windows(source.wavelengths_nm):
            if isinstance(model, PSNet):
                model.fitted_module().occlusion = (start, stop)
            else:
                model.occlusion = (start, stop)
            perturbed = compute_metrics(
                prediction_rows(model.predict(fold.test, source), fold, cache.catalog)
            )
            rows.append(
                {
                    "fold": fold.fold,
                    "band_start": start,
                    "band_stop": stop,
                    "wavelength_nm": centre,
                    "delta_ba": original["t1_balanced_accuracy"]
                    - perturbed["t1_balanced_accuracy"],
                    "delta_rmse": perturbed["t2_rmse"] - original["t2_rmse"],
                }
            )
        run.write_csv("importance.csv", pd.DataFrame(rows))
    plot_importance(pd.DataFrame(rows), run.file("importance.png"))
    run.write_json(
        "manifest.json",
        {
            "reference": str(reference.resolve()),
            "cache_digest": cache.digest,
            "window_bands": 8,
            "stride_bands": 4,
            "replacement": "training mean after centering",
        },
    )
    run.write_text(
        "README.md",
        "# Spectral occlusion importance\n\nPositive changes indicate worse predictions "
        "after occlusion. Curves describe this fitted model; they do not prove chemical "
        f"specificity.\n\n{AUDIT_CAVEAT}\n",
    )
    run.mark_done()
    return run.path
