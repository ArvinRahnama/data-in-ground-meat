"""Orchestrate the E0 confound audit from cached patty means and daily reference profiles."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from data_in_beef.config import AuditConfig, PathsConfig
from data_in_beef.data.cache import open_cache
from data_in_beef.data.hsi_files import BAND_REC_START, HSI_DIR, read_reference_profile
from data_in_beef.evaluation.audit_reporting import reference_drift, write_audit_report
from data_in_beef.models.day_probe import (
    PREPROCESSINGS,
    ProbeDesign,
    describe_pca,
    make_probe_design,
    prepare_probe_spectra,
    run_day_probe,
)
from data_in_beef.utils.logging_setup import configure_logging
from data_in_beef.utils.runs import RunWriter, capture_environment, create_run_dir

__all__ = ["run_audit"]

logger = logging.getLogger(__name__)


def run_audit(paths: PathsConfig, config: AuditConfig, *, log_level: str = "INFO") -> Path:
    """Run the complete audit and return its directory; write DONE only after all outputs.

    Input fingerprints cover the verified cache and the full daily reference arrays. The
    pixel cache is memory mapped; only patty means enter the analysis.
    """
    cache = open_cache(paths.cache_dir)
    table = cache.catalog.table()
    days = tuple(sorted(table.day.unique()))
    references = [read_reference_profile(paths.data_root / HSI_DIR / day, "white") for day in days]
    curves, drift = reference_drift(
        np.stack([profile.mean(axis=0) for profile in references]), days, cache.hsi_wavelengths_nm
    )
    spectra = cache.means[:, BAND_REC_START:].astype(np.float64)
    probe_mask = (table.protein == "C") & table.day.isin(config.probe_days)
    probe_table = table.loc[probe_mask]
    labels = np.asarray(probe_table.day == config.probe_days[1], dtype=np.int64)
    design = make_probe_design(tuple(probe_table.code), labels, config)
    pca_scores, pca_variance = describe_pca(spectra, table, config)
    run = RunWriter(create_run_dir(paths.runs_dir, "audit", "e0"))
    configure_logging(log_level, run.file("run.log"))
    run.write_text("config.yaml", yaml.safe_dump(dataclasses.asdict(config), sort_keys=False))
    run.write_json(
        "environment.json",
        capture_environment(
            {
                "catalog_digest": cache.catalog.digest(),
                "cache_digest": cache.digest,
                "white_profile_digests": {
                    day: hashlib.sha256(profile.tobytes()).hexdigest()
                    for day, profile in zip(days, references, strict=True)
                },
                "paths": {key: str(value) for key, value in dataclasses.asdict(paths).items()},
            }
        ),
    )
    run.write_json(
        "splits.json",
        {
            "protocol": "e0",
            "catalog_digest": cache.catalog.digest(),
            "codes": design.codes,
            "day_labels": config.probe_days,
            "labels": design.labels.tolist(),
            "test_fold": design.test_fold.tolist(),
            "encoding": "axis 0: observed then null permutations; test_fold axes 1/2: repeat/patty",
        },
    )
    logger.info(
        "audit: %d controls, %d days; outputs in %s", len(design.codes), len(days), run.path
    )
    try:
        tables = _probe_tables(spectra[probe_mask.to_numpy()], design, config)
        tables.update(
            {
                "white_reference_curves": curves,
                "white_reference_summary": drift,
                "pca_scores": pca_scores,
                "pca_variance": pca_variance,
            }
        )
        write_audit_report(run, tables, config)
        logger.info("audit complete: %s", run.path / "audit_report.md")
        run.mark_done()
    finally:
        configure_logging(log_level)
    return run.path


def _probe_tables(
    spectra: NDArray[np.float64], design: ProbeDesign, config: AuditConfig
) -> dict[str, pd.DataFrame]:
    """Collect identically evaluated RAW and B1 probe tables."""
    predictions, repeats, permutations, summary = [], [], [], []
    for preprocessing in PREPROCESSINGS:
        logger.info("day probe: %s preprocessing", preprocessing)
        transformed = prepare_probe_spectra(spectra, preprocessing, config.sg_window)
        result = run_day_probe(transformed, design, config)
        predictions.append(result.predictions.assign(preprocessing=preprocessing))
        repeats.append(result.repeats.assign(preprocessing=preprocessing))
        permutations.append(result.permutations.assign(preprocessing=preprocessing))
        summary.append(
            {
                "preprocessing": preprocessing,
                "n_patties": len(design.codes),
                "accuracy_mean": float(result.repeats.accuracy.mean()),
                "accuracy_sd": float(result.repeats.accuracy.std(ddof=1))
                if config.n_repeats > 1
                else 0.0,
                "auc_mean": float(result.repeats.auc.mean()),
                "auc_sd": float(result.repeats.auc.std(ddof=1)) if config.n_repeats > 1 else 0.0,
                "p_value": result.p_value,
            }
        )
    return {
        "probe_predictions": pd.concat(predictions, ignore_index=True),
        "probe_repeats": pd.concat(repeats, ignore_index=True),
        "probe_permutations": pd.concat(permutations, ignore_index=True),
        "probe_summary": pd.DataFrame(summary),
    }
