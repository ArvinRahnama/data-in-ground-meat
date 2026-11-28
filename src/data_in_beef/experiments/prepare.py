"""Dataset preparation tasks behind the ``catalog`` and ``cache`` commands."""

from __future__ import annotations

import logging
from collections import Counter

from data_in_beef.config import EvaluationConfig, PathsConfig, Protocol
from data_in_beef.data.cache import CATALOG_FILE, DatasetCache, build_cache
from data_in_beef.data.catalog import Catalog, build_catalog, validate_real_dataset
from data_in_beef.splits import Fold, make_folds, save_folds

__all__ = ["run_cache", "run_catalog", "run_splits"]

logger = logging.getLogger(__name__)


def run_catalog(paths: PathsConfig, *, check_real_dataset: bool = True) -> Catalog:
    """Build the catalogue, validate it, and write ``catalog.csv`` to the cache directory.

    Parameters
    ----------
    paths : PathsConfig
        Dataset and cache locations.
    check_real_dataset : bool, default True
        Also check the verified facts of the real dataset (240 patties, cell counts, day table).
    """
    catalog = build_catalog(paths.data_root)
    if check_real_dataset:
        validate_real_dataset(catalog)
    catalog.save(paths.cache_dir / CATALOG_FILE)
    days = Counter(p.day for p in catalog.patties)
    logger.info(
        "catalogue: %d patties, %d pixels, %d acquisition days (%s)",
        len(catalog),
        sum(catalog.n_pixels),
        len(days),
        ", ".join(f"{day}: {n}" for day, n in sorted(days.items())),
    )
    return catalog


def run_cache(paths: PathsConfig, *, force: bool = False) -> DatasetCache:
    """Build the HSI pixel cache and the microNIR scan cache (or reuse an up-to-date one)."""
    return build_cache(paths.data_root, paths.cache_dir, force=force)


def run_splits(
    paths: PathsConfig, protocol: Protocol, config: EvaluationConfig | None = None
) -> tuple[list[Fold], Catalog]:
    """Generate the folds of a protocol from the cached catalogue and save them for inspection.

    The folds are written to ``<runs_dir>/splits/<protocol>.json``.
    """
    catalog = Catalog.load(paths.cache_dir / CATALOG_FILE)
    folds = make_folds(catalog, protocol, config or EvaluationConfig())
    save_folds(paths.runs_dir / "splits" / f"{protocol}.json", folds, catalog)
    return folds, catalog
