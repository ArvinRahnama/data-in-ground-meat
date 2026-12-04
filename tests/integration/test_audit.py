from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from data_in_beef.cli import main
from data_in_beef.data.cache import build_cache
from data_in_beef.evaluation.audit_reporting import AUDIT_CAVEAT
from tests.conftest import make_synthetic_dataset


def test_audit_cli_writes_complete_reproducible_outputs(tmp_path: Path, monkeypatch):
    for variable in ("DIB_DATA_ROOT", "DIB_CACHE_DIR", "DIB_RUNS_DIR"):
        monkeypatch.delenv(variable, raising=False)
    root = make_synthetic_dataset(tmp_path / "dataset", replicates=4)
    cache = tmp_path / "cache"
    build_cache(root, cache)
    paths = tmp_path / "paths.yaml"
    paths.write_text(
        yaml.safe_dump(
            {"data_root": str(root), "cache_dir": str(cache), "runs_dir": str(tmp_path / "runs")}
        ),
        encoding="utf-8",
    )
    config = tmp_path / "audit.yaml"
    config.write_text(
        "n_splits: 2\nn_repeats: 1\nn_permutations: 3\nn_components: 1\n", encoding="utf-8"
    )
    assert main(["--paths", str(paths), "audit", "--config", str(config)]) == 0
    run = next((tmp_path / "runs").iterdir())
    assert (run / "DONE").exists()
    assert AUDIT_CAVEAT in (run / "audit_report.md").read_text(encoding="utf-8")
    assert len(list((run / "figures").glob("*.png"))) == 3
    metrics = json.loads((run / "metrics.json").read_text())
    assert len(metrics["probe"]) == 2
    assert metrics["require_p3_alongside"] is False
    design = json.loads((run / "splits.json").read_text())
    assert len(design["labels"]) == 4
    predictions = pd.read_csv(run / "probe_predictions.csv")
    assert len(predictions) == 8
    assert not predictions.duplicated(["preprocessing", "repeat", "code"]).any()
    environment = json.loads((run / "environment.json").read_text())
    assert len(environment["white_profile_digests"]) == 8
    # Missing inputs must fail without claiming a completed second run.
    (root / "HSI/250122/references/White-profile.mat").unlink()
    assert main(["--paths", str(paths), "audit", "--config", str(config)]) == 1
    assert len(list((tmp_path / "runs").glob("*/DONE"))) == 1
