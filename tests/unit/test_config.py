from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import pytest

from data_in_beef.config import (
    PathsConfig,
    PreprocessConfig,
    PSNetConfig,
    from_mapping,
    load_paths,
    read_yaml,
)
from data_in_beef.errors import ConfigError


@dataclass(frozen=True)
class Inner:
    p: float
    sizes: tuple[int, ...] = (2, 4)


@dataclass(frozen=True)
class Outer:
    name: str
    kind: Literal["a", "b"]
    inner: Inner
    flag: bool = False
    limit: int | None = None
    items: tuple[str, ...] = field(default_factory=tuple)


def test_from_mapping_builds_nested_dataclasses() -> None:
    value = from_mapping(
        Outer, {"name": "x", "kind": "b", "inner": {"p": 1, "sizes": [8]}, "items": ["u", "v"]}
    )
    assert value == Outer(name="x", kind="b", inner=Inner(p=1.0, sizes=(8,)), items=("u", "v"))
    assert isinstance(value.inner.p, float)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"name": "x", "kind": "a", "inner": {"p": 1}, "typo": 1}, "unknown keys"),
        ({"name": "x", "kind": "a"}, "missing required key 'inner'"),
        ({"name": "x", "kind": "c", "inner": {"p": 1}}, "must be one of"),
        ({"name": "x", "kind": "a", "inner": {"p": "high"}}, "expected a number"),
        ({"name": "x", "kind": "a", "inner": {"p": True}}, "expected a number"),
        ({"name": "x", "kind": "a", "inner": {"p": 1}, "flag": 1}, "expected true or false"),
        ({"name": "x", "kind": "a", "inner": {"p": 1}, "limit": 2.5}, "expected an integer"),
        ({"name": "x", "kind": "a", "inner": {"p": 1, "sizes": 3}}, "expected a list"),
    ],
)
def test_from_mapping_is_strict(data: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_mapping(Outer, data)


def test_optional_field_accepts_null() -> None:
    value = from_mapping(Outer, {"name": "x", "kind": "a", "inner": {"p": 0}, "limit": None})
    assert value.limit is None


def test_read_yaml_rejects_non_mappings(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        read_yaml(path)
    with pytest.raises(ConfigError, match="not found"):
        read_yaml(tmp_path / "missing.yaml")


def _paths_file(tmp_path: Path) -> Path:
    configs = tmp_path / "repo" / "configs"
    configs.mkdir(parents=True)
    path = configs / "paths.yaml"
    path.write_text(
        "data_root: Datasets/B\ncache_dir: data/interim\nruns_dir: runs\n", encoding="utf-8"
    )
    return path


def test_load_paths_resolves_against_the_repository_root(tmp_path: Path) -> None:
    paths = load_paths(_paths_file(tmp_path), environ={})
    root = (tmp_path / "repo").resolve()
    assert paths == PathsConfig(root / "Datasets/B", root / "data/interim", root / "runs")


def test_load_paths_applies_environment_overrides(tmp_path: Path) -> None:
    override = tmp_path / "elsewhere"
    paths = load_paths(_paths_file(tmp_path), environ={"DIB_DATA_ROOT": str(override)})
    assert paths.data_root == override
    assert paths.runs_dir == (tmp_path / "repo" / "runs").resolve()


def test_repository_paths_file_loads() -> None:
    repo_paths = Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"
    paths = load_paths(repo_paths, environ={})
    assert paths.data_root.name == "Burger-Dataset"


@pytest.mark.parametrize("channel", ["snv", "sg1"])
def test_a3_presets_change_only_channels_and_protocols(channel):
    base = from_mapping(PSNetConfig, read_yaml(Path("configs/psnet_hsi.yaml")))
    config = from_mapping(PSNetConfig, read_yaml(Path(f"configs/ablations/a3_{channel}_only.yaml")))
    assert config.preprocess.channels == (channel,)
    assert config.evaluation.protocols == ("p1",)
    assert (
        replace(
            config,
            preprocess=replace(config.preprocess, channels=base.preprocess.channels),
            evaluation=base.evaluation,
        )
        == base
    )


@pytest.mark.parametrize("channels", [(), ("snv", "snv"), ("sg1", "snv"), ("invalid",)])
def test_psnet_rejects_unsupported_channel_combinations(channels):
    with pytest.raises(ConfigError, match="channels"):
        PSNetConfig(preprocess=PreprocessConfig(channels=channels))
