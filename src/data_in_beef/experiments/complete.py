"""Resume the fixed remaining ladder, confirmation and final reporting workflow."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from data_in_beef.config import (
    BaselineConfig,
    PathsConfig,
    Protocol,
    PSNetConfig,
    from_mapping,
    read_yaml,
)
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.reporting import read_predictions, write_full_report
from data_in_beef.evaluation.research import ladder_trigger, paired_ttest, repeat_mean
from data_in_beef.experiments.baselines import run_baselines
from data_in_beef.experiments.final import run_final
from data_in_beef.experiments.final_selection import predict_selected, run_selected_final
from data_in_beef.experiments.fuse import run_fusion
from data_in_beef.experiments.interpret import run_maps
from data_in_beef.experiments.ladder import run_ladder_rung
from data_in_beef.experiments.provenance import psnet_matches
from data_in_beef.utils.runs import RunWriter, is_done, read_run_json

CONFIG_DIR = Path("configs")


def _psnet_config(instrument: str, config_dir: Path = CONFIG_DIR) -> PSNetConfig:
    filename = "psnet_hsi.yaml" if instrument == "hsi" else "psnet_micronir.yaml"
    config = from_mapping(PSNetConfig, read_yaml(config_dir / filename))
    return replace(config, evaluation=replace(config.evaluation, protocols=("p1", "p2", "p3")))


def _import_r1_ledger(
    ledger: Path, manifest: dict[str, Any], config_dir: Path
) -> dict[str, Any] | None:
    """Adopt externally executed R1 runs that are complete and match the current presets.

    The ledger may be unfinished (its process stopped, or a later instrument failed);
    only its completed, still-valid runs are adopted and the rest are re-run. The trigger
    is recomputed from the current primary runs instead of being copied from the ledger.
    """
    runs_file = ledger / "runs.json"
    if not runs_file.is_file():
        return None
    recorded = json.loads(runs_file.read_text(encoding="utf-8"))
    step: dict[str, Any] = {"rung": "R1", "trigger": _trigger(manifest), "imported": str(ledger)}
    for instrument in ("hsi", "micronir"):
        config = _psnet_config(instrument, config_dir)
        step[instrument] = {
            protocol: path
            for protocol, path in recorded.get(instrument, {}).items()
            if psnet_matches(Path(path), config)
        }
    return step


def _trigger(manifest: dict[str, Any], step: dict[str, Any] | None = None) -> dict[str, Any]:
    models = manifest["models"]
    hsi = models["psnet_hsi"] if step is None else step["hsi"]
    micronir = models["psnet_micronir"] if step is None else step["micronir"]
    primary = [
        read_predictions(Path(models[name]["p1"])) for name in ("psnet_hsi", "psnet_micronir")
    ]
    best = max(primary, key=lambda table: repeat_mean(table)["t1_balanced_accuracy"])
    h5 = paired_ttest(read_predictions(Path(models["fusion_psnet_equal"]["p1"])), best)
    return ladder_trigger(
        read_predictions(Path(hsi["p1"])),
        read_predictions(Path(hsi["p2"])),
        read_predictions(Path(micronir["p2"])),
        read_predictions(Path(models["b1_hsi"]["p1"])),
        read_predictions(Path(models["b2_hsi"]["p1"])),
        h5_p=h5["p_greater"],
    )


def _save(state: RunWriter, manifest: dict[str, Any]) -> None:
    state.write_json("manifest.json", manifest)


def _available(step: dict[str, Any], instrument: str, protocol: str) -> bool:
    existing = step.setdefault(instrument, {}).get(protocol)
    if existing is not None and not is_done(Path(existing)):
        raise ConfigError(f"recorded run is incomplete: {existing}")
    return existing is not None


def _evaluate_step(  # noqa: PLR0913 - explicit stage and provenance
    paths: PathsConfig,
    manifest: dict[str, Any],
    state: RunWriter,
    step: dict[str, Any],
    previous: dict[str, Any] | None,
    *,
    confirmation: bool,
    device: str,
    config_dir: Path = CONFIG_DIR,
) -> None:
    rung = step["rung"]
    protocols: tuple[Protocol, ...] = ("p1", "p2") if confirmation else ("p1", "p2", "p3")
    for instrument in ("hsi", "micronir"):
        config = _psnet_config(instrument, config_dir)
        for protocol in protocols:
            if _available(step, instrument, protocol):
                continue
            reference = Path(previous[instrument][protocol]) if previous is not None else None
            if rung == "R4":
                baselines = manifest["confirmation"] if confirmation else manifest["models"]
                name = "b1_hsi" if instrument == "hsi" else "b1_micronir_mean"
                if reference is None:
                    raise ConfigError("R4 requires its completed R3 source")
                run = run_fusion(
                    paths, reference, Path(baselines[name][protocol]), "inner", stack=True
                )
            else:
                run = run_ladder_rung(
                    paths,
                    config,
                    protocol,
                    rung,
                    trigger=step["trigger"],
                    reference=reference,
                    confirmation=confirmation,
                    device=device,
                )
            step[instrument][protocol] = str(run)
            _save(state, manifest)


def _confirmation_baselines(
    paths: PathsConfig, manifest: dict[str, Any], state: RunWriter, config_dir: Path = CONFIG_DIR
) -> None:
    confirmed = manifest.setdefault("confirmation", {})
    for instrument, filename in (
        ("hsi", "baseline_hsi.yaml"),
        ("micronir_mean", "baseline_micronir.yaml"),
    ):
        for protocol in ("p1", "p2"):
            names = [f"{kind}_{instrument}" for kind in ("b1", "b2", "rh")]
            if all(protocol in confirmed.get(name, {}) for name in names):
                for name in names:
                    read_predictions(Path(confirmed[name][protocol]))
                continue
            config = from_mapping(BaselineConfig, read_yaml(config_dir / filename))
            runs = run_baselines(paths, config, protocol, confirmation=True)
            for name, run in zip(names, runs, strict=True):
                confirmed.setdefault(name, {})[protocol] = str(run)
                confirmed[name]["p3"] = manifest["models"][name]["p3"]
            _save(state, manifest)


def run_remaining(  # noqa: PLR0912, PLR0913, PLR0915 - fixed sequential workflow and resume gates
    paths: PathsConfig,
    initial: dict[str, Any],
    state_dir: Path,
    destination: Path,
    *,
    device: str = "auto",
    config_dir: Path = CONFIG_DIR,
) -> Path:
    """Complete remaining fixed rungs and fresh confirmation, retaining a resume manifest."""
    request = {
        "initial_sha256": hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
        "destination": str(destination.resolve()),
        "cache_dir": str(paths.cache_dir.resolve()),
        "data_root": str(paths.data_root.resolve()),
    }
    request_file = state_dir / "request.json"
    if request_file.exists() and read_yaml(request_file) != request:
        raise ConfigError("resume request differs from the original manifest, paths or destination")
    if is_done(state_dir):
        manifest = read_run_json(state_dir, "manifest.json")
        if not is_done(Path(manifest["report"])):
            raise ConfigError("completed workflow points to an incomplete report")
        return Path(manifest["report"])
    state = RunWriter(state_dir)
    state.write_json("request.json", request)
    manifest = (
        read_yaml(state_dir / "manifest.json")
        if (state_dir / "manifest.json").exists()
        else copy.deepcopy(initial)
    )
    steps = manifest.setdefault("ladder", [])
    if not steps and manifest.get("r1_execution"):
        imported = _import_r1_ledger(Path(manifest["r1_execution"]), manifest, config_dir)
        if imported is not None and imported["trigger"]["missed"]:
            steps.append(imported)
            _save(state, manifest)
    previous = None
    for index, rung in enumerate(("R1", "R2", "R3", "R4")):
        trigger = _trigger(manifest, previous)
        if not trigger["missed"]:
            if len(steps) > index:
                raise ConfigError("recorded workflow continued beyond its stopping rule")
            break
        if len(steps) <= index:
            steps.append({"rung": rung, "trigger": trigger})
            _save(state, manifest)
        step = steps[index]
        if step["rung"] != rung:
            raise ConfigError("resume manifest has an invalid rung order")
        _evaluate_step(
            paths,
            manifest,
            state,
            step,
            previous,
            confirmation=False,
            device=device,
            config_dir=config_dir,
        )
        previous = step
    if len(steps) >= 3:  # noqa: PLR2004 - R3 introduces attention maps
        auxiliary = manifest.setdefault("auxiliary", {})
        if "attention_maps" not in auxiliary:
            auxiliary["attention_maps"] = str(
                run_maps(paths, Path(steps[2]["hsi"]["p1"]), device=device)
            )
            _save(state, manifest)
    if steps:
        manifest["selected_rung"] = steps[-1]["rung"]
        _confirmation_baselines(paths, manifest, state, config_dir)
        confirmation_steps = manifest.setdefault("confirmation_ladder", [])
        previous = None
        for index, selected in enumerate(steps):
            if len(confirmation_steps) <= index:
                confirmation_steps.append(
                    {"rung": selected["rung"], "trigger": selected["trigger"]}
                )
                _save(state, manifest)
            step = confirmation_steps[index]
            if step["rung"] != selected["rung"]:
                raise ConfigError("confirmation resume manifest has an invalid rung order")
            _evaluate_step(
                paths,
                manifest,
                state,
                step,
                previous,
                confirmation=True,
                device=device,
                config_dir=config_dir,
            )
            for instrument in ("hsi", "micronir"):
                step[instrument]["p3"] = selected[instrument]["p3"]
            previous = step
            _save(state, manifest)
        for instrument, name in (("hsi", "psnet_hsi"), ("micronir", "psnet_micronir")):
            manifest["confirmation"][name] = dict(confirmation_steps[-1][instrument])
        fusion = manifest["confirmation"].setdefault("fusion_psnet_equal", {})
        for protocol in ("p1", "p2", "p3"):
            if protocol not in fusion:
                fusion[protocol] = str(
                    run_fusion(
                        paths,
                        Path(manifest["confirmation"]["psnet_hsi"][protocol]),
                        Path(manifest["confirmation"]["psnet_micronir"][protocol]),
                    )
                )
                _save(state, manifest)
    finals = manifest.setdefault("final_models", {})
    for instrument, preset in (("hsi", "psnet_hsi.yaml"), ("micronir", "psnet_micronir.yaml")):
        if instrument not in finals:
            config = from_mapping(PSNetConfig, read_yaml(config_dir / preset))
            finals[instrument] = str(
                run_final(
                    paths,
                    config,
                    Path(manifest["models"][f"psnet_{instrument}"]["p1"]),
                    device=device,
                )
            )
            _save(state, manifest)
    if steps:
        for instrument in ("hsi", "micronir"):
            name = "selected_" + instrument
            if name not in finals:
                finals[name] = str(
                    run_selected_final(
                        paths,
                        _psnet_config(instrument, config_dir),
                        manifest["confirmation_ladder"],
                        instrument,
                        device=device,
                    )
                )
                _save(state, manifest)
            demo_name = name + "_predictions"
            if demo_name not in finals:
                finals[demo_name] = str(
                    predict_selected(paths, Path(finals[name]) / "bundle.json", None, device)
                )
                _save(state, manifest)
    manifest["report"] = str(destination.resolve())
    _save(state, manifest)
    if is_done(destination):
        if read_run_json(destination, "run_manifest.json") != manifest:
            raise ConfigError("existing completed report belongs to a different workflow")
    else:
        write_full_report(manifest, destination)
    state.mark_done()
    return destination
