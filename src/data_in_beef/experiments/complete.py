"""Resume the ladder, its confirmation, the final models and the full report (ADR-0014).

Each rung extends the best configuration so far, judged on inner validation, instead of
the rung before it. "Best" means the highest inner-validation balanced accuracy, with
log-loss only breaking exact ties (ADR-0016). A ladder whose four rungs all miss a target
is reported as exhausted: no confirmation runs, and the primary results remain the
headline. Completed ladder runs with the same preset, folds and setup are reused unless a
fresh run was requested (ADR-0017).
"""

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
from data_in_beef.data.cache import CATALOG_FILE
from data_in_beef.data.catalog import Catalog
from data_in_beef.errors import ConfigError
from data_in_beef.evaluation.reporting import read_predictions, write_full_report
from data_in_beef.evaluation.research import (
    inner_balanced_accuracy,
    inner_log_loss,
    ladder_trigger,
    paired_ttest,
    repeat_mean,
)
from data_in_beef.experiments.baselines import run_baselines
from data_in_beef.experiments.final import run_final
from data_in_beef.experiments.final_selection import predict_selected, run_selected_final
from data_in_beef.experiments.fuse import run_fusion
from data_in_beef.experiments.interpret import run_maps
from data_in_beef.experiments.ladder import run_ladder_rung
from data_in_beef.experiments.provenance import psnet_matches
from data_in_beef.splits import folds_digest, load_folds
from data_in_beef.utils.runs import (
    RunWriter,
    is_done,
    read_run_json,
    read_run_table,
    read_superseded,
)

CONFIG_DIR = Path("configs")
LADDER = ("R1", "R2", "R3", "R4")
INSTRUMENTS = ("hsi", "micronir")
_BASE_CANDIDATES = {"R1": (), "R2": ("R1",), "R3": ("R1", "R2"), "R4": ("R1", "R2", "R3")}
# Part of the ladder-state tag: a change of the comparison rule starts a new ladder state
# instead of resuming one whose recorded choices followed the old rule.
LADDER_RULES = "ADR-0016"


def _psnet_config(instrument: str, config_dir: Path = CONFIG_DIR) -> PSNetConfig:
    filename = "psnet_hsi.yaml" if instrument == "hsi" else "psnet_micronir.yaml"
    config = from_mapping(PSNetConfig, read_yaml(config_dir / filename))
    return replace(config, evaluation=replace(config.evaluation, protocols=("p1", "p2", "p3")))


def _replays(run: Path, reference: Path, binned: bool) -> bool:
    """Return whether every fold of a replay rung used ``reference`` with ``binned``."""
    if bool(read_run_json(run, "config.json").get("binned")) != binned:
        return False
    details = sorted((run / "fit_details").glob("*.json"))
    expected = str(reference.resolve())
    return bool(details) and all(
        (fold := json.loads(path.read_text(encoding="utf-8"))).get("reference") == expected
        and bool(fold.get("binned")) == binned
        for path in details
    )


def _existing_rung(  # noqa: PLR0913 - the full identity of a ladder run
    paths: PathsConfig,
    config: PSNetConfig,
    protocol: Protocol,
    rung: str,
    *,
    confirmation: bool,
    reference: Path | None = None,
    binned: bool = False,
) -> Path | None:
    """Return a completed R1–R3 run with this preset, these folds and this setup.

    A ladder run depends only on its preset, its folds, its rung and, for R2/R3, the R1
    run it replays and whether inference is binned. Runs from an earlier ladder state or
    from a separately executed R1 are therefore reused instead of retrained. Runs listed
    as superseded are never reused, and the newest match wins.
    """
    saved = paths.runs_dir / "splits" / f"{'confirmation-' if confirmation else ''}{protocol}.json"
    if not saved.is_file():
        return None
    catalog = Catalog.load(paths.cache_dir / CATALOG_FILE)
    expected = folds_digest(load_folds(saved, catalog))
    superseded = read_superseded(paths.runs_dir)
    suffix = "-confirmation" if confirmation else ""
    pattern = f"*_ladder-{rung.lower()}-{config.source.kind}{suffix}_{protocol}"
    for run in sorted(paths.runs_dir.glob(pattern), reverse=True):
        if run.name in superseded or not psnet_matches(run, config):
            continue
        snapshot = read_run_json(run, "config.json")
        if snapshot.get("rung") != rung or bool(snapshot.get("confirmation")) != confirmation:
            continue
        if rung != "R1" and (reference is None or not _replays(run, reference, binned)):
            continue
        if folds_digest(load_folds(run / "splits.json", catalog)) == expected:
            return run
    return None


def _trigger(
    manifest: dict[str, Any], configuration: dict[str, dict[str, str]] | None = None
) -> dict[str, Any]:
    """Apply the targets and H1 to the primary PSNet runs or to a ladder configuration."""
    models = manifest["models"]
    hsi = models["psnet_hsi"] if configuration is None else configuration["hsi"]
    micronir = models["psnet_micronir"] if configuration is None else configuration["micronir"]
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


def _by_rung(steps: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {step["rung"]: step for step in steps}


def _inner_score(step: dict[str, Any], instrument: str) -> tuple[float, float]:
    """Inner-validation T1 balanced accuracy and log-loss, averaged over P1 and P2."""
    tables = [
        read_run_table(Path(step[instrument][p]), "predictions_val.csv") for p in ("p1", "p2")
    ]
    accuracy = sum(inner_balanced_accuracy(table) for table in tables) / len(tables)
    loss = sum(inner_log_loss(table) for table in tables) / len(tables)
    # Rounded so that rungs with identical decisions tie exactly despite summation order.
    return round(accuracy, 9), loss


def _best_rung(steps: list[dict[str, Any]], candidates: tuple[str, ...], instrument: str) -> str:
    """Choose the rung with the highest inner-validation balanced accuracy (ADR-0016).

    Log-loss breaks exact ties, then the earlier rung wins. Log-loss alone rewarded
    sharper but less accurate probabilities (known issue 16).
    """
    rungs = _by_rung(steps)

    def key(rung: str) -> tuple[float, float, str]:
        accuracy, loss = _inner_score(rungs[rung], instrument)
        return -accuracy, loss, rung

    return min(candidates, key=key)


def _setup(steps: list[dict[str, Any]], rung: str, instrument: str) -> dict[str, Any]:
    """Describe what a rung adds, and to which earlier configuration (ADR-0014)."""
    if rung == "R1":
        return {"base": None, "binned": False, "attention": False, "stack": False}
    if rung == "R2":
        return {"base": "R1", "binned": True, "attention": False, "stack": False}
    base = _best_rung(steps, _BASE_CANDIDATES[rung], instrument)
    inherited = _by_rung(steps)[base]["setup"][instrument]
    if rung == "R3":
        return {"base": base, "binned": inherited["binned"], "attention": True, "stack": False}
    return {**inherited, "base": base, "stack": True}


def _evaluate_step(  # noqa: PLR0913 - explicit stage and provenance
    paths: PathsConfig,
    manifest: dict[str, Any],
    state: RunWriter,
    step: dict[str, Any],
    phase_steps: list[dict[str, Any]],
    *,
    confirmation: bool,
    device: str,
    workers: int | str = 1,
    config_dir: Path = CONFIG_DIR,
    reuse: bool = True,
) -> None:
    """Run one rung for both instruments; ``phase_steps`` are the rungs of the same phase.

    With ``reuse``, a completed run with the same identity (:func:`_existing_rung`) is
    used instead of a new one; a fresh run (``reuse=False``) always trains.
    """
    rung = step["rung"]
    protocols: tuple[Protocol, ...] = ("p1", "p2") if confirmation else ("p1", "p2", "p3")
    rungs = _by_rung(phase_steps)
    for instrument in INSTRUMENTS:
        config = _psnet_config(instrument, config_dir)
        setup = step["setup"][instrument]
        for protocol in protocols:
            if _available(step, instrument, protocol):
                continue
            if rung == "R4":
                baselines = manifest["confirmation"] if confirmation else manifest["models"]
                name = "b1_hsi" if instrument == "hsi" else "b1_micronir_mean"
                source = Path(rungs[setup["base"]][instrument][protocol])
                run = run_fusion(
                    paths, source, Path(baselines[name][protocol]), "inner", stack=True
                )
            else:
                reference = None if rung == "R1" else Path(rungs["R1"][instrument][protocol])
                binned = rung != "R1" and setup["binned"]
                existing = (
                    _existing_rung(
                        paths,
                        config,
                        protocol,
                        rung,
                        confirmation=confirmation,
                        reference=reference,
                        binned=binned,
                    )
                    if reuse
                    else None
                )
                run = existing or run_ladder_rung(
                    paths,
                    config,
                    protocol,
                    rung,
                    trigger=step["trigger"],
                    reference=reference,
                    binned=binned,
                    confirmation=confirmation,
                    device=device,
                    workers=workers,
                )
            step[instrument][protocol] = str(run)
            _save(state, manifest)


def _configuration(steps: list[dict[str, Any]], best: dict[str, str]) -> dict[str, Any]:
    rungs = _by_rung(steps)
    return {instrument: rungs[best[instrument]][instrument] for instrument in INSTRUMENTS}


def _confirmation_baselines(
    paths: PathsConfig,
    manifest: dict[str, Any],
    state: RunWriter,
    config_dir: Path = CONFIG_DIR,
    workers: int | str = 1,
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
            runs = run_baselines(paths, config, protocol, confirmation=True, workers=workers)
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
    workers: int | str = 1,
    reuse: bool = True,
) -> Path:
    """Climb the ladder while targets are missed, confirm a successful rung, then report.

    ``reuse=False`` (a fresh run, ADR-0017) trains every ladder run instead of reusing
    completed runs of the same identity from earlier ladder states.
    """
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
    steps: list[dict[str, Any]] = manifest.setdefault("ladder", [])
    configuration: dict[str, Any] | None = None
    for index, rung in enumerate(LADDER):
        trigger = _trigger(manifest, configuration)
        if not trigger["missed"]:
            if len(steps) > index:
                raise ConfigError("recorded workflow continued beyond its stopping rule")
            break
        if len(steps) <= index:
            steps.append(
                {
                    "rung": rung,
                    "trigger": trigger,
                    "setup": {i: _setup(steps, rung, i) for i in INSTRUMENTS},
                }
            )
            _save(state, manifest)
        step = steps[index]
        if step["rung"] != rung:
            raise ConfigError("resume manifest has an invalid rung order")
        _evaluate_step(
            paths,
            manifest,
            state,
            step,
            steps,
            confirmation=False,
            device=device,
            workers=workers,
            config_dir=config_dir,
            reuse=reuse,
        )
        if "best_after" not in step:  # only rungs up to this one, fixed once recorded
            so_far = steps[: index + 1]
            step["best_after"] = {
                i: _best_rung(so_far, tuple(s["rung"] for s in so_far), i) for i in INSTRUMENTS
            }
        configuration = _configuration(steps, step["best_after"])
        _save(state, manifest)
    if steps:
        final_trigger = _trigger(manifest, configuration)
        manifest["ladder_outcome"] = "met" if not final_trigger["missed"] else "exhausted"
        manifest["selected_rung"] = steps[-1]["rung"] if not final_trigger["missed"] else None
        _save(state, manifest)
    if any(s["rung"] == "R3" for s in steps):
        auxiliary = manifest.setdefault("auxiliary", {})
        if "attention_maps" not in auxiliary:
            r3 = _by_rung(steps)["R3"]
            auxiliary["attention_maps"] = str(run_maps(paths, Path(r3["hsi"]["p1"]), device=device))
            _save(state, manifest)
    if steps and manifest["ladder_outcome"] == "met":
        _confirmation_baselines(paths, manifest, state, config_dir, workers)
        confirmation_steps: list[dict[str, Any]] = manifest.setdefault("confirmation_ladder", [])
        for index, selected in enumerate(steps):
            if len(confirmation_steps) <= index:
                confirmation_steps.append(
                    {
                        "rung": selected["rung"],
                        "trigger": selected["trigger"],
                        "setup": selected["setup"],
                    }
                )
                _save(state, manifest)
            step = confirmation_steps[index]
            if step["rung"] != selected["rung"] or step["setup"] != selected["setup"]:
                raise ConfigError("confirmation resume manifest differs from the selected ladder")
            _evaluate_step(
                paths,
                manifest,
                state,
                step,
                confirmation_steps,
                confirmation=True,
                device=device,
                workers=workers,
                config_dir=config_dir,
                reuse=reuse,
            )
            for instrument in INSTRUMENTS:
                step[instrument]["p3"] = selected[instrument]["p3"]
            _save(state, manifest)
        chosen = _configuration(confirmation_steps, steps[-1]["best_after"])
        for instrument, name in (("hsi", "psnet_hsi"), ("micronir", "psnet_micronir")):
            manifest["confirmation"][name] = dict(chosen[instrument])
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
    if steps and manifest["ladder_outcome"] == "met":
        for instrument in INSTRUMENTS:
            name = "selected_" + instrument
            if name not in finals:
                best = steps[-1]["best_after"][instrument]
                chain = manifest["confirmation_ladder"]
                finals[name] = str(
                    run_selected_final(
                        paths,
                        _psnet_config(instrument, config_dir),
                        chain[: [s["rung"] for s in chain].index(best) + 1],
                        instrument,
                        device=device,
                        setup=_by_rung(chain)[best]["setup"][instrument],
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
