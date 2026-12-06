# ADR-0013 — End-to-end pipeline, run reuse, outputs folder and interactive menu

- Status: Accepted
- Date: 2026-12-06

## Context

By M9 the project had about 60 separate experiment runs. Each was started by hand with its own command, and the full report needed a hand-written manifest of run paths. Three problems followed:

- **No single reproducible command.** Re-creating the results meant re-typing dozens of commands in the right order.
- **Stale results went unnoticed.** [ADR-0012](0012-equal-optimisation-budget.md) changed the microNIR and A1 presets, so every run made with the old presets, and every result built on them (fusion, H5, the ladder trigger), became invalid. Nothing in the manifest showed this.
- **Results were hard to browse.** Figures and tables were scattered over hundreds of git-ignored run directories.

The plan ([08 M10](../08-implementation-plan.md#m10--report)) also asked for a report under `documentation/results/`. That folder is committed, so writing every intermediate report there would fill the specification with provisional numbers.

## Decision

1. **`full-run` runs the project as one ordered table of stages** (`experiments/pipeline.py`). The stages are:
   - catalogue and cache, then the E0 audit;
   - the baselines on HSI, microNIR means and microNIR scans, for P1–P3;
   - PSNet on the same inputs, both permutation controls, and E8 fusion;
   - the ablations A1–A5, the maps, band importance, S1, and the E3/A2/A3 reviews.

   After these come the ladder (only when triggered), its confirmation, the final models and the full report.

   Each stage records its output run paths and the inputs it was built from in `runs/full-run/state.json`. A stage is skipped while its runs are complete and its inputs are unchanged. When a stage is re-run, every stage that depends on it is re-run as well.

2. **Earlier runs are reused only when their provenance matches** (`experiments/provenance.py`). With `--adopt <manifest>`, a completed run is reused only if its saved configuration equals the current preset after defaults are filled in (protocol allow-lists are ignored), and if it was made from the current cache. Derived runs (fusion, A5, maps, importance) must also name the current upstream runs. Anything else is re-run. Externally executed ladder runs follow the same rule.

3. **No silent parallel experiments.** `full-run` refuses to start while an incomplete run directory was written to in the last 15 minutes, unless `--force` is given.

4. **One browsable export.** Every figure and table goes into a new folder `outputs/<YYYYmmdd-HHMMSS>_<name>/` (`evaluation/export.py`, `evaluation/figures.py`). Each export has a `README.md` index and headline table, and `outputs/` is git-ignored. Figures are drawn only from saved run files, so `export` and `plots` can redraw them at any time without retraining.

5. **The report has one source.** The full report is written as an immutable run directory, `runs/full-report-<tag>/`, and copied into each export. Only once M10 is complete is its final version (tables, notes and report figures) copied to `documentation/results/` and committed.

6. **An interactive menu sits over the same commands** (`menu.py`). `python -m data_in_beef` without a command, in a terminal, opens an arrow-key menu.
   - It is built on the standard library only: `msvcrt` on Windows, `termios` elsewhere.
   - Each choice becomes an ordinary command line, which is printed and then run through `cli.main`. The menu therefore adds no behaviour that the typed commands lack.
   - The dispatcher is passed in, so `menu` never imports `cli`.

## Consequences

- One command reproduces every result, and an interrupted run resumes where it stopped. `status` shows what would run and why.
- Runs that ADR-0012 superseded are detected and re-run automatically. The same will hold for any future preset change.
- `outputs/` can be deleted at any time and recreated with `export`.
- The layering graph gains the edges `cli → menu → experiments` ([06 §4](../06-software-architecture.md#4-dependency-rules)).
- No runtime dependency is added.
- The menu cannot be tested with a real keyboard in CI. Its widgets and flows are tested with scripted key presses, and its numbered fallback runs end to end.

## Alternatives considered

- **A workflow engine (Make, Snakemake, DVC).** Rejected. It would add a dependency and duplicate the provenance checks that run directories already support. File timestamps also cannot tell a changed preset from an unchanged one.
- **Reuse by run name or date.** Rejected. That is how the superseded microNIR runs would have slipped into the report.
- **Writing every report to `documentation/results/`.** Rejected. Provisional numbers would enter the committed specification and change with every re-run.
- **A menu library (`questionary`, `rich`, `textual`).** Rejected. It would be a new runtime dependency for a thin layer, and none is needed for arrow keys and tick boxes.
