# ADR-0021 — The combined model is part of every full run by default

- Status: Accepted. Extends [ADR-0013](0013-end-to-end-pipeline-outputs-and-menu.md) (pipeline); replaces the last consequence of [ADR-0018](0018-level-classes-psnet19.md) (PSNet-19 outside `full-run`).
- Date: 2026-12-26

## Context

- The combined model (B1 names the protein, PSNet-19 the level, B3 steers it; [ADR-0019](0019-combined-type-and-level-models.md), [ADR-0020](0020-level-steered-by-b3.md)) gives the best exact-level results within the measured days. It had to be run by hand with `evaluate` and `combine`, so a full run neither made nor reported it.
- `full-run` is the one command that reproduces every result ([ADR-0013](0013-end-to-end-pipeline-outputs-and-menu.md)). A result outside it can go stale unnoticed.
- The full report recomputes every metric and rejects a run whose saved metrics differ. The T4 metrics of ADR-0018 are newer than the primary runs of 2026-12-07, so their files lack them and the report would have refused every one of those runs.

## Decision

1. **Eight new stages, on by default:** `psnet19_hsi-p1`, `-p2`, `-p3`, `control-psnet19`, `combined_hsi-p1`, `-p2`, `-p3` and `control-combined`.
2. **They can be left out.** The menu asks before a full run, with "Yes" preselected. On the command line, `--no-combined` leaves them out. Results that already exist stay recorded, but a run without the combined model does not report them.
3. **The rules of ADR-0019 and ADR-0020 are unchanged.** The level network is PSNet-19 with μ = 0, the value chosen in ADR-0019; μ = 1 and 4 are not trained again. P1 chooses the steering width on inner validation, and P2, P3 and the control read that width from the P1 run.
4. **The primary PSNet stays primary.** The combined model does not enter H1–H5, the targets G1–G8, the ladder or the recommendation. The report lists it as exploratory, with a new table I that compares exact levels (T4) for PSNet, B1+B3, PSNet-19 and the combined model.
5. **Its controls are required.** A report with the combined model needs the E7 controls of PSNet-19 and of the combined model, and both must pass the chance gate (18–32 %).
6. **Older runs stay reportable.** The report accepts a saved run without T4 metrics and uses the recomputed values. Any other missing or different metric is still an error.

## Consequences

- A full run takes about 40 GPU minutes longer when PSNet-19 has to be trained. Combining takes about a minute.
- The ladder tag hashes all primary runs, so including the combined model starts a new ladder state and a new report. Completed R1–R3 runs are reused; stacking, the attention maps and the final models are made again. Without the combined model, the tag is the same as before.
- No final all-patty version of the combined model is made. `predict` still uses the PSNet final models.

## Alternatives considered

- **Make the combined model the primary model.** Rejected: it was designed after the test results of its parts were known, and the hypotheses are pre-registered for PSNet.
- **Off by default, with a `--combined` option.** Rejected: the user asked for it in every full run, and an optional result is easily forgotten.
- **Leave it out of the ladder tag.** Rejected: the report is immutable and named by the tag, so a report with the combined model needs its own tag.
