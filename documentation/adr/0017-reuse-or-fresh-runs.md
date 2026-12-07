# ADR-0017 — Every full run asks: reuse earlier results or start fresh

- Status: Accepted. Extends [ADR-0013](0013-end-to-end-pipeline-outputs-and-menu.md) (run reuse) and [ADR-0014](0014-ladder-revision-and-calibrated-stacking.md) decision 6 (R1 reuse).
- Date: 2026-12-07

## Context

`full-run` reuses everything it can: completed stages whose presets and inputs still match, runs offered by `--adopt configs/full_run.yaml`, and completed ladder runs from earlier ladder states. That makes repeated runs cheap, but the choice was implicit. A user who wants an independent, from-scratch reproduction had no way to ask for one, short of deleting `runs/`.

## Decision

1. **`full-run` asks before it starts.**
   - **Reuse earlier results:** only missing or outdated stages and ladder runs are trained (the behaviour so far).
   - **Fresh run:** nothing is reused.
   - The question shows when the earlier state was saved and how many stages each answer would run.
   - `--reuse` or `--fresh` answers it in advance. Without a terminal, one of them is required; the command fails with a clear message instead of guessing.
   - `--dry-run` and `status` never ask: they show the reuse plan, or the fresh plan with `--fresh`.
2. **The menu asks the same question** for "Run the whole project" and "Run selected stages". Reusing also offers the runs listed in `configs/full_run.yaml`, so the former separate question about that file is gone.
3. **What "fresh" means:**
   - **Stages:** every stage (or every stage selected with `--only`) is trained again, even if up to date.
   - **Ladder:** no ladder run is reused from earlier ladder states. The new primary runs give a new ladder state anyway.
   - **Not reused:** `--adopt` cannot be combined with `--fresh`.
   - **Kept:** the verified data cache, which is a hashed copy of the dataset rather than a result.
4. **Nothing is deleted.**
   - The previous `state.json` is copied to `runs/full-run/archive/state-<time>.json`.
   - Completed runs stay in `runs/`. Each one a fresh run replaces is listed in `runs/superseded.json`, so `runs` shows it as `old` and the menu hides it.
5. **An interrupted fresh run resumes with "reuse".** A fresh run starts from an emptied state, so everything recorded afterwards belongs to it. Answering "reuse" next time continues it; answering "fresh" starts over.

## Consequences

- Reusing stays the fast default in practice, but it is an explicit choice every time.
- A fresh run takes many GPU hours: every primary PSNet run, the ablations and the whole ladder. The question says so.
- Scripts must pass `--reuse` or `--fresh`.

## Alternatives considered

- **Reuse silently and offer `--fresh`.** Rejected: the user asked to be asked every time.
- **Fresh by deleting or moving `runs/`.** Rejected: completed runs are immutable evidence, and the superseded index already handles replaced runs.
- **Also rebuild the data cache on "fresh".** Rejected: the cache is verified against the dataset hash on every run. Rebuilding it changes nothing and costs time.
