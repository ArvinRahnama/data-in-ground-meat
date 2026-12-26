# 08 — Implementation plan

Milestones are built in order. Each milestone is merged to `master` only when its **Definition of Done (DoD)** holds and the quality gate of [07 §1](07-coding-standards.md#1-language-and-tooling) passes. Sizes are relative: S < 1 day, M 1–3 days, L > 3 days.

| # | Milestone | Size | Depends on | Produces |
|---|---|---|---|---|
| M0 | Scaffolding | S | — | buildable, testable empty package |
| M1 | Domain and data layer | M | M0 | catalogue, readers, caches, synthetic fixture |
| M2 | Spectra and splits | M | M1 | pre-processing (NumPy + torch), augmentation, P1/P2/P3 |
| M3 | Evaluation core | M | M2 | metrics, statistics, run directories, `evaluate` loop |
| M4 | E0 confound audit | S | M3 | audit report |
| M5 | E1 baselines + E7 control | M | M4 | reference results, gate passed |
| M6 | PSNet (E2) | L | M5 | PSNet results under P1 and P2 |
| M7 | Robustness and ablations (E3, E4) | M | M6 | P3 results, ablation table |
| M7b | Improvement ladder (E9, conditional) | M | M7 | ladder log, confirmation runs |
| M8 | Interpretation (E5) | M | M6 | band importance, chemical maps |
| M9 | microNIR and fusion (E6, E8) | M | M6 | instrument comparison, fused results |
| M10 | Report | S | M7–M9 | `full-run`, `outputs/` exports, menu, `documentation/results/`, targets G1–G8, hypothesis decisions |
| M11 | Level classes (E10, exploratory) | S | M6 | PSNet-19, task T4, loss and validation diagrams |
| M12 | Combined model (E11, exploratory) | S | M5, M11 | `combine`, level distance loss |

## M0 — Scaffolding

**Tasks:**

- `pyproject.toml` with package metadata, dependencies ([07 §1](07-coding-standards.md#1-language-and-tooling)) and ruff / mypy / pytest configuration.
- The `src/data_in_beef/` skeleton of [06 §2](06-software-architecture.md#2-repository-layout), with `__init__.py`, `__main__.py`, `cli.py` (sub-commands stubbed), `errors.py` and `utils/`.
- Add `data/`, `runs/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/` and `.ipynb_checkpoints/` to `.gitignore`.
- There is no hosted CI. The quality gate of [07 §1](07-coding-standards.md#1-language-and-tooling) is run locally before every commit.

**DoD:**

- `pip install -e ".[dev]"` works.
- `python -m data_in_beef --help` lists all sub-commands.
- The gate passes on an empty test suite plus one smoke test.

## M1 — Domain and data layer

**Tasks:**

- `domain.py`: `Protein`, `Compliance`, `Patty`, `parse_code` (control exception), `decide_compliance`, constants.
- `config.py` and `configs/paths.yaml`: the strict YAML loader and the paths configuration, with `DIB_*` environment overrides ([06 §6](06-software-architecture.md#6-configuration)). `catalog` and `cache` need it.
- `data/hsi_files.py`, `data/micronir_files.py`: readers with boundary validation ([02 §3–§8](02-dataset.md)).
- `data/catalog.py`:
  - builds the catalogue from file names and the day folders;
  - cross-checks against `All_mean.mat` (`protein`, `percentage`, `allLabels`) and the microNIR CSV;
  - hashes the catalogue.
- `data/cache.py`: the pixel cache, coordinates, means and microNIR scans, plus a manifest ([06 §10](06-software-architecture.md#10-caches)).
- `data/sources.py`: `HsiPixelSource`, `HsiMeanSource`, `MicroNirSource`.
- `tests/conftest.py`: the synthetic mini-dataset.

**DoD:**

- All domain, reader and catalogue tests of [07 §8](07-coding-standards.md#8-testing) pass, including the `realdata` ones run locally.
- `catalog` and `cache` succeed on the real data.
- The cache has 559,855 pixel rows, and `open_cache()` detects a tampered file.

## M2 — Spectra and splits

**Tasks:**

- `spectra/preprocess.py` (NumPy reference) and `spectra/preprocess_torch.py` (GPU twin).
- `spectra/transformers.py`: SNV, SG derivative and mean-centring transformers for scikit-learn pipelines.
- `spectra/augment.py`: binning, tilt, band shift, noise ([04 §6](04-method-psnet.md#6-training)).
- `splits.py`: P1, P2, P3, the inner validation split, `validate_folds` and JSON I/O.

**DoD:**

- The pre-processing equivalence tests and the split invariant tests I1–I4 ([05 §4](05-evaluation-protocol.md#4-split-protocols)) pass.
- `splits --protocol p3` prints 8 folds, each with all 4 classes in training.

## M3 — Evaluation core

**Tasks:**

- `evaluation/metrics.py`: T0–T3 metric functions on a predictions table.
- `evaluation/statistics.py`: cluster bootstrap, corrected resampled t-test, McNemar exact, Holm, Wilson.
- `utils/runs.py`: run directory, `environment.json`, `DONE` marker.
- `models/base.py`: `PattyModel`, `PattyPredictions.decisions()`.
- `inference.py`: aggregation and decision rules.
- `experiments/evaluate.py`: the single evaluation loop ([06 §5](06-software-architecture.md#5-core-types-and-interfaces)).
- A trivial `MajorityClassModel` used only in tests, to exercise the loop end to end.

**DoD:**

- An end-to-end run on the synthetic fixture produces a complete run directory with the [06 §7](06-software-architecture.md#7-run-directory-and-output-files) structure.
- The metric tests match hand-computed values.

## M4 — E0 confound audit

**Status: completed 2026-12-04.** Run `runs/20261204-140257_audit_e0/` contains
`DONE`, `audit_report.md`, all probe predictions and permutations, reference
drift tables, and three figures. The audit result is recorded in [02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound).
The P3 reporting trigger is met. Validation: Ruff formatting/lint, strict mypy,
and 171 passing default tests (92% overall coverage).

**Tasks:**

- `experiments/audit.py`:
  - white-reference drift per day;
  - the day probe (`250131_01` vs `250205` controls) with 5 × 5 CV and a 1,000-permutation test;
  - PCA score plots for the multi-day cells.
- `configs/audit.yaml`.

**DoD:**

- The audit run directory contains `audit_report.md` with probe accuracy, AUC and p-value, plus the figures.
- The result is copied into [02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound) as a short "Audit result" paragraph.
- The decision rule of [05 §9](05-evaluation-protocol.md#9-pre-registered-hypotheses-and-decision-rules) on reporting P3 alongside P1/P2 is applied from here on.

## M5 — E1 baselines and E7 permutation control

**Status: completed 2026-12-04.** B1+B3, B2+B3 and RH+B3 each have completed
P1 (25 folds), P2 (10 seeds) and P3 (8 days) runs. The seed-0 B1 permutation
control completed P1 repeat 0. Both gates passed; see
[Evaluation §13](05-evaluation-protocol.md#13-m5-baseline-results).
The machine-generated review and ten-run manifest are in
`runs/20261204-200345_baseline-review_m5/`. Validation: Ruff formatting/lint,
strict mypy, and 179 passing default tests (92% overall coverage). M6 is next.

**Tasks:**

- `models/baselines.py`: `PlsDa` (B1), `PcaLda` (B2), `PlsrLevel` (B3), `ReferenceHierarchy` (RH), with inner-CV component selection ([05 §6](05-evaluation-protocol.md#6-baselines-reference-models)).
- `configs/baseline_hsi.yaml`.
- Run P1, P2 and P3, and the E7 permutation control for B1.

**DoD:**

- **Gate:** B1 or B2 T1 accuracy under P2 is ≥ 80 % and near the paper's 85–97 %. Otherwise debug before continuing.
- E7: B1 with permuted labels lands within 25 % ± 7 pp balanced accuracy.
- Results are stored as run directories.

## M6 — PSNet (E2)

**Status: completed 2026-12-05.** The 107,879-parameter network, training-only
standardisation, masked loss, sampling, mixed-precision training, early stopping,
checkpoints and CLI integration are implemented. CPU fitting is reproducible and
the synthetic learning test passes. Final all-patty fitting and checkpoint
prediction are also implemented; final training uses the median best epoch of
a completed P1 run with matching configuration and data.

E7 completed in `runs/20261204-212128_psnet-hsi-permuted_p1/`: 20.0% balanced
accuracy, within the predeclared 18–32% range. Its folds match B1's control, and
all five checkpoints and 240 instance-output files pass the artifact audit.
P1 completed all 25 folds in `runs/20261205-010421_psnet-hsi_p1/`; P2 completed
all ten splits in `runs/20261205-013549_psnet-hsi_p2/`. The review in
`runs/20261205-072000_psnet-review_m6/` validates all 40 P1/P2/E7 checkpoints
and 2,160 instance-output files. Results and limitations are recorded in
[Evaluation §14](05-evaluation-protocol.md#14-m6-psnet-results).

The final model is `runs/20261205-072014_psnet-hsi_final/model.pt`, fitted on
all 240 patties for 45 epochs (the P1 median best epoch). It supplies demonstration
predictions, not a new performance estimate. Measured fitting times and the
observed slowdown are recorded in Architecture §12.

Validation: formatting, lint and strict mypy pass; 259 default tests pass with
92% overall coverage in 26.62 s. The extended synthetic learning test and CUDA
checkpoint test pass separately. **M7 follows:** P3, ablations and sensitivity;
the fixed PSNet configuration is not tuned against the observed test results.

**Tasks:**

- `models/psnet_net.py` (the network of [04 §4](04-method-psnet.md#4-network-architecture)) and `models/psnet.py` (the adapter).
- `training/sampling.py`, `training/losses.py` and `training/trainer.py`, with AMP, early stopping, checkpointing and `training_log.csv`.
- `configs/psnet_hsi.yaml` with the defaults of [04 §11](04-method-psnet.md#11-hyperparameters).
- Measure the time per fold, and update [06 §12](06-software-architecture.md#12-performance-budget) if the budget is wrong.
- Run E7 for PSNet, then P1 and P2.

**DoD:**

- The PSNet tests of [07 §8](07-coding-standards.md#8-testing) pass, including single-batch overfitting.
- E7 for PSNet is at chance level.
- The P1 and P2 run directories are complete, with instance outputs saved.

## M7 — Robustness and ablations (E3, E4)

**Status: in progress. E3, A2, A3, A4, A5 and S1 are complete; the A1 re-run of
[ADR-0012](adr/0012-equal-optimisation-budget.md) is a `full-run` stage.** PSNet P3 completed all eight
saved folds in `runs/20261205-073110_psnet-hsi_p3/`, with 240 predictions and
instance-output files. All checkpoints load with the restricted tensor loader;
fitting provenance and selected epochs pass the artifact audit. The P3 preset
changes only the protocol allowlist of the fixed M6 configuration.

`report --section robustness` now produces per-day support/metrics and pooled
P1-to-P3 gaps for PSNet, B1, B2 and RH. The completed review is
`runs/20261205-074200_robustness_e3/robustness_report.md`; its eight-run manifest
reuses the completed baseline evaluations. PSNet P3 balanced accuracy is 18.33%,
a 66.75 pp drop from P1, versus 40.42–41.25% for the baselines. See
[Evaluation §15](05-evaluation-protocol.md#15-m7-acquisition-day-robustness-e3).

The A5 aggregation ablation is complete in
`runs/20261205-124308_psnet-aggregation_p1/`. All 25 P1 checkpoints were replayed
on their held-out pixels without retraining. The mean-probability replay matches
all 1,200 original predictions exactly. Mean probabilities, majority vote and
mean raw logits each yield 85.08% overall balanced accuracy; their individual
decisions and T2/T3 metrics differ. The default aggregation remains unchanged.
See [Evaluation §16](05-evaluation-protocol.md#16-m7-aggregation-ablation-a5).

Validation after A5: 306 default tests pass, with 93% overall coverage;
formatting, lint and strict typing pass. Tests cover pooled day metrics,
checkpoint provenance, replay equality, absence of retraining and raw-logit
aggregation even when individual softmax probabilities underflow.

A2 completed all 25 P1 folds in `runs/20261205-133207_psnet-hsi_p1/`, with
1,200 predictions and instance-output files. The no-augmentation preset disables
binning and spectral transforms while retaining every other training setting.
All checkpoint tensors are finite and fitted preprocessing statistics match
the reference exactly. The matched report is
`runs/a2-augmentation-review/ablation_report.md`; balanced accuracy is 85.75%
versus 85.08% for the reference. This descriptive difference does not change
the default configuration. See [Evaluation §17](05-evaluation-protocol.md#17-m7-no-augmentation-ablation-a2).

Validation after A2: 325 default tests pass, with 93% overall coverage;
formatting, lint and strict typing pass. The new tests verify the augmentation
switch and reject unmatched configurations, folds, data, seeds and provenance.

A3 is complete: `a3_snv_only.yaml` and `a3_sg1_only.yaml` under
`configs/ablations/` alter only the input channel and protocol allowlist. The
network stem and fitted statistics support one channel; both variants pass
synthetic fitting and checkpoint round-trip tests. The two-channel architecture
and existing checkpoints remain compatible. SNV-only completed in
`runs/20261205-174009_psnet-hsi_p1/`; SG1-only completed in
`runs/20261205-180720_psnet-hsi_p1/`. Both contain all 25 P1 folds and 1,200
predictions/instance files. All 50 checkpoints contain finite tensors, with
retained-channel statistics identical to the reference. The matched report is
`runs/a3-channel-review/ablation_report.md`: balanced accuracy is 83.00% for
SNV-only and 84.25% for SG1-only, versus 85.08% for the primary model. These
descriptive results do not change the default. See
[Evaluation §18](05-evaluation-protocol.md#18-m7-single-channel-ablation-a3).

Validation after the A3 report: 339 default tests pass, with 93% overall
coverage; formatting, lint and strict typing pass. Reporting tests reject
missing variants and changes to non-channel settings or fitting provenance.

A4 is complete: type-only training scores 84.83% P1 balanced accuracy against
85.08% for the multitask model. The level-only oracle-type RMSE is 0.937 against
0.901, so the default stays multitask. S1 is complete on inner validation only.
No setting moved the inner-validation loss by more than about one SD, and the
defaults stay fixed. See [Evaluation §19](05-evaluation-protocol.md#19-m7-remaining-ablations-a1-a4-and-s1-sensitivity).

The first A1 run (33.08%) is superseded. It had about five optimiser steps per
epoch and stopped at epoch 3. [ADR-0012](adr/0012-equal-optimisation-budget.md)
gives every PSNet input the HSI budget, and the corrected A1 runs inside `full-run`.

**Remaining:** the corrected A1 run. Then the ablation table is complete.

**Tasks:**

- Run P3 for PSNet, B1, B2 and RH.
- Ablations A1–A5 as configs under `configs/ablations/`.
- S1 sensitivity, inner loop only.

**DoD:**

- The per-day table and the P1 → P3 gaps are produced by `report`.
- The ablation table is complete.

## M7b — Improvement ladder (E9, only if triggered)

**Status: triggered and in progress.** G1 and H1 are missed on HSI, independent of
the microNIR correction. All four rungs, the confirmation splits and the selected
final bundles are implemented (`experiments/ladder.py`, `models/psnet_ensemble.py`,
`models/psnet_mil.py`, `experiments/complete.py`).

R1 (five-seed ensemble) is complete for HSI P1–P3. It scores 85.25% P1 balanced
accuracy against 85.08% for a single network, so it is no gain.

`full-run` adopts these R1 runs, re-runs microNIR R1 with the corrected preset,
then climbs R2–R4 under the stop rule, runs the confirmation repeats and writes
Table H. See [Evaluation §22](05-evaluation-protocol.md#22-primary-review-and-improvement-ladder-e9).

The first full ladder (2026-12-07) ran all four rungs and missed the targets. [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md) revises the rules: rungs extend the best configuration so far, B1 is calibrated for stacking, G7 is an aim, and an exhausted ladder is reported without confirmation. The next `full-run` re-runs R2–R4 under these rules and reuses the R1 runs. See [known issues](known-issues.md).

**Trigger:** after M7, `report` shows a missed target among G1–G8 ([05 §11](05-evaluation-protocol.md#11-targets-against-the-published-results)), or H1 fails. Otherwise skip this milestone and record "not triggered" in the report.

**Tasks:**

- Implement the rungs as specified in [04 §15](04-method-psnet.md#15-improvement-ladder-rungs), in order:
  - R1: `training.ensemble_members`;
  - R2: `inference.binned_tta`;
  - R3: `models/psnet_mil.py`;
  - R4: `fuse --weights inner` with a B1/B3 run.
- Follow the rules of [05 §12](05-evaluation-protocol.md#12-improvement-ladder):
  - climb one rung at a time;
  - stop at the first rung that meets all targets;
  - log every rung in Table H.
- Run the confirmation evaluation of the selected configuration: P1 repeats 5–9 and P2 seeds 10–19.

**DoD:**

- Table H lists every rung run, with its results.
- Headline numbers come from the confirmation runs.
- No choice inside any rung used outer test patties. A test checks that R4 weights are computed from `predictions_val.csv` only.

## M8 — Interpretation (E5)

**Status: completed 2026-12-05 (optional E5b not run).**

- **Maps:** `runs/20261205-223917_chemical-maps_e5/` holds out-of-fold maps of all 240 patties and 19 per-cell contact sheets. Their fold provenance is checked by a test.
- **Band importance:** PSNet and B1 occlusion curves, with the reference bands marked, are in `runs/20261205-224328_importance-psnet_e5/` and `runs/20261205-224108_importance-b1_e5/`.

See [Evaluation §20](05-evaluation-protocol.md#20-m8-interpretation-e5).

**Tasks:**

- `interpretation/band_importance.py`, with occlusion for PSNet and B1.
- `interpretation/maps.py`, with out-of-fold maps for all 240 patties and per-cell contact sheets.
- Optional E5b: retrain on the top-10 windows.

**DoD:**

- The band-importance figure marks the reference bands.
- Every map is produced by a model that did not train on that patty. A test checks the fold provenance stored in the map metadata.

## M9 — microNIR and fusion (E6, E8)

**Status: in progress.**

- **Complete:** the microNIR baselines (5-scan means and individual scans, P1–P3), B1 fusion with equal and inner weights, and `fuse`.
- **Superseded:** the first microNIR PSNet runs ([ADR-0012](adr/0012-equal-optimisation-budget.md)).
- **Corrected:** the scan model scores 96.42% (P1), 97.08% (P2) and 34.17% (P3). It is complete.
- **Pending `full-run` stages:** the corrected mean model, PSNet fusion and H5.

See [Evaluation §21](05-evaluation-protocol.md#21-m9-micronir-and-fusion-e6-e8).

**Tasks:**

- `configs/psnet_micronir.yaml` and `configs/baseline_micronir.yaml`.
- Run P1, P2 and P3 for PSNet and the baselines, on averaged spectra and on scans.
- `experiments/fuse.py` and the `fuse` command ([04 §14](04-method-psnet.md#14-instrument-fusion)):
  - fuse PSNet-HSI with PSNet-mNIR, and B1-HSI with B1-mNIR;
  - use equal weights (primary) and inner-tuned weights (variant);
  - cover P1, P2 and P3.
- Test H5.

**DoD:**

- The instrument-comparison and fusion tables are produced by `report`.
- `fuse` refuses two runs whose `splits.json` hashes differ (unit test).

## M10 — Report

**Status: implemented; the final run is in progress.**
[ADR-0013](adr/0013-end-to-end-pipeline-outputs-and-menu.md) covers the following:

- **`report --manifest`:** writes tables A–H, H1–H5 and G1–G8 with the required figures.
- **`full-run`:** runs every stage end to end and can be resumed. It reuses earlier runs only when their provenance matches, and exports every figure and table to `outputs/`.
- **Other commands:** `status`, `export`, `plots`, `runs` and `doctor`.
- **Interactive menu:** `python -m data_in_beef`.

**Remaining:** finish `full-run`, then copy its final report to `documentation/results/` and record the decisions.

**Tasks:**

- `full-run` (or `report --manifest`) over all final runs → `runs/full-report-<tag>/`, exported to `outputs/`. When it is final, it is copied to `documentation/results/`, containing:
  - the tables A–H of [05 §10](05-evaluation-protocol.md#10-reporting);
  - the required figures;
  - the H1–H5 decisions;
  - the target table G1–G8, with every claim worded per the claim rules of [05 §11](05-evaluation-protocol.md#11-targets-against-the-published-results);
  - the mandatory caveat.

**DoD:**

- Every number in `documentation/results/` can be regenerated by one `report --manifest` command from the listed run directories, or by `full-run`.
- The recommendation follows the decision rules of [05 §9](05-evaluation-protocol.md#9-pre-registered-hypotheses-and-decision-rules).

## M11 — Level classes (E10)

**Status: complete (2026-12-22).** Results: [05 §23](05-evaluation-protocol.md#23-level-classes-with-psnet-19-e10).

[ADR-0018](adr/0018-level-classes-psnet19.md) adds PSNet-19, which names the protein type and the exact level (19 classes).

**Tasks:**

- `training.level_output: classes`, the 3 × 6 level head, its loss and the patty decision ([04 §16](04-method-psnet.md#16-level-class-variant-psnet-19)).
- Task T4 for every model ([05 §5](05-evaluation-protocol.md#5-metrics)).
- Loss parts and validation accuracies in `training_log.csv`; `loss.png`, `validation.png`, `loss_per_fit.png`, `confusion_cells.png` and `confusion_levels.png` in `plots` and `export`.
- Runs: P1, the E7 control on P1 repeat 0, P2 and P3.

**DoD:**

- The primary preset still reproduces its saved run exactly.
- The permutation control stays at chance for the type (18–32 %) and for T4.
- The results are recorded in [05 §23](05-evaluation-protocol.md#23-level-classes-with-psnet-19-e10), next to P3 and the caveat.

## M12 — Combined model (E11)

**Status: complete (2026-12-23).** Results: [05 §24](05-evaluation-protocol.md#24-combined-model-e11). [ADR-0019](adr/0019-combined-type-and-level-models.md) and [ADR-0020](adr/0020-level-steered-by-b3.md) fix the rules.

- `combine`: type of one run, level classes of another, optional steering by the regressed level.
- `training.level_distance_weight`: the level distance loss (no gain, kept as an option, default 0).
- **In the full run:** PSNet-19, the combined model and their permutation controls are default stages of `full-run` since 2026-12-26 ([ADR-0021](adr/0021-combined-model-in-the-full-run.md)). `--no-combined`, or "No" in the menu, leaves them out.
