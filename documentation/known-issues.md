# Known issues

**Status, 2026-12-07:** issues 2–5, 10–14, 16 and 17 are fixed ([ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md), [ADR-0015](adr/0015-parallel-folds-and-process-runtime.md), [ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md), [ADR-0017](adr/0017-reuse-or-fresh-runs.md)). Issue 1's root cause is found; issues 6–9 are findings to report; issue 15 waits for the ladder re-run under ADR-0016.

Findings from the first complete `full-run` with the corrected presets of [ADR-0012](adr/0012-equal-optimisation-budget.md). The run was started on 2026-12-06 at 13:28 and stopped by hand on 2026-12-07 at 08:12, during the ladder confirmation. Each issue lists its evidence, its impact and a proposed fix.

Fixes that change the pre-registered method or evaluation need a new ADR before any code changes.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## State of the stopped run

| Part | State |
|---|---|
| Primary stages: microNIR PSNet (scans and means), PSNet fusion, A1, the E3/A2/A3 reviews | **complete**; all other stages were adopted from earlier runs. These stages took 3.1 h. |
| Ladder R1–R4 on the original folds (HSI and microNIR, P1–P3) | **complete**: no rung met all targets, and R4 was selected as "exhausted" |
| Confirmation baselines (P1 repeats 5–9, P2 seeds 10–19) | **complete** |
| Confirmation R1, HSI P1 (`runs/20261207-032208_ladder-r1-hsi_pixels-confirmation_p1/`) | **complete**: 84.92% P1 balanced accuracy, matching the original 85.25% |
| Confirmation R1, HSI P2 (`runs/20261207-065301_ladder-r1-hsi_pixels-confirmation_p2/`) | **interrupted**: no `DONE` marker, 14 model files; it can be deleted |
| Rest of the confirmation, final models, full report, export | **not run** |

- **Progress records:** they are in `runs/full-run/state.json` and `runs/full-run/ladder-cb8b13cd9268/`.
- **If `full-run` is started again:** it resumes the confirmation (microNIR R1 next). **Decide issue 4 first.**
- **To export the finished primary results:** use `python -m data_in_beef export`, or `full-run --no-ladder`, which ends without a report.

## Results of this run

| Model | P1 T1 balanced accuracy | P2 T1 accuracy | P3 T1 balanced accuracy |
|---|---:|---:|---:|
| B1 (PLS-DA), HSI | 98.00% | 98.06% | 40.42% |
| PSNet, HSI | 85.08% | 84.58% | 18.33% |
| PSNet, microNIR scans (corrected) | 96.42% | 97.08% | 34.17% |
| PSNet, microNIR means (corrected) | 91.42% | 92.64% | 37.50% |
| B2 (PCA-LDA), microNIR means | 99.67% | 99.17% | 35.83% |
| PSNet fusion, equal weights | 97.67% | 98.19% | 32.50% |
| B1 fusion, equal weights | 98.25% | 98.61% | 49.58% |
| A1, PSNet on patty means (corrected) | 49.67% | — | — |

| Ladder rung | HSI P1 | HSI P2 | microNIR P1 | microNIR P2 |
|---|---:|---:|---:|---:|
| R1, five-seed ensemble | 85.25% | 85.56% | 97.50% | 98.19% |
| R2, + binned test-time inference | 69.92% | 71.81% | 98.17% | 98.19% |
| R3, + attention member | 79.17% | 80.14% | 97.83% | 98.47% |
| R4, + stacking with B1 | 84.00% | 84.17% | 98.25% | 98.61% |

- **Hypotheses**, previewed with the project's functions and 300 bootstrap draws:
  - H1, H2 and H3 are not supported; H4 is supported.
  - H5 (fusion beats the better single PSNet) gains +1.25 pp, with raw p = 0.064 and Holm p = 0.32, so it is not supported.
- **Targets (P2):**
  - Met: G8 on both instruments; G4 for PP and CP; G6 for CP; G5 for PP.
  - Missed: G1, G2, G3, G5 for SP and CP, G6 for PP and SP, and G7.
  - R4 on microNIR reaches 98.61% and would meet G2.
- **Recommendation**, unchanged: B1 (PLS-DA) for protein typing; PSNet maps are exploratory.

---

## A. Improvement ladder

### 1. R2 (binned test-time inference) degrades HSI PSNet — root cause found; reported

**Evidence:**

- R2 lowers HSI P1 balanced accuracy from 85.25% (R1) to 69.92%, and control specificity from 0.96 to 0.52. On microNIR it is harmless (97.50% → 98.17%).
- A direct test on one checkpoint shows the cause. It used member 1 of `runs/20261206-033713_ladder-r1-hsi_pixels_p1/models/r0_f0/` on the 48 test patties of that fold. Predicting on means of *b* random pixels gives:

  | Pixels per mean | 1 | 2 | 4 | 8 |
  |---|---:|---:|---:|---:|
  | T1 accuracy | 91.7% | 83.3% | 70.8% | 58.3% |
  | Control specificity | 1.00 | 0.75 | 0.50 | 0.50 |

- The R2 code (`models/psnet_ensemble.binned_prediction`) is correct: it averages groups of 4 pixels within one patty, as specified in [04 §15](04-method-psnet.md#15-improvement-ladder-rungs).

**Impact:** the network trained on 2- and 4-pixel means half of the time, yet its decisions are not invariant to spatial averaging. It appears to use pixel-scale noise or texture, not only chemistry. That is consistent with the acquisition-day confound.

**Proposed fix:** R2 stays reported as a pre-declared negative result. Then:

- Find out why the network fails on averaged spectra. Candidate causes:
  - the Gaussian noise augmentation (σ = 0.002), applied after binning;
  - standardisation statistics taken from single pixels only;
  - noise amplified by the SG1 derivative.
- Measure accuracy against bin size per acquisition day.
- Consider a pixel-noise-invariance check as a standard diagnostic.

**Diagnostic, 2026-12-07.** Member 1 of the five P1 repeat-0 folds, scored on single pixels and on 4-pixel means:

| Held-out day | Classes | Single pixels | 4-pixel means | Most common prediction on means | Pixel noise (SNV residual SD) |
|---|---|---:|---:|---|---:|
| 250122 | PP | 0.66 | 0.41 | SP | 0.0519 |
| 250124 | PP | 0.94 | 0.81 | PP | 0.0457 |
| 250128 | SP | 0.85 | 0.97 | SP | 0.0474 |
| 250130 | SP+CP | 0.76 | 0.90 | SP | 0.0464 |
| 250131_01 | C | 0.97 | **0.07** | SP | 0.0471 |
| 250131_02 | CP | 1.00 | 0.97 | CP | 0.0466 |
| 250204 | C+CP | 0.73 | 0.53 | CP | 0.0477 |
| 250205 | C | 1.00 | 1.00 | C | 0.0428 |

Averaging pushes predictions towards **soybean (SP)**. The controls of day 250131_01 fall from 97% to 7%, and the soybean days improve.

Day-level pixel noise does not explain this: 250205, the least noisy day, is unaffected. The network therefore maps smoothed spectra onto a day-and-class signature instead of staying neutral. That is more evidence for the acquisition-day confound.

**Root cause, 2026-12-07.** The training noise augmentation, the first candidate above. Training draws single pixels or 2–4-pixel means, then adds Gaussian noise (σ = 0.002, p = 1) to *every* spectrum (`spectra/augment.augment_batch`). The network therefore never sees spectra as clean as R2's 4-pixel means, and it maps unusually clean spectra to soybean.

The same five checkpoints, scored on outer-test patties (diagnostic scripts, not part of the package):

| Input at test time | High-frequency noise (SD) | T1 accuracy | Non-SP patties predicted SP |
|---|---:|---:|---:|
| Single pixels (R1) | 0.0033 | 0.862 | 8.9% |
| Random 4-pixel means (R2) | 0.0017 | 0.708 | 34.4% |
| 4 neighbouring pixels (less mixing) | 0.0019 | 0.750 | 25.6% |
| Single pixels smoothed along bands (no mixing) | 0.0006 | **0.604** | 40.0% |
| Random 4-pixel means + the removed noise added back | ≈ 0.0033 | **0.854** | 10.6% |
| Random 4-pixel means + training noise (σ = 0.002) | — | **0.871** | — |

- **Mixing pixels is not the cause.** Mixing with the noise restored scores as well as single pixels.
- **Less noise is the cause.** Smoothing single pixels, which mixes nothing, hurts most.
- **Noise matched to training repairs it.** Binned means with the training noise score 0.871, slightly above single pixels.

**Resolution:** R2 stays a reported rung, as specified. [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md) and [ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md) keep later rungs from building on it. A repaired R2 (training without noise on binned instances, or adding the training noise at inference) would be a new, post-hoc rung. It is left as future work rather than added to the pre-registered ladder. The finding itself belongs in the report: PSNet's HSI decisions depend on the noise level of the input, which a day-dependent noise level could also exploit.

### 2. The cumulative ladder carries a harmful rung into every later rung — fixed (ADR-0014)

**Evidence:** rungs are cumulative by specification ([05 §12](05-evaluation-protocol.md#12-improvement-ladder)): R2 includes R1, and so on. R3 keeps R2's binned inference for members 2–5, and R4 stacks R3. Both stay below R1 on HSI (79.17% and 84.00% against 85.25%).

**Impact:** one harmful rung invalidates every later rung, so the ladder can end worse than where it started.

**Proposed fix (ADR):** build each rung on the best previous configuration, judged by **inner validation**, or evaluate the rungs independently against R1. Keep the order and the "no outer-test choice" rule.

**Fix:** [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md).

- R3 extends the better of R1 and R2, and R4 the best of R1–R3, by inner-validation log-loss averaged over P1 and P2, separately per instrument.
- Each step records its `setup` and `best_after`.
- `experiments/complete.py` and `experiments/ladder.py` (the `binned` flag) implement it; `tests/unit/test_complete.py` covers it.

### 3. R4 and the inner-weight fusions choose weights by a biased, calibration-sensitive score — fixed (ADR-0014), residual bias reported

**Evidence:**

- R4 chose the largest PSNet weight (0.75) in **85 of 86** folds. HSI P3 has one fold at 0.50.
- This happened even though B1 is far more accurate.
- Inner-validation scores, P1:

  | Model | Inner-validation accuracy | Log-loss | Mean top probability |
  |---|---:|---:|---:|
  | B1, HSI | 97.8% | 0.854 | 0.43 |
  | PSNet, HSI | 84.8% | 0.703 | 0.54 |
  | R3, HSI | 78.5% | 0.519 | 0.69 |

**Impact:** two effects combine.

- B1's PLS-DA scores are almost flat pseudo-probabilities, so log-loss punishes an accurate model.
- PSNet's `predictions_val.csv` comes from the same patties that chose its early-stopping epoch (and R3's), so its validation scores are optimistic.

Log-loss therefore picks the worse model. The same weighting is used by `fuse --weights inner`: `fusion_psnet_inner` and `fusion_b1_inner` are no better than equal weights.

**Proposed fix (ADR):**

- Calibrate B1 probabilities on inner-training folds, by temperature scaling or Platt scaling.
- Give PSNet honest validation predictions: separate early-stopping and weighting patties, or cross-fit them.
- Extend the weight grid to {0, 0.25, 0.5, 0.75, 1}, or select by Brier score or balanced accuracy.

**Fix:** [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md).

- B1 probabilities are temperature-calibrated on inner-CV out-of-fold scores (`BaselineConfig.calibration: temperature`, `models/chemometrics.fit_temperature`). Decisions are unchanged.
- On a real HSI fold, B1's validation log-loss falls from 0.851 to 0.015, at identical accuracy.
- The grid is {0, 0.25, 0.5, 0.75, 1}, with ties going to 0.5.

**Remaining:** PSNet's validation predictions are still the early-stopping patties, so they stay slightly optimistic. Removing that would mean retraining every PSNet run.

### 4. An exhausted ladder still triggers a full confirmation — fixed (ADR-0014)

**Evidence:**

- No rung met all targets, so `experiments/complete.py` selects R4 as the "exhausted" rung.
- It then re-runs the whole chain R1→R4 on fresh repeats: P1 repeats 5–9 and P2 seeds 10–19, for both instruments. R1 alone trains 5 networks per fold, so the confirmation of R1 alone means 350 network fits. Only 125 of them were done when the run was stopped.
- The specification ([05 §12](05-evaluation-protocol.md#12-improvement-ladder)) defines confirmation for a *selected* configuration. It does not say what to select when every rung fails.

**Impact:** many GPU hours spent confirming a configuration that is worse than the starting model (issues 1–3). It would also become the headline PSNet result (`A_confirmation_headline`).

**Proposed fix (ADR):** when no rung meets all targets, record "ladder exhausted". Report every rung in Table H and keep the original primary results as the headline, with no confirmation.

**Fix:** [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md).

- The outcome is recorded as `exhausted` or `met`. An exhausted ladder selects and confirms nothing, and fits no selected bundle.
- `write_full_report` validates the outcome against a recomputed trigger.
- R1 runs with a matching preset and matching folds are reused from any earlier ladder state, so the next run does not retrain R1.

As an alternative: select the best rung by inner-validation score and confirm only that rung. Then implement it in `complete.run_remaining` and `evaluation.reporting.write_full_report`, which currently requires the confirmation runs.

### 5. Ladder targets that cannot be met by realistic gains — fixed (ADR-0014)

**Evidence:**

- The trigger treats **G7** ("aim RPD ≥ 3", described as a new result in [05 §11](05-evaluation-protocol.md#11-targets-against-the-published-results)) as a hard target. PSNet RPD is 1.47 on HSI and 2.44 on microNIR.
- G1 asks PSNet on HSI to go from about 85% to 97.4%.
- G5 and G6 allow at most one error per protein.

**Impact:** the stop rule could never fire, so all four rungs and the confirmation were certain to run.

**Proposed fix (ADR):** remove G7 (and the "aim ≥ 0.95" part of G8) from the trigger, and keep them as reported aims. State in the plan that the ladder is expected to be exhausted when the starting gap is larger than any rung can close.

**Fix:** [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md). Table G gains a `role` column (`target` or `aim`). G7 is an aim and never triggers a rung. G8's target stays the H4 threshold, 0.80.

## B. Scientific findings (to report, not bugs)

### 6. The acquisition-day confound dominates every model — known, reported

Under P3, every model falls to 16–50% balanced accuracy, and control specificity falls to 3–28% for most models. Random-split accuracies cannot be read as protein detection. B1 fusion is the most robust result, at 49.58%.

Next steps would need more acquisition days or day-robust methods. Examples: white-reference-based per-day correction, domain adaptation, and treating P3 as the primary estimate.

### 7. PSNet does not beat the reference models on either instrument — reported

PSNet is 12.9 pp below B1 on HSI (H1 fails), and about 3 pp below B2/RH on microNIR. Fusion improves PSNet from 96.42% to 97.67% on P1, but not significantly (H5).

### 8. Inclusion level is predicted weakly — reported

Only B1 fusion reaches RPD ≥ 3 (3.41 on P2). PSNet scores 1.47 on HSI and 2.44 on microNIR.

### 9. A1 confirms that pixel-level training helps PSNet — reported

On P1, pixel training scores 85.08% and patty-mean training 49.67%, both under the same day confound.

## C. Running the pipeline

### 10. `full-run` runs at half its possible speed, or slower — fixed (ADR-0015)

**Evidence:**

- R1 on HSI P1 ran at **1.17 s per epoch** in a process started with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and Windows power throttling switched off.
- The identical work inside `full-run` ran at **2.07 s per epoch**, and later at **7.9 s per epoch**.
- `full-run` used about 7 CPU cores (76 threads) while the GPU idled at 0–9%. Nothing else was using the CPU, and Windows had applied its default power policy (no explicit throttling setting).
- Whether thread oversubscription or power throttling dominates is not yet proven.

**Proposed fix:** at the start of `full-run` (and `evaluate`):

- limit native threads, either through the `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` defaults or with `torch.set_num_threads`;
- on Windows, opt the process out of power throttling (`SetProcessInformation`, `ProcessPowerThrottling`).

Then benchmark one fold with and without each change.

**Fix:** [ADR-0015](adr/0015-parallel-folds-and-process-runtime.md). Long commands limit native threads and opt out of power throttling. Folds run in parallel worker processes (`--workers N|auto`) with identical results, as a test checks.

**Benchmark (HSI PSNet, foreground):**

- One process: 1.18 s per epoch.
- Parallel workers: total throughput 1.18× with 4 workers and 1.27× with 6, then flat. The GPU is the limit: 531 kernels per step, and Windows time-slices the GPU between processes.
- Native threads (1–20) and fp32 (10.1 against 7.7 ms per step) do not help.

The large losses in the first run came from background throttling and sleep, which are now prevented.

### 11. The laptop slept during the run — fixed (ADR-0015)

**Evidence:** Windows logged sleep from 18:06 to 19:34 on 2026-12-06 (Kernel-Power 42 and Power-Troubleshooter 1). That is 88 minutes without progress, inside R1 microNIR P1.

**Proposed fix:** keep the system awake while `full-run` works, using `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` on Windows, and release it at the end. The README should mention `powercfg /change standby-timeout-ac 0` as a manual alternative.

**Fix:** [ADR-0015](adr/0015-parallel-folds-and-process-runtime.md). `utils.runtime.keep_awake` wraps every long command (`full-run`, `evaluate`, `sensitivity`, `train-final`, `audit`, `menu`).

### 12. Replay-only rungs duplicate every model file — fixed (ADR-0015)

**Evidence:**

- `runs/` holds 2.2 GB.
- Every ladder run stores a full copy of five members per fold, about 130 MB each. That includes R2, which only replays R1's checkpoints, and R3, which changes only member 1.

**Proposed fix:** let replay rungs store references to the source checkpoints, with hashes, instead of copies.

**Fix:** [ADR-0015](adr/0015-parallel-folds-and-process-runtime.md). `PSNetEnsemble.save` stores unchanged members as the source path plus its SHA-256, and `load` verifies the hash. A replayed fold now takes 0.7 MB instead of about 26 MB.

## D. Housekeeping

### 13. "T2 RMSE nan" in P3 logs — fixed

**Evidence:** 14 log lines across the P3 runs. They are the held-out days that contain only control patties, so there is no inclusion level to score.

**Proposed fix:** log "T2 n/a (no protein patties in this fold)" instead of `nan`.

**Fix:** `experiments/evaluate.py` now logs `T2 RMSE n/a (no protein patties in this fold)`.

### 14. Superseded results are still next to current ones — fixed

**Evidence:**

- `runs/` still holds the superseded runs: microNIR PSNet, PSNet fusion and A1 from before ADR-0012, plus `runs/20261206-primary-results-review/`.
- The export `outputs/20261206-061514_before-adr0012-fix/` is still there.
- `full-run` never adopts these runs, but people browsing the folders can still pick them up by mistake.

**Proposed fix:** move superseded runs to `runs/superseded/`, or list them in a `SUPERSEDED.md`, and delete the old export once a new one exists.

**Fix:** completed runs stay immutable, so `runs/superseded.json` indexes superseded runs with the reason and the replacing run.

- **When a run is added:** the pipeline records every run it replaces. It also re-runs any completed stage whose preset has changed, not only stages offered through `--adopt`.
- **Where it shows:** `runs` marks indexed runs as `old`, and the menu hides them.
- **Already recorded:** the 33 known superseded runs: microNIR PSNet, PSNet fusion and A1 from before ADR-0012, the primary review, the interrupted confirmation, and R2–R4 of the first ladder.
- **Adopt manifest:** `configs/full_run.yaml` now lists the corrected runs.

The old export `outputs/20261206-061514_before-adr0012-fix/` (and its `.rar`) is left for you to delete.

### 15. Evaluation §21–§22 are behind this run — waiting for the next full run

**Evidence:** the evaluation protocol still lists the microNIR means model, PSNet fusion, H5 and A1 as pending, and does not mention R2–R4.

**Proposed fix:** update [05 §19–§22](05-evaluation-protocol.md#19-m7-remaining-ablations-a1-a4-and-s1-sensitivity) with the tables above. Do it once issue 4 is decided, so the headline rule is settled.

## D. Second full run (2026-12-07, 13:20–14:57)

The first run after ADR-0014/0015 took 1 h 37 min, with no errors and 6 parallel workers. The ladder was exhausted, and R4 equalled B1. The PSNet weight was 0 in 23 of 25 HSI P1 folds and in all 8 P3 folds.

### 16. The best-so-far rule chose the harmful R2 for HSI — fixed (ADR-0016)

**Evidence:** ADR-0014 compared rungs by inner-validation log-loss. For HSI it chose R2 (log-loss 0.660 against R1's 0.700), although R2's validation accuracy is 0.71 against 0.85. The test patties agree: 69.9% against 85.3%.

- PSNet's patty probabilities are too cautious: the mean top probability is 0.54 at 85% accuracy.
- Binned inference sharpens them to 0.67, which lowers log-loss while more patties are wrong.

**Impact:** HSI R3 extended R2 and reached 79.2%. The outcome (exhausted) and R4 (= B1) did not change.

**Fix:** [ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md).

- Rungs are compared by inner-validation balanced accuracy; log-loss only breaks exact ties.
- The rule is part of the ladder-state tag, so the old ladder state is not resumed.
- Ladder runs with the same preset, folds, rung, R1 reference and binning are reused. Only HSI R3 and the R4 runs are trained again.

### 17. Smaller findings of the second run — fixed

- **Report README.** Its "Final fitted models" section described selected bundles and confirmation-fold weights, which an exhausted ladder does not have. It now describes the primary final models and how to load them.
- **Export README.** It listed a `figures/confirmation/` folder that only exists after a confirmation. Ladder and confirmation figures are now counted separately, and the confirmation row appears only when there is one.
- **H1 inside the ladder record.** With R4 equal to B1, every fold difference is exactly 0, so the corrected t statistic is −∞ and its two-sided p is 0. This is the intended limit of `corrected_resampled_ttest` for zero variance, and the decision ("not supported") is right. It appears only in the ladder manifest, never in the report, so it is documented rather than changed.
- **Reuse was implicit.** `full-run` now asks every time whether to reuse earlier results or start fresh ([ADR-0017](adr/0017-reuse-or-fresh-runs.md)).
