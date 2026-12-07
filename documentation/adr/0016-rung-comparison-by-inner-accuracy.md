# ADR-0016 — Ladder rungs are compared by inner-validation balanced accuracy

- Status: Accepted. Amends decision 1 of [ADR-0014](0014-ladder-revision-and-calibrated-stacking.md) (how "better" is judged).
- Date: 2026-12-07

## Context

ADR-0014 lets each rung extend the best configuration so far. "Best" meant the lowest inner-validation T1 log-loss. The first ladder under that rule (2026-12-07, [known issue 16](../known-issues.md)) chose R2 for HSI even though R2 is clearly worse:

| HSI, P1 | Inner validation: accuracy | Inner validation: log-loss | Outer test: accuracy |
|---|---:|---:|---:|
| R1 (single pixels) | 0.850 | 0.705 | 0.853 |
| R2 (4-pixel means) | 0.707 | **0.673** | 0.699 |

- **Validation and test agree on accuracy.** The validation patties did show that R2 is worse.
- **Log-loss disagreed because PSNet's patty probabilities are uncalibrated.** They are the mean of 1,000–2,300 pixel probabilities, so they are too cautious: the mean top probability is 0.54 at 85% accuracy. Binned inference sharpens them to 0.67. That lowers the log-loss even though 15% more patties are wrong.
- This is the same defect ADR-0014 fixed for B1 (PLS-DA) by calibration, now on the PSNet side.
- **Effect:** HSI R3 was built on R2 and reached 79.2% instead of starting from R1's 85.3%. The outcome (exhausted) and R4 were not affected.

## Decision

1. **"Better" means a higher inner-validation T1 balanced accuracy.**
   - It is averaged over the rung's P1 and P2 runs, per fold, and chosen separately per instrument.
   - Log-loss breaks exact ties only (accuracies equal to 9 decimals); after that, the earlier rung wins.
   - No outer-test patty is read, as before.
2. **The rule is versioned in the ladder state.** The ladder-state tag includes `LADDER_RULES = "ADR-0016"`. A ladder recorded under the old rule is therefore not resumed; a new ladder state starts.
3. **Ladder runs with the same identity are reused** (unless a fresh run is requested, [ADR-0017](0017-reuse-or-fresh-runs.md)).
   - A run's identity is its preset, folds, rung, phase and, for R2/R3, the R1 run it replays and whether inference is binned.
   - Under the new rule, only the runs whose setup changes are trained again: HSI R3 (now on unbinned R1) and every R4.
   - Runs listed in `runs/superseded.json` are never reused. Ladder runs of a replaced ladder state that the new state does not use are added to that index.

## Consequences

- A rung that makes more patties wrong can no longer be chosen because its probabilities look more confident.
- Accuracy is a coarser score than log-loss: with about 24 validation patties per fold, small differences are noisy. Averaging over 25 P1 folds and 10 P2 seeds keeps this acceptable, and ties fall back to log-loss.
- **Selection bias of R4 is unchanged.** R4's stacking weight is chosen on the same validation patties that score it, so R4's inner score is slightly optimistic against R1–R3. Its outer-test results stay unbiased.
- Table H keeps every rung, and the report README names this rule.

## Alternatives considered

- **Calibrate PSNet probabilities (temperature) before comparing rungs.** Rejected for now: the temperature would have to be fitted on patties other than those that score it (cross-fitting inside each fold), and that requires new PSNet runs. Accuracy needs no new fit.
- **Keep log-loss and report the problem.** Rejected: the rule would keep choosing configurations that the same validation data shows are worse.
- **Compare on outer-test results.** Rejected: it would leak the test patties into the choice.
