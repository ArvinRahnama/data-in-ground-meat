# ADR-0014 — Ladder revision: best-so-far rungs, calibrated stacking, aims and the exhausted ladder

- Status: Accepted. Supersedes parts of [ADR-0007](0007-pre-declared-improvement-ladder.md) and [ADR-0011](0011-remaining-experiment-details.md) (cumulative R3/R4), [05 §12](../05-evaluation-protocol.md#12-improvement-ladder) (selection and confirmation of an exhausted ladder) and [04 §15](../04-method-psnet.md#15-improvement-ladder-rungs) (R3 base and the R4 weight grid).
- Date: 2026-12-07

## Context

The first complete ladder (2026-12-06/07, [known issues 1–5](../known-issues.md)) showed four problems.

1. **R2 hurts HSI PSNet.** Averaging 4 pixels at test time drops HSI accuracy from 85.25% to 69.92%. The network maps averaged spectra towards soybean (SP).
2. **The ladder is cumulative.** R3 and R4 build on R2, so its damage carries forward: R3 reaches 79.17% and R4 84.00%, both below R1.
3. **R4 picks the worse model.** It chose the largest PSNet weight in 85 of 86 folds, even though B1 is about 20 points more accurate. B1's PLS-DA probabilities are an uncalibrated softmax of scores near 0–1: its mean top probability is 0.43 and its log-loss 0.85 at 97.8% accuracy. Log-loss therefore rewards the sharper PSNet.
4. **The ladder could not stop, and an exhausted ladder was still confirmed.**
   - The trigger treated G7, which is only an aim ("aim RPD ≥ 3"), as a target.
   - When no rung met the targets, the code selected R4 anyway and re-ran the whole chain on fresh repeats. That would have cost about 350 more network fits to confirm a configuration worse than R1.

These are changes after results were seen. They do **not** change R1, the trained networks, the targets of §11 or the decision rules of §9. They fix rules that the protocol either left undefined (the exhausted ladder) or made unworkable (uncalibrated log-loss). Every rung of the first ladder stays reported. Its runs are listed in `runs/superseded.json`.

## Decision

1. **Each rung extends the best configuration so far.**
   - R2 is still R1 plus binned inference.
   - R3 adds its attention member to the better of R1 and R2.
   - R4 stacks the best of R1, R2 and R3 with B1/B3.
   - "Better" means a lower inner-validation T1 log-loss, averaged over the rung's P1 and P2 runs, and chosen separately for each instrument. No outer-test patty is read, and an earlier rung wins a tie.
   - The trigger before each rung is applied to the best configuration so far.
   - Each step records its `setup` (base, binned, attention, stack) and `best_after`.
2. **B1 probabilities are temperature-calibrated.**
   - B1 (PLS-DA) type probabilities become `softmax(scores / T)`.
   - One temperature `T` is fitted per fit by minimising the log-loss of the out-of-fold scores from the component-selection inner folds of the training patties.
   - Decisions are unchanged (argmax is invariant). The preset field `calibration: temperature` makes every earlier baseline run outdated, so the pipeline re-runs it.
3. **The R4 and E8 inner weight grid becomes {0, 0.25, 0.5, 0.75, 1}.** It is still selected by inner-validation log-loss, now on calibrated probabilities. Ties prefer 0.5, then the weight closest to it.
4. **G7 and G8's 0.95 are aims.** They are reported in Table G with `role = aim` and never trigger a rung. G8's target remains the H4 threshold, 0.80.
5. **Exhausted ladder.**
   - If all four rungs ran and the best configuration still misses a target, the outcome is `exhausted`.
   - Nothing is selected or confirmed, no selected final bundle is fitted, and the original primary results stay the headline.
   - Table H lists every rung with its setup and `best_after`.
   - A successful ladder is confirmed exactly as before: P1 repeats 5–9 and P2 seeds 10–19, with the recorded setups.
6. **R1 is reused when valid.** R1 depends only on the preset and the folds. A completed R1 run with a matching preset and matching folds is reused from any earlier ladder state.

## Consequences

- One harmful rung can no longer pull later rungs below a better earlier configuration.
- R4 can now select B1 outright (weight 0) when PSNet adds nothing.
- B1 log-loss values, B1-fusion results and every B1-based run change; their decisions do not.
- **Residual bias:** PSNet's inner-validation predictions still come from the patties that chose its early-stopping epoch, so they stay slightly optimistic. Removing that would need cross-fitted or split validation, which means retraining every PSNet run. It is reported as a limitation.
- An exhausted ladder now costs four rungs and no confirmation, saving most of the earlier run time.

## Alternatives considered

- **Keep the cumulative ladder and report it as is.** Rejected: the selected configuration would be worse than R1 by construction.
- **Select weights by validation accuracy instead of log-loss.** Rejected: 24 validation patties give many ties, and the pre-registered criterion was log-loss. Calibration fixes the actual defect.
- **Cross-fitted stacking weights from the other outer folds.** Rejected: it does not exist for P2's single split per seed, so P1 and P2 would use different rules.
- **Confirm the best rung even when the ladder is exhausted.** Rejected: confirmation estimates a *selected* configuration. With every target missed, nothing is selected, so there is nothing to confirm.
