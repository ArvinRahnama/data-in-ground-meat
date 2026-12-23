# ADR-0019 — Combined model: B1 names the protein, PSNet-19 names the level

- Status: Accepted. Extends [ADR-0018](0018-level-classes-psnet19.md); H1–H5, the targets and the ladder still refer to the primary PSNet.
- Date: 2026-12-22

## Context

- PSNet-19's weakest classes fail mostly on the **protein type**, not on the level. For PP-1 it finds the right level in 96 % of cases when the protein is known, but names the protein correctly in only 26 %. B1 (PLS-DA) names it correctly in 98 %.
- B1 is the better type model (98.0 % against 86.2 % balanced accuracy under P1). PSNet-19 is the better exact-level model (85.9 % against 66.9 % for B3, true protein known).
- After the type is corrected, the level limits the result. On the P1 **inner-validation** patties, PSNet-19's level class is exact for 83.8 %, one level off for 11.3 % and at least two levels off for 4.9 %.
- Cross-entropy treats every wrong level alike: reading 3 % as 4 % costs as much as reading it as 6 %.

## Decision

1. **Combined model.** The type and its probabilities come from B1. The level class comes from PSNet-19's level output **for the protein B1 chose**. All other decisions follow [04 §7](../04-method-psnet.md#7-inference-and-patty-decisions) and [§16](../04-method-psnet.md#16-level-class-variant-psnet-19). There is no weight and nothing is fitted.
2. **Own run.** `combine --type-run RUN --level-run RUN` joins two completed runs with identical splits, data and labels into a new run directory with the usual tables. No network is trained.
3. **Distance term for the level loss.** `training.level_distance_weight` (μ) adds the squared distance between the cumulative level probabilities and the true level (the squared earth mover's distance):

   `L_level = CE_ls(level | true protein) + μ · Σ_k (F_k − 1[k ≥ y])²`

   `F_k` is the predicted probability of a level of at most `k` %. A confident mistake of `d` levels costs `d`, so far mistakes cost more. Controls count as zero, as before. Early stopping uses the same sum on the patty probabilities. The default μ = 0 is PSNet-19 as it was.
4. **Candidates and choice, fixed before training.** μ ∈ {0, 1, 4}. The candidate with the highest **inner-validation** T4 balanced accuracy of the combined model, pooled over the 25 P1 folds, is chosen. Exact ties keep the smaller μ. No outer-test patty is read for this choice.
5. **What is run.** Every candidate runs under P1. Only the chosen one runs under P2 and P3. If μ = 0 wins, PSNet-19 stays as it is. All candidates are reported.
6. **Permutation control.** The B1 and PSNet-19 control runs use the same permuted labels, so they are combined in the same way.

## Consequences

- **Exploratory.** The idea of combining the two models came after their outer-test results were known. The combination has no tuned parameter, but the report must say this.
- Two models must be trained and kept for one prediction. B1 is cheap.
- The pixel maps still come from PSNet-19 alone, because B1 has no pixel output.
- The choice of μ rests on 24 validation patties per fold, which also drive early stopping. Small differences between candidates are noise.
- The acquisition-day confound is unchanged. Combining models cannot name a level that was measured only on the held-out day.

## Alternatives considered

- **Weighted average of the type probabilities (as R4).** Rejected: R4 already chose weight 0 for PSNet in 23 of 25 folds, which is B1 alone.
- **Train PSNet-19 longer or as an ensemble.** Rejected: its validation loss has levelled off, and five seeds changed the type accuracy of the primary PSNet by only 0.2 pp.
- **Soft level labels (neighbours get part of the target).** Not tried: they reward adjacent mistakes, while the aim is the exact level.
- **Regress the level again.** Rejected: the primary PSNet does this and is exact for only 54 %.
