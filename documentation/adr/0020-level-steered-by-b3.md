# ADR-0020 — B3 steers the level class of the combined model

- Status: Accepted. Extends [ADR-0019](0019-combined-type-and-level-models.md).
- Date: 2026-12-23

## Context

- The distance loss of ADR-0019 did not improve the level. Inner-validation T4 balanced accuracy of the combined model is 83.02 % for μ = 0, 82.60 % for μ = 1 and 83.02 % for μ = 4. The tie rule keeps μ = 0.
- The two level models make different mistakes. PSNet-19 names the exact level more often. B3 (PLS regression, already part of every B1 run) is rarely exact but is within one level for 98.9 % of the P1 patties.
- A first check on the P1 inner-validation patties, made before this record, tried four steering widths. It gave 87.4 % at width 2, 85.3 % at 1, 82.6 % at 0.75 and 75.2 % at 0.5. No outer-test result of this rule had been computed when this record was written.

## Decision

1. **Rule.** For the protein B1 names, B3's level `ŷ` multiplies PSNet-19's level probabilities by a bell curve centred on `ŷ`:

   `p*(k) ∝ p_PSNet-19(k | protein) · exp(−(k − ŷ)² / (2 s²))`, for k = 1…6

   The level is the `argmax` of `p*`. A small width `s` trusts B3 more; without a width, the rule is the combined model of ADR-0019.
2. **One width for all folds,** from the fixed list {none, 4, 3, 2, 1.5, 1, 0.75, 0.5} (% w/w). It has the highest inner-validation T4 balanced accuracy, pooled over the 25 P1 folds. Ties keep the wider curve. The same width is then used for P2, P3 and the permutation control.
3. **Sensitivity check.** The width is also chosen separately inside every P1 fold, from that fold's own 24 validation patties. This is reported next to the main result.
4. **Command.** `combine … --level-width inner` chooses the width; `--level-width 2` fixes it.

## Consequences

- Nothing is trained. B3's validation predictions come from a fit on the fold's inner-training patties, so they are out of sample.
- **The pooled choice is not fully independent of the test patties:** a validation patty of one fold is a test patty of another. The same holds for the ladder rule of [ADR-0016](0016-rung-comparison-by-inner-accuracy.md). With one number chosen for all folds the effect is small, and the per-fold check of point 3 does not have it.
- PSNet-19 stopped training on the same validation patties, so its validation scores are slightly optimistic. This favours a wide curve.
- The result is exploratory, like E10 and E11. The acquisition-day confound is unchanged.

## Alternatives considered

- **Average the two levels.** Rejected: an average of a class and a regressed level is not a class, and rounding it repeats B3's weakness.
- **Stronger distance loss (μ > 4).** Rejected: μ = 4 already gave no gain, and further trials would only search for a lucky value.
- **Learn the mixing with a second model.** Rejected: 24 validation patties per fold are too few.
