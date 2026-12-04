# 0008 — Fixed component count and saved randomisation for the E0 day probe

- Status: Accepted
- Date: 2026-12-04

## Context

E0 requires a control-patty day probe with 5 × 5 cross-validation, raw and B1
preprocessing, and 1,000 label permutations. The specification does not fix its
PLS component count or permutation statistic. These choices must be settled
before inspecting the completed audit results.

## Decision

- Use a binary `PLSRegression(n_components=2, scale=False)` on the 224 retained
  HSI mean-spectrum bands. Predict the second configured day when the continuous
  score is at least 0.5; calculate ROC AUC from the unbounded score.
- RAW uses mean centring. B1 uses SG second derivative (window 15, order 2,
  `mode="interp"`), SNV, then mean centring. SG and SNV act on individual spectra;
  centring is fitted by PLS separately on each training fold.
- Generate stratified five-fold assignments with seeds `base_seed + repeat`, for
  five repeats. Pool held-out predictions within each repeat, then report mean
  and sample SD of accuracy and AUC over repeats.
- Permute the two day labels across whole controls 1,000 times using
  `default_rng(base_seed)`. For each permutation, generate stratified assignments
  with the same repeat seeds. Save every label vector and assignment in
  `splits.json` before any model fits. Both preprocessing variants reuse this
  design; every observed and permuted fit starts with a fresh model.
- Use mean repeat accuracy as the permutation statistic. The one-sided p-value
  is `(1 + count(null >= observed)) / 1001`. Report both variants without choosing
  a winner. Either meeting accuracy ≥ 0.80 and p < 0.01 activates the existing
  reporting rule. These diagnostic p-values are unadjusted.
- Compute white-reference drift on column-averaged signals over all 256 bands,
  relative to the equally weighted across-day mean. Save per-band percent change
  and relative RMS drift, `100 * norm(day - mean) / norm(mean)`.
- Fit separate descriptive PCA models within C-0, SP-4 and CP-1, for RAW and B1.
  These all-patty visualisations never enter predictive evaluation.

## Consequences

The probe is a fixed diagnostic of acquisition-group separability, not an
optimised protein classifier. Failure to detect a day effect cannot rule one
out. Significant separation cannot identify its physical cause. P3 remains
mandatory regardless of E0. White-reference drift is not a measurement of
residual calibration error after reflectance normalisation.

No new dependency is required. Reduced fold, repeat and permutation counts are
allowed for synthetic tests and must be recorded in each run configuration.

## Alternatives considered

- Nested selection of PLS components: valid if repeated inside every permutation,
  but unnecessary for the fixed diagnostic and substantially more expensive.
- Choosing components or preprocessing from observed audit accuracy: would bias
  the reported probe and permutation comparison.
- Reusing fitted PLS models under label permutation: does not test the complete
  learning procedure and is invalid.
