# 0009 — Baseline selection, hierarchy outputs and permutation control

- Status: Accepted
- Date: 2026-12-04

## Context

M5 implements B1, B2, B3 and RH. The common prediction object previously derived
compliance exclusively from regressed level, which cannot represent RH's binary
node decisions. Sparse cells under P3 also require a fixed inner-CV rule.

## Decision

- Select 1–20 feasible components by inner five-fold CV on outer-training patties.
  Stratify by protein/level cell when every cell has five members; otherwise by
  target class (or level for regression) when feasible, otherwise use seeded
  shuffled KFold. Sparse P3 cells are never dropped. Record the split strategy,
  fold memberships, candidate scores and selected count. Ties choose fewer components.
- Fit every data-dependent transform on the inner-training fold. B1 maximises
  balanced accuracy, B2 likewise, B3 minimises pooled out-of-fold RMSE, and RH
  binary nodes maximise balanced accuracy. Bound candidates by the smallest
  inner-training matrix's centred rank. A single-class binary node is constant.
- B1 uses one-hot PLS regression and argmax. Convert its scores with a stable
  softmax solely to supply the common probability interface; these probabilities
  are uncalibrated. B2 uses PCA followed by LDA and its predicted probabilities.
- B3 fits one regressor per protein using that protein plus controls. B1, B2 and
  RH all include these B3 outputs; B3 is not a protein classifier.
- RH uses B2 for type, separate binary PLS nodes trained on each protein for
  compliance, and B3 for level. Optional boolean `compliance_by_protein` outputs
  override T3 and within-protein compliance metrics without changing T2.
- Validation predictions require a separate complete selection and refit using
  only `fold.train`; even component selection must exclude `fold.val`. Final
  test predictions use selection/refitting on `fold.train + fold.val`.
- E7 permutes paired protein/level labels across whole patties once with seed 0,
  preserves physical spectra, codes, acquisition days and the saved P1 repeat-0
  splits, and evaluates against those permuted labels. Save the label mapping.
  Report the observed control result without searching for another seed.

## Consequences

The E1 suite produces B1+B3, B2+B3 and RH+B3 runs with identical outer splits.
Hierarchical classification can disagree with regressed-level thresholding;
both remain available in prediction tables. No runtime dependency is added.
Saved model files use Python pickle and must only be loaded from trusted local runs.

## Alternatives considered

- Reusing outer-selected components for validation predictions leaks validation
  labels into later fusion weights.
- Replacing RH nodes with thresholded B3 levels fails to reproduce the hierarchy.
- Reassigning physical spectra with permuted labels would preserve the signal
  and invalidate E7.
