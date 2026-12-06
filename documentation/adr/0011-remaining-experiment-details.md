# ADR 0011: Fixed details for the remaining experiments

Status: accepted before running A1, A4, S1 or the subsequent experiments. The A1 draw count is superseded by [ADR-0012](0012-equal-optimisation-budget.md).

The protocol fixes the comparisons but leaves several implementation details
unspecified. These choices do not depend on their outer-test outcomes.

- A1 uses 16 spectra per training patty per epoch: its full mean and 15 fresh
  means of distinct random subsets containing ceil(n_pixels/2) pixels. This is
  a mean-spectrum comparison, with fewer updates than pixel training, rather
  than an isolated test of aggregation alone. Channel statistics use full means
  of inner-training patties. Validation and testing use full patty means.
  Other augmentation and optimisation settings retain their original values.
- A4 removes the unused head. Type-only training uses cross-entropy and reports
  T0/T1. Level-only training uses masked Huber and reports regression using the
  known protein type, explicitly labelled oracle-type. It cannot provide T0,
  T1, end-to-end T2 or T3. The multitask reference also gets an oracle-type
  regression comparison; unavailable outputs are blank, never scored.
- S1 varies one setting at a time over every range in method section 11.
  It uses all five inner folds of P1 repeat 0, including the default setting.
  Models read inner-training and validation patties only. Outer-test predictions
  are neither generated nor used for selection. Primary settings remain fixed.
- E5, E6 and E8 precede the conditional ladder because its trigger includes
  instrument-specific targets. This follows evaluation section 8 and supplies
  the evidence required to apply the trigger without guessing missing results.
- To implement the cumulative ladder while using the specified first-member
  attention encoder, R3 replaces only member 1 with its fine-tuned attention
  model. Members 2–5 retain R2 binned inference; all five patty outputs retain
  equal weight. The attention member uses one full test-patty bag. For microNIR,
  a training bag contains all five scans, with eight augmented bags per epoch.
  HSI training bags contain 256 pixels. Bag batches contain eight bags.
  R4 blends this fixed R3 ensemble with B1/B3 using inner-validation log-loss.
- Final selected bundles use the median confirmation-fold best epoch separately
  for each seed member and for attention fine-tuning. R4's final weight is the
  median of its confirmation-fold inner-selected weights. These durations and
  weights use no outer-test scores. Final bundles and all three reference models
  are fitted on all patties and have no independent performance estimate.
- H2/H3 use paired, cell-stratified patty resampling shared across repeats and
  P1/P3. Their decisions use the specified confidence intervals. H4's Wilson
  interval uses the first repeat only, avoiding repeated counts of one patty.
  H1/H5 retain a conservative five-hypothesis Holm family by assigning p=1 to
  the hypotheses whose specified decisions are intervals or thresholds.

No additional runtime dependency is introduced. Existing completed runs remain
immutable, and new configuration defaults preserve their checkpoint semantics.
