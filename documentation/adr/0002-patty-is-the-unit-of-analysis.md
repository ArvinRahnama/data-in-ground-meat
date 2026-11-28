# 0002 — The patty is the unit of analysis

- Status: Accepted
- Date: 2026-11-28

## Context

- **Pixels and scans are not independent.** Each patty gives ~2,300 HSI pixels and 5 microNIR scans, and these are strongly correlated within the patty.
- **The dataset authors require patty-level splitting** to avoid leakage ([02 §9](../02-dataset.md#9-limitations-stated-by-the-dataset-authors)).
- **The patties are not fully independent either:** all 240 come from one animal and one batch.

## Decision

Every split, decision, metric and statistical test is defined on **patties**:

- folds are lists of patty codes;
- models output one prediction per patty;
- pixel-level numbers are descriptive only.

**Patty-level splitting is enforced in code** (invariants I1–I4, [05 §4](../05-evaluation-protocol.md#4-split-protocols)) and covered by tests.

## Consequences

- Reported sample sizes are 240, or 48 test patties per P1 fold, never hundreds of thousands of pixels.
- The statistics account for repeated CV (corrected t-test) and for the clustering of repeats (cluster bootstrap over patties).
- Pixel accuracy may look low, especially at 1 % levels. That is expected and is not a reported performance figure.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Pixel-level random splits | Leaks patty identity into test. This inflates accuracy and is explicitly warned against by the dataset authors. |
| Scan-level microNIR splits | Same leakage, with 5 scans per patty |
