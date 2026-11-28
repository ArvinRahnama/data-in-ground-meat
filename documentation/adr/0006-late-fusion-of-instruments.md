# 0006 — Late fusion of HSI and microNIR at the patty level

- Status: Accepted
- Date: 2026-11-28

## Context

- **Paired measurements:** the microNIR (point, 5 scans) and the HSI camera (imaging, ~2,300 pixels) measured the **same 240 patties on the same face**, on the same days ([02 §2](../02-dataset.md#2-instruments)).
- **The reference study compared them but never combined them.** microNIR scored higher there:
  - T1: 98.61 % vs 97.42 %;
  - hierarchy: > 94 % vs > 83 % ([03 §1](../03-literature-review.md#1-the-reference-study-same-dataset)).
- **The dataset descriptor highlights** the paired design as a key value of the data.
- **The project goal is to beat the published results** ([05 §11](../05-evaluation-protocol.md#11-targets-against-the-published-results)). Combining two partly independent sensors is the cheapest lever that has not been tried.

## Decision

- **Rule:** fuse the two instruments by **late fusion of patty-level outputs**: a weighted mean of type probabilities and of protein-specific levels from two runs with identical splits ([04 §14](../04-method-psnet.md#14-instrument-fusion)).
- **Weights:** the primary weight is `w = 0.5` with no tuning. A variant tunes `w` on inner validation.
- **Fair comparison:** the baselines are fused the same way.
- **Implementation:** a `fuse` command over completed runs. It needs no new model code and refuses runs with different splits.
- **Evaluation:** experiment E8, hypothesis H5.

## Consequences

- Fusion is cheap and leakage-safe, since it reuses out-of-fold predictions and the inner-validation predictions of each run.
- Every run must write `predictions_val.csv` ([06 §7](../06-software-architecture.md#7-run-directory-and-output-files)).
- Fused results assume both instruments are available at inspection time, and the report states that.
- The same mechanism serves ladder rung R4 (stacking PSNet with the reference model).

## Alternatives considered

| Alternative | Why not now |
|---|---|
| Early fusion (concatenated, block-scaled spectra) | Needs a two-source model interface and block-weighting choices. Kept as future work. |
| Mid-level fusion (concatenated PSNet embeddings, joint training) | Needs joint training with mismatched instance counts (5 scans vs ~2,300 pixels). More complex for an unproven gain. |
| Choose the better instrument per task | No gain over the better single instrument, by construction |
