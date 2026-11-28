# 0001 — PSNet, a pixel-level multi-task 1D CNN, is the primary algorithm

- Status: Accepted
- Date: 2026-11-28

## Context

- The project must deliver **one** detection-and-classification algorithm for protein type, inclusion level and compliance, on the León-Ecay dataset ([01](../01-problem-statement.md)).
- **What the reference study did:** it modelled one mean spectrum per patty with PLS-DA and PCA-LDA. It reached 85–97 % test accuracy for protein type on HSI with a single random split, and needed a hierarchy of separate models for compliance ([03 §1](../03-literature-review.md#1-the-reference-study-same-dataset)).
- **What the dataset offers:** 559,855 masked pixel spectra (1,796–3,033 per patty), so it contains far more spectral evidence than 240 means. The independent unit, however, is still the patty (n = 240, one animal).
- **What the literature shows:**
  - pixel-level 1D networks train well on ~10⁶ spectra in 1000–1700 nm (Campos 2023);
  - 1D CNNs with channel attention and spectral augmentation are the strongest recent spectral models (Zhang 2027; Fan 2026);
  - 3D spectral–spatial CNNs need many more independent samples (Ayaz 2020);
  - linear models remain very strong on patty-level means (Edwards 2023; the reference study).

## Decision

Use **PSNet**, a compact (≈ 0.1 M parameters) multi-task 1D CNN that is trained on individual pixel spectra with patty-inherited labels. It has a type head and a protein-conditioned level head, and its patty decisions come from aggregating all of the patty's pixels. The full specification is [04 — Method](../04-method-psnet.md).

The reference PLS-DA, PCA-LDA, PLSR and hierarchy models are reproduced **as the benchmark only** ([05 §6](../05-evaluation-protocol.md#6-baselines-reference-models)). PSNet has to earn its place under the pre-registered hypotheses ([05 §9](../05-evaluation-protocol.md#9-pre-registered-hypotheses-and-decision-rules)).

## Consequences

- **One model** covers T0–T3 and the maps, and the maps are in-distribution.
- **A pixel cache, GPU training and a heavier test suite** are needed.
- **The claim that pixel training helps is tested explicitly** by ablation A1 (the same network on mean spectra).
- **If PSNet does not beat the benchmark,** the decision rules require us to say so and recommend the baseline. This ADR would then be superseded.

## Alternatives considered

| Alternative | Why rejected as the primary method |
|---|---|
| PLS-DA / LDA on mean spectra (the reference) | It is the benchmark, but it cannot use pixel information, and the reference study has already explored it |
| SVM or random forest on mean spectra | Only 240 training points; no pixel use; no clear advantage over linear models on this kind of data (Edwards 2023) |
| 3D spectral–spatial CNN on patches | Mince has no class-specific spatial structure at 0.75 mm/pixel; risk of learning shape and edge artefacts; far more parameters per independent sample |
| Attention-based multiple-instance learning (bag = patty) | Trains on only ~170 bags per fold; more complex. Kept as future work if pixel-level training saturates. |
| Separate models per task (hierarchy) | More models to tune and validate; no shared representation |
