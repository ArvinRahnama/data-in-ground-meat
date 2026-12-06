# ADR-0012 — Equal optimisation budget for every PSNet input

- Status: Accepted. Partly supersedes [ADR-0011](0011-remaining-experiment-details.md) (the A1 draw count) and the microNIR row "instances per patty per epoch" of [Method §10](../04-method-psnet.md#10-micronir-variant).
- Date: 2026-12-06

## Context

The PSNet schedule (batch 512, at most 60 epochs, patience 10, two warm-up epochs) was fixed for HSI pixels. There, each inner-training patty contributes 256 pixels per epoch: about 43,000 spectra, or **84 optimiser steps per epoch**.

The same schedule was applied unchanged to inputs with far fewer spectra per patty:

| Input | Spectra per epoch | Steps per epoch | Median best epoch (P1) |
|---|---|---|---|
| HSI pixels (primary) | ≈ 43,000 | 84 | 45 |
| microNIR scans ("all 5") | ≈ 840 | 2 | 7 |
| microNIR means (1) | ≈ 168 | 1 | 17 |
| A1 HSI patty means (16 draws) | ≈ 2,700 | 5 | 3 |

With one or two steps per epoch, early stopping ends training after a few dozen updates. At that point the batch-normalisation running statistics and the weights are still near initialisation. The inner-validation loss never fell below its first-epoch value by more than a few per cent. The runs of 2026-12-05/06 therefore measured an untrained network:

- microNIR PSNet reached 0.38 T1 accuracy, while PLS-DA reached 0.98 on the same scans.
- A1 reached 0.33.

This defect is visible in the training logs alone: best epochs of 3–7 and an inner-validation loss that never decreases. No outer-test result is needed to detect it. The diagnosis nevertheless also looked at outer-test accuracy on three folds of P1 repeat 0. So the corrected microNIR and A1 results are **post-hoc corrections, not pre-registered results**, and the report must say so.

## Decision

Every PSNet input gets the **same optimisation budget as the primary HSI model**: 256 training spectra per inner-training patty per epoch, with the batch size and schedule unchanged.

- **microNIR scans:** `pixels_per_patty: 256` with the new explicit switch `training.sample_with_replacement: true`.
  - Anchors are drawn with replacement from the 5 scans.
  - Binning (b = 2) and the batch augmentations of [Method §6](../04-method-psnet.md#6-training) make the draws differ.
- **microNIR means:** the same switch; the 256 draws per patty differ only through augmentation.
- **A1 (HSI patty means):** `mean_draws: 256`. Each draw is the full mean or a fresh mean of ⌈n/2⌉ distinct pixels, as before.
- **HSI pixels:** unchanged. Sampling with replacement stays off by default, and undersized patties still fail explicitly.

The rule is chosen *a priori* (budget parity with the primary model). It is **not** chosen by comparing candidate settings on test folds. The probe that confirmed it is listed below for transparency.

## Consequences

- microNIR PSNet (scans and means), the two PSNet fusion runs, H5, A1 and every ladder rung that contains microNIR PSNet must be re-run. The old runs stay in `runs/` and are listed as superseded.
- The ladder trigger must be recomputed from the corrected microNIR runs.
- Training time for the microNIR models grows from seconds to minutes per fold. A1 costs about 1.3 s per epoch to sample, because the sampler is now vectorised.
- **Confirmation probe** (P1 repeat 0, folds 0–2, seed 0). It was run once with the rule fixed beforehand:

  | Input | Inner-validation loss, first → best | Best epochs | Outer-test T1 accuracy |
  |---|---|---|---|
  | microNIR scans | 1.53 → 0.26, 1.68 → 0.26, 1.60 → 0.22 | 28, 26, 19 | 1.00, 0.96, 0.98 |
  | microNIR means | 1.99 → 0.41, 2.13 → 0.55, 2.39 → 0.23 | 11, 5, 18 | 0.92, 0.81, 0.92 |
  | A1 (folds 0–1) | 4.60 → 1.79, 5.63 → 2.49 | 20, 17 | 0.52, 0.52 |

## Alternatives considered

- **Smaller batch for microNIR.** Batch 32 gives about 26 steps per epoch. It reached about 0.90 in the diagnosis, but it still under-trains the mean variant, and it changes two settings (batch size and gradient noise) instead of one.
- **More epochs only.** This keeps the per-epoch step count tiny. Early stopping with patience 10 would then still decide on almost-untrained networks.
- **Keeping the old results with a caveat.** Rejected. They describe a training defect, not the method. Reporting them as "PSNet on microNIR" would be wrong.
