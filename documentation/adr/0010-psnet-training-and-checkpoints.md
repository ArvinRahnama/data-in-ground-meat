# ADR-0010 — PSNet training and checkpoint boundaries

Status: accepted, 2026-12-04.

## Context

M6 connects the fixed network and sampling rules of Method §3–§6 to the common
evaluation loop. The dependency graph must remain acyclic, and validation may
select epochs without contributing to fitted preprocessing or training gradients.

## Decision

- Experiment orchestration injects `training.trainer.train_fold` into the PSNet
  adapter. Models never import training. Training may import `splits` to check a
  single fold again before reading spectra. The evaluation loop additionally
  validates the complete protocol partition. Duplicate validation codes are
  rejected along with duplicate training or test codes.
- Fit channel means and population standard deviations on at most 200,000
  uniformly sampled, distinct inner-training pixels, before augmentation.
  Accumulate moments in float64 batches and store float32 buffers. Scales below
  `1e-12` become one, matching the existing flat-spectrum convention.
- Independent NumPy streams derived from the fold seed select statistics,
  fixed validation indices and epoch pixels. A seeded device generator drives
  raw batch augmentation. Training samples retain the specified equal counts
  per patty; insufficient pixel counts fail explicitly.
- Epochs 1–2 use half/full learning rate. Epoch 3 begins cosine decay at the
  full rate; epoch 60 reaches `1e-5`. Early stopping uses strict improvement;
  ties consume patience. Restore parameters and batch-normalisation buffers.
- Validation uses unsmoothed NLL of mean probabilities plus weighted Huber loss
  on per-protein median levels, with the same control/protein masks as training.
  Median levels remain unclipped for this loss. The saved validation predictions
  use the fixed subsets; test predictions use every pixel.
- Preprocessing remains float32 under CUDA autocast. Network operations use
  bfloat16 on supported CUDA devices and float32 on CPU. No gradient scaler is
  needed for bfloat16.
- Checkpoints store weights, statistics, wavelengths, configuration and fold
  provenance as tensors and plain values, loadable with `weights_only=True`.
  Cached test instance outputs are reused when writing maps' input arrays.
- E7 permutes paired protein/level labels through the existing baseline helper,
  preserving physical identities and exactly the same saved repeat-0 folds.
  Full P1/P2 runs follow only after reviewing the chance-level control.
- Final all-patty training takes its duration from the median best epoch of a
  complete, non-permuted P1 run with identical configuration and data. Keep the
  original learning-rate schedule and truncate it at that epoch. For an even
  number of folds in synthetic tests, round the median down. No validation or
  independent performance estimate is attached to the final model.

## Consequences

Training cannot depend on test pixels. Checkpoints reproduce the complete input
pipeline, while saved validation indices and fitting codes support leakage audits.
The adapter needs an injected trainer to fit but can load and predict independently.
The fixed hyperparameters are unchanged; timing measurements may revise the
performance estimate, not the experimental design.
