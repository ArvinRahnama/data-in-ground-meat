# 04 — Method: PSNet (Pixel Spectral Network)

The decision to use PSNet is recorded in [ADR-0001](adr/0001-psnet-primary-algorithm.md).

## 1. Summary

PSNet is a compact multi-task **1D convolutional network** (≈ 0.1 M parameters).

- **Input:** **one pixel spectrum** at a time.
- **Outputs:** a **protein type** (C, PP, SP, CP) and a **protein-specific inclusion level** (% w/w for PP, SP and CP).
- **Training:** it learns from all masked HSI pixels of the training patties. Every pixel inherits its patty's labels.
- **Patty decision:** it aggregates the predictions of **all** the patty's pixels.

The same network reads microNIR scans ([§10](#10-micronir-variant)), and the two instruments can be fused at the patty level ([§14](#14-instrument-fusion)). If PSNet misses its targets, it may be improved only through the pre-declared rungs of [§15](#15-improvement-ladder-rungs). A variant that names the exact level class (1–6 %) is specified in [§16](#16-level-class-variant-psnet-19).

```
pixel spectrum (256 bands, reflectance)
  └─ band selection (224) ─ SNV ─ SG 1st derivative ─ stack [SNV, SG1] ─ per-band z-score (fold-fitted)
        └─ PSNet encoder (1D conv × 5, squeeze-excitation) ─ 64-d embedding
              ├─ type head  → 4 logits                (C, PP, SP, CP)
              └─ level head → 3 levels in % w/w       (PP, SP, CP)
all pixels of a patty
  └─ mean of type probabilities → T1 → T0
  └─ median level of the predicted protein → T2 → with T1 → T3 compliance
  └─ per-pixel outputs on the mask → chemical maps
```

## 2. Rationale

| Design choice | Reason |
|---|---|
| Train on pixels, not on mean spectra | It uses the ~2,300 spectra per patty (559,855 in total), which give within-patty heterogeneity (protein clumps, mixing variation) and act as natural augmentation. The reference study used one spectrum per patty. |
| 1D spectral network, no spatial convolution | Mince is spatially homogeneous at 0.75 mm/pixel, so there is no class-specific spatial structure to learn. A spatial model could instead learn patty shape and edge artefacts. 3D-CNNs need many more independent samples ([03 §4](03-literature-review.md#4-synthesis-what-this-means-for-the-design)). |
| Small (≈ 0.1 M parameters), squeeze-excitation channel attention | There are only 240 independent patties. Channel attention is the ingredient shared by the best recent spectral models (Zhang 2027, Fan 2026). |
| Multi-task with a protein-conditioned level head | One model replaces the reference hierarchy (type node plus per-protein compliance nodes), and the two tasks share one representation. |
| Level by regression, compliance by threshold | Level is ordinal. Regression uses the ordering, and a threshold gives the legal decision. |
| Patty decision by aggregating all pixels | Averaging ~2,300 noisy pixel opinions gives a stable patty decision. It also matches the unit of evaluation ([ADR-0002](adr/0002-patty-is-the-unit-of-analysis.md)). |
| Maps from the same model | Pixels are in-distribution inputs, unlike applying a mean-spectrum model to pixels. |

## 3. Input pipeline

| Step | Operation | Parameters | Fitted on data? |
|---|---|---|---|
| 1 | Band selection | HSI: band indices 32–255 (224 bands, 1000.4–1700 nm). microNIR: all 125. | no |
| 2 | SNV per spectrum | `x ← (x − mean(x)) / std(x)` over bands | no (per spectrum) |
| 3 | Savitzky–Golay 1st derivative of the SNV spectrum | window 15 (HSI) or 7 (microNIR), polyorder 2, `mode="interp"` | no |
| 4 | Stack channels | `[SNV, SG1]` → shape `(2, n_bands)` | no |
| 5 | Per-band standardisation | `z = (c − μ[ch, band]) / σ[ch, band]` | **yes: training pixels of the fold only**. Stored in the checkpoint. |

- **What each step does:**
  - SNV removes multiplicative and additive scatter and illumination differences, including part of any day-level gain.
  - The derivative removes baseline offsets and sharpens overlapping absorptions.
  - Two channels keep both shape and slope.
  - The reference study's best pre-processing was likewise *derivative + SNV + mean centring*.
- **Order:** training augmentation ([§6](#6-training)) is applied to raw reflectance **before** step 2.
- **Statistics:** the μ and σ of step 5 are computed on a fixed random subsample of up to 200,000 training pixels (seeded).

## 4. Network architecture

Input `(B, 2, L)`, with L = 224 for HSI and 125 for microNIR.

| Block | Layers | Output (L = 224) |
|---|---|---|
| stem | Conv1d(2→32, k=7, pad=3) · BatchNorm · GELU | 32 × 224 |
| b1 | Conv1d(32→32, k=5, pad=2) · BN · GELU · MaxPool(2) | 32 × 112 |
| b2 | Conv1d(32→64, k=5, pad=2) · BN · GELU · MaxPool(2) | 64 × 56 |
| b3 | Conv1d(64→128, k=3, pad=1) · BN · GELU · SE(r=8) · MaxPool(2) | 128 × 28 |
| b4 | Conv1d(128→128, k=3, pad=1) · BN · GELU · SE(r=8) | 128 × 28 |
| pool | Global average pooling over bands | 128 |
| neck | Dropout(0.3) · Linear(128→64) · GELU | 64 |
| type head | Linear(64→4) | 4 logits, order `[C, PP, SP, CP]` |
| level head | Linear(64→3) | 3 levels, order `[PP, SP, CP]`, % w/w |

- **Squeeze-excitation:** `SE(x) = x · sigmoid(W₂ · GELU(W₁ · GAP(x)))`, where W₁ maps C→C/8 and W₂ maps C/8→C.
- **Parameter count:** ≈ 0.11 M. A unit test asserts that it lies between 80 k and 150 k.
- **Input length:** global average pooling makes the network length-agnostic, so the same class serves HSI and microNIR.

## 5. Targets and loss

For a pixel of a patty with protein index `t` (0 = C, 1 = PP, 2 = SP, 3 = CP) and level `y` (% w/w):

- **Type target:** `t`.
- **Level target and mask** over the three level outputs `ŷ = (ŷ_PP, ŷ_SP, ŷ_CP)`:
  - Control: target `(0, 0, 0)`, mask `m = (1, 1, 1)`. Without protein, every protein-specific level is 0.
  - Protein `p ∈ {PP, SP, CP}`: target `y` on output `p`, mask `m = onehot(p)`. The other outputs are unsupervised.

The loss per batch is

```
L = CE_ls(z, t) + λ · Σ_k m_k · Huber_δ(ŷ_k − y_k) / Σ_k m_k
```

with label smoothing `ls = 0.05`, `λ = 0.5` and `δ = 1.0` (% w/w). Both terms are averaged over the batch.

## 6. Training

**Data per outer fold**

- **Inner split:** the outer training patties are split into inner-train and **inner-validation**. Inner-validation takes 1 patty per protein cell (18) plus 6 controls, 24 patties in total. It is stratified and seeded.
- **Use of inner-validation:** it is used only for early stopping. Test patties are never touched during training.

**Sampling**

- **Per epoch:** each inner-train patty contributes **k = 256 pixels**, drawn without replacement and redrawn every epoch. Patties therefore weigh equally whatever their size, and the classes are balanced by design (60 patties per type).
- **Batches:** batch size is 512 and samples are shuffled.
- **Inputs with few spectra per patty** (microNIR scans or means, patty-mean ablation A1) draw the same 256 spectra per patty per epoch, with replacement, so every input gets the same 84 optimiser steps per epoch ([ADR-0012](adr/0012-equal-optimisation-budget.md)).

**Augmentation** (training only, on raw reflectance, per pixel)

| Augmentation | Prob. | Parameters | Purpose |
|---|---|---|---|
| Pixel binning | 0.5 | replace the pixel by the mean of `b ∈ {2, 4}` random pixels **of the same patty** | lowers pixel noise; mimics coarser resolution |
| Baseline tilt | 0.5 | `x · (1 + s · (λ − λ̄) / (λ_max − λ_min))`, `s ~ U(−0.05, 0.05)` | illumination slope and day drift |
| Band shift | 0.3 | shift by `u ~ U(−1, 1)` bands, linear interpolation | wavelength-calibration drift |
| Gaussian noise | 1.0 | σ = 0.002 reflectance | sensor noise |

Gain and offset augmentation are deliberately absent, because SNV removes them.

**Optimisation**

| Item | Value |
|---|---|
| Optimiser | AdamW, lr 2e-3, weight decay 1e-4 |
| Schedule | 2 warm-up epochs (linear), then cosine decay to 1e-5 |
| Epochs | max 60 |
| Early stopping | patience 10 on the **patty-level** inner-validation loss: NLL of the aggregated type probabilities + λ · Huber of the aggregated level. Best weights restored. |
| Validation inference | a fixed (seeded) subset of ≤ 1,024 pixels per validation patty, for speed |
| Precision | bf16 autocast on CUDA, fp32 on CPU |
| Seeds | `seed = base_seed + 1000 · repeat + fold`. Deterministic algorithms where available; `cudnn.benchmark = False`. |
| Budget | ~43 k pixels per epoch. The target is under 2 min per fold on the RTX 5070 laptop GPU (to be measured in M6). |

## 7. Inference and patty decisions

For a patty with pixels `i = 1…N` (**all** pixels at test time):

| Output | Rule |
|---|---|
| Type probabilities | `p̄ = (1/N) Σᵢ softmax(zᵢ)` |
| T1 type | `t̂ = argmax p̄`; confidence `= max p̄` |
| T2 level | `ŷ = clip(medianᵢ ŷᵢ[t̂], 0, 6)` when `t̂ ≠ C`; `ŷ = 0` when `t̂ = C` |
| T0 detection | adulterated ⇔ `t̂ ≠ C` |
| T3 compliance | `C` if `t̂ = C`; `<=3%` if `ŷ ≤ 3.5`; `>3%` otherwise |
| Diagnostics | pixel class fractions (share of pixels whose argmax is each class) |

The threshold is **3.5 %** because the formulated levels are integers: 3 % is the highest legal level and 4 % the lowest illegal one.

## 8. Chemical maps

- **Which model:** a test patty's map **must** come from an out-of-fold model, one that never saw that patty during training. Maps from the final all-patty model ([§12](#12-final-model)) are demonstrations only and must be labelled as such.
- **Placement:** pixel outputs are placed at `np.argwhere(mask)` in row-major order ([02 §6](02-dataset.md#6-verified-facts-about-the-hsi-files)).
- **Map layers:**
  - type map: argmax class per pixel, with a categorical palette for C, PP, SP and CP;
  - confidence map: max probability per pixel;
  - level map: level output for the patty's predicted protein, on a sequential colour scale over 0–6 %.
- **Background:** the cube band nearest to 1248 nm, the band displayed in the reference study, rendered in greyscale.
- **Files:** one PNG per patty, plus a contact sheet per cell.

## 9. Band importance

- **Model-agnostic occlusion:**
  - Slide a window of 8 bands (≈ 25 nm) with stride 4 over the input.
  - Replace both channels inside the window with the training mean, which is 0 after standardisation.
  - Recompute the patty-level metrics on the fold's test patties.
- **Importance scores:** Δ balanced accuracy (T1) and Δ RMSE (T2), averaged over the 5 folds of repeat 0.
- **Plot:** importance against window centre wavelength, with the reference bands marked (1019, 1154, 1248, 1378 and 1450 nm).
- **Baselines:** the same procedure on their mean-spectrum inputs, so the curves can be compared directly.
- **Optional extension:** retrain PSNet on the top-10 windows only, as a multispectral feasibility check (E5b in [05 §8](05-evaluation-protocol.md#8-experiments)).

## 10. microNIR variant

| Item | HSI | microNIR |
|---|---|---|
| Instances per patty | 1,796–3,033 pixels | 5 scans |
| Signal | reflectance | absorbance (0–1) |
| Bands | 224 (1000–1700 nm) | 125 (908–1676 nm) |
| SG window | 15 (≈ 47 nm) | 7 (≈ 43 nm) |
| Instances per patty per epoch | 256 sampled | 256 drawn with replacement from the 5 scans ([ADR-0012](adr/0012-equal-optimisation-budget.md)) |
| Binning augmentation | b ∈ {2, 4} | b = 2 |
| Aggregation | mean probabilities, median level | same, over 5 scans |

The reference study averaged the 5 scans **before** modelling. The baselines are run both ways ([05 §6](05-evaluation-protocol.md#6-baselines-reference-models)).

## 11. Hyperparameters

The defaults are fixed **before** the outer folds are evaluated. Primary results (P1) use the defaults. The sensitivity analysis (E4) may vary them, but only inside the inner validation loop.

| Name | Default | Sensitivity range (E4) |
|---|---|---|
| `pixels_per_patty` | 256 | 128, 512 |
| `batch_size` | 512 | — |
| `lr` | 2e-3 | 1e-3, 4e-3 |
| `weight_decay` | 1e-4 | 1e-5, 1e-3 |
| `dropout` | 0.3 | 0.1, 0.5 |
| `label_smoothing` | 0.05 | 0, 0.1 |
| `level_loss_weight` (λ) | 0.5 | 0.25, 1.0 |
| `huber_delta` | 1.0 | — |
| `sg_window` | 15 / 7 | 11, 21 (HSI) |
| `max_epochs`, `patience` | 60, 10 | — |
| `width` (channels of b1–b4) | 32-32-64-128-128 | half, double |

## 12. Final model

The final model is trained on **all 240 patties** with no validation split. Its epoch count is the median best epoch over the P1 folds. It is the delivered model and is used for demonstration maps. **Its performance estimate is the P1 result.** No separate number exists for it.

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Weak pixel labels: many pixels of a 1 % patty look like pure beef | Patty-level aggregation; level by regression; per-cell metrics expose the limit of detection |
| Acquisition-day confound | SNV + derivative; tilt and shift augmentation; E0 audit; P3 leave-one-day-out; mandatory caveat ([ADR-0003](adr/0003-acquisition-day-confound.md)) |
| Overfitting with 240 patties | ≈ 0.1 M parameters, dropout, weight decay, label smoothing, augmentation; early stopping on patty-level loss |
| PP vs CP confusion (both legumes); C and CP overlapping in the reference PCA | Per-class confusion and sensitivity reporting; channel ablation (E4) |
| Patty-size bias (more pixels, more weight) | Fixed `k` pixels per patty per epoch |
| A single seed giving a lucky result | 5 × 5 repeated CV; seeds derived per fold; results reported as mean ± SD with CIs |

## 14. Instrument fusion

**Why fuse:** both instruments measured the **same 240 patties on the same face**. They are complementary: a point device that averages a large spot, and an imaging device that resolves pixels, so their errors are likely to be partly independent. The reference study compared the instruments but never combined them. Its microNIR results were the stronger ones: 98.61 % for T1 and > 94 % in the hierarchy, against 97.42 % and > 83 % for HSI. The decision is recorded in [ADR-0006](adr/0006-late-fusion-of-instruments.md).

**Rule:** fusion is **late fusion at the patty level** of two runs that used identical splits (their `splits.json` hashes must match). For each patty:

```
p_fused        = w · p_HSI + (1 − w) · p_mNIR                    # type probabilities, (4,)
level_fused[k] = w · ŷ_HSI[k] + (1 − w) · ŷ_mNIR[k],  k ∈ {PP, SP, CP}
```

The decisions (T0–T3) then follow [§7](#7-inference-and-patty-decisions) applied to `p_fused` and `level_fused`.

| Variant | Weight `w` |
|---|---|
| **Primary** | `w = 0.5`, with no tuning |
| Tuned | `w ∈ {0.25, 0.5, 0.75}`, chosen per fold by the log-loss of the fused type probabilities on the fold's inner-validation patties. Both runs predict the same inner-validation patties, because the inner split depends only on the fold. |

**Applied the same way to the baselines** (B1-HSI ⊕ B1-mNIR and B3 levels), so the comparison stays fair.

**Not in scope yet:** early fusion (concatenated spectra) and mid-level fusion (concatenated embeddings) are future work. They need a model with two input sources.

**Practical note:** fused results require both instruments at inspection time. The report must state this.

## 15. Improvement ladder rungs

The ladder's governance (trigger, stop rule, confirmation) is defined in [05 §12](05-evaluation-protocol.md#12-improvement-ladder). These are the technical definitions, and they are fixed now.

**R1 — Seed ensemble**

- Train `M = 5` PSNets per fold, with seeds `seed_fold + 100 · m` (m = 1…5), on the same inner split.
- **Type:** patty type probabilities are averaged over the members.
- **Level:** the patty level is the mean of the members' patty-level medians.

**R2 — Binned test-time inference**

- **Grouping:** for each test patty, randomly permute its pixels and split them into consecutive groups of 4. The last group may be smaller.
- **Input:** each group's mean reflectance spectrum is one input. This matches the binning augmentation of [§6](#6-training).
- **Aggregation:** group outputs are aggregated as in [§7](#7-inference-and-patty-decisions).
- **Repeats:** this is done for 4 seeded permutations, and their patty outputs are averaged.

**R3 — Attention pooling head (multiple-instance learning)**

- **Starting point:** the trained encoder of the first R1 member. Members 2–5 keep the inference of R3's base configuration: the better of R1 and R2 by inner-validation balanced accuracy ([ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md), [ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md)).
- **Pooling:** encoder pixel embeddings `hᵢ` are pooled with gated attention (Ilse et al., 2018):
  `aᵢ = softmaxᵢ(wᵀ(tanh(V hᵢ) ⊙ sigmoid(U hᵢ)))`, `h_bag = Σ aᵢ hᵢ`, with `V, U ∈ ℝ^{32×64}`.
  `h_bag` feeds the same two heads.
- **Bags and loss:** a bag is 256 random pixels of one patty, redrawn every epoch, with 8 bags per patty per epoch. The loss is that of [§5](#5-targets-and-loss) at bag level.
- **Optimisation:** the encoder is fine-tuned at lr 5e-4 and the heads at 2e-3, for at most 20 epochs. Early stopping (patience 5) uses the patty-level loss on inner validation.
- **Inference:** a test patty is one bag of all its pixels.
- **Maps:** the attention weights `aᵢ` are an extra map layer.

**R4 — Stacking with the reference model**

- **Type:** `p = w · p_PSNet + (1 − w) · p_B1`.
- **Level:** `ŷ[k] = w · ŷ_PSNet[k] + (1 − w) · ŷ_B3[k]`.
- **Choosing `w`:** `w ∈ {0, 0.25, 0.5, 0.75, 1}` per fold, by inner-validation log-loss on calibrated probabilities (B1 is temperature-calibrated). Ties prefer 0.5, then the weight closest to it. PSNet is the best configuration of R1–R3 by inner-validation balanced accuracy ([ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md), [ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md)). For this choice, B1 and B3 are refitted on the fold's inner-train patties, so that they predict the inner-validation patties out-of-sample. The outer prediction uses B1 and B3 fitted on the full outer-training set.

## 16. Level-class variant (PSNet-19)

PSNet-19 names the protein type **and** the exact level of a patty. The decision and its limits are recorded in [ADR-0018](adr/0018-level-classes-psnet19.md). Preset: `configs/psnet19_hsi.yaml`.

**Classes.** 4 protein types; pea, soybean and chickpea have 6 level classes each (1–6 %), and the control is always 0 %. That gives 1 + 3 × 6 = **19 classes**, which are the cells of [05 §2](05-evaluation-protocol.md#2-ground-truth).

```
64-d embedding
  ├─ type head  → 4 logits          p(type)
  └─ level head → 3 × 6 logits      p(level | type) for PP, SP, CP
p(control) = p(C)        p(protein, level) = p(protein) · p(level | protein)
```

| Item | Primary PSNet | PSNet-19 |
|---|---|---|
| `training.level_output` | `regression` | `classes` |
| Level head | Linear(64→3), % w/w | Linear(64→18), read as 3 × 6 logits |
| Parameters | 107,879 | 108,854 |
| Level loss | masked Huber | cross-entropy of the true protein's level class, 0 for controls, averaged over the batch |
| `level_loss_weight` (λ) | 0.5 | 1.0 |
| Everything else ([§3](#3-input-pipeline), [§4](#4-network-architecture), [§6](#6-training)) | — | identical |

**Loss.** `L = CE_ls(type) + λ · (1/B) Σ CE_ls(level | true protein)`. With λ = 1 and no smoothing this is the negative log-likelihood of the 19 classes. Early stopping uses the same sum on the patty-level probabilities of the inner-validation patties, without smoothing.

**Patty decision**

| Output | Rule |
|---|---|
| Type (T1) | `t̂ = argmax` of the mean pixel type probabilities, as in [§7](#7-inference-and-patty-decisions) |
| Level class (T2, T4) | `argmax` of the mean pixel level probabilities of `t̂`; 0 for the control |
| Compliance (T3) | level class 1–3 → `<=3%`; 4–6 → `>3%` |
| Pixel level, for maps | the expected level `Σ k · p(k | type)`, a continuous value |

**Training log.** For every epoch: `train_loss`, `train_type_loss`, `train_level_loss`, `val_loss`, `val_type_loss`, `val_level_loss`, and the inner-validation accuracies `val_type_accuracy` (balanced, 4 classes), `val_level_accuracy` (6 classes, true protein known) and `val_cell_accuracy` (balanced, 19 classes). The primary PSNet logs the same columns, with its Huber loss as the level part.

## 17. Combined model and level distance loss

Both are defined in [ADR-0019](adr/0019-combined-type-and-level-models.md) and are exploratory.

**Combined model.** B1 ([05 §6](05-evaluation-protocol.md#6-baselines-reference-models)) gives the type `t̂` and its probabilities. PSNet-19 gives the level: the `argmax` of its mean pixel level probabilities for `t̂`. The control has level 0. Nothing is fitted to combine them. The run is made by `combine --type-run <B1 run> --level-run <PSNet-19 run>`.

**Level distance loss.** `training.level_distance_weight` (μ) adds a term that grows with the size of a level mistake:

`L_level = CE_ls(level | true protein) + μ · Σ_k (F_k − 1[k ≥ y])²`, with `F_k = Σ_{j ≤ k} p(level = j | true protein)`

| Confident mistake | Cross-entropy | Distance term |
|---|---|---|
| none | 0 | 0 |
| one level | same for every wrong level | 1 |
| three levels | same for every wrong level | 3 |

Presets: `psnet19_hsi.yaml` (μ = 0), `psnet19_hsi_d1.yaml` (μ = 1) and `psnet19_hsi_d4.yaml` (μ = 4). `combine` accepts several level runs and keeps the one with the best inner-validation T4 balanced accuracy.

**Steering by B3** ([ADR-0020](adr/0020-level-steered-by-b3.md)). B3's regressed level `ŷ` for the protein B1 named can steer PSNet-19's level classes: `p*(k) ∝ p(k | protein) · exp(−(k − ŷ)² / (2 s²))`. The level is the `argmax` of `p*`. The width `s` is one number for all folds, chosen on P1 inner validation: **s = 1.5 % w/w**. Use `combine … --level-width inner` to choose it, or `--level-width 1.5` to fix it.
