# 05 — Evaluation protocol

## 1. Principles

1. **The patty is the unit of analysis.** Every split, every metric and every statistical test operates on patties ([ADR-0002](adr/0002-patty-is-the-unit-of-analysis.md)).
2. **Same splits for every model.** PSNet and all baselines are evaluated on identical, saved splits.
3. **Nothing data-dependent is fit outside the training patties of a fold.** This covers scaling, PCA, PLS, standardisation statistics, number of components and early stopping.
4. **Repeat, don't cherry-pick.** Repeated CV replaces one random split. Pre-processing and hyperparameters are fixed a priori.
5. **Stress-test the confound.** Every headline number has a leave-one-day-out counterpart ([ADR-0003](adr/0003-acquisition-day-confound.md)).
6. **Pre-register.** The hypotheses and decision rules in [§9](#9-pre-registered-hypotheses-and-decision-rules) are fixed before PSNet is first evaluated on outer folds.

## 2. Ground truth

The ground truth comes from the sample catalogue ([02 §4](02-dataset.md#4-sample-code)):

- **Protein type:** `t ∈ {C, PP, SP, CP}`, encoded as 0–3 in that order everywhere.
- **Level:** `y ∈ {0, …, 6}` % w/w.
- **Compliance:** `C` if `t = C`; `<=3%` if `y ≤ 3`; `>3%` if `y ≥ 4`.
- **Cell:** `"{label}-{level}"`, giving 19 cells: `C-0` and 18 protein cells.

## 3. What is predicted

- **Per patty, the model outputs:**
  - the T1 type and the 4 class probabilities;
  - the T2 level;
  - the derived T0 and T3;
  - the T4 cell: type and level class together (PSNet-19, [ADR-0018](adr/0018-level-classes-psnet19.md)).
- **What is measured:** all metrics are computed from these patty outputs. Pixel-level numbers are descriptive only.

## 4. Split protocols

| ID | Name | Outer folds | Test patties per fold | Purpose |
|---|---|---|---|---|
| **P1** | Repeated stratified 5-fold CV, 5 repeats | 25 | 48 (12 C + 2 per protein cell) | **Primary** estimate and model comparison |
| **P2** | Paper-comparable 70:30 split, 10 seeds | 10 | 72 (18 C + 3 per protein cell) | Comparability with the reference study, and split variance |
| **P3** | Leave-one-day-out | 8 | 29–34 (one day folder) | Robustness to the acquisition-day confound |

- **Stratification:** P1 and P2 stratify on the **cell** label. P1 uses `StratifiedKFold(5, shuffle=True, random_state=repeat)` on the 240-row patty table, with repeats 0–4. P2 uses seeds 0–9. Seed 0 of P2 is also reported alone as the "single split" number.
- **P3 class coverage:** every P3 fold still trains on all four classes ([02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound)). The split code **must** assert this.
- **P3 level caveat:** level metrics (T2, T3) under P3 involve extrapolation for some days, for example `250122` holds all of PP-1 and PP-2. They are reported with that caveat.
- **Inner validation** (PSNet early stopping, baseline component selection):
  - PSNet holds out 24 inner-validation patties (1 per protein cell + 6 C). Under P3, where cells may be missing, it holds out 15 % of the training patties stratified by the available cells.
  - Baselines use stratified inner 5-fold CV on the outer-training patties.

**Invariants.** These are enforced in code and covered by tests:

- **I1.** Inner-train, inner-validation and test are disjoint sets of patty codes within every fold.
- **I2.** Splits are generated from the catalogue only. They are saved as `splits.json` together with the catalogue hash, and loaded, never regenerated, by every model run.
- **I3.** For microNIR, the 5 scans of a patty always travel together.
- **I4.** Fitted statistics are recomputed per fold. No cached statistic may cross folds.

## 5. Metrics

**T1 (protein type)**

- Overall accuracy (%CC), **balanced accuracy (primary)** and macro-F1.
- Per class, one-vs-rest: sensitivity `TP/(TP+FN)` and specificity `TN/(TN+FP)`. These are the reference study's metrics.
- Confusion matrix, both counts and row-normalised.
- Log-loss of the patty probabilities, as a calibration check.
- Per-cell accuracy.

**T0 (detection)**

- Sensitivity, i.e. adulterated patties detected.
- Specificity, i.e. controls correctly accepted.
- **Sensitivity per level 1–6 %.** This is the detection-limit curve.

**T2 (level)**, computed over protein patties in two variants:

- *Conditional*: patties whose type was predicted correctly.
- *End-to-end*: all protein patties, using the level read from the predicted type.

For each variant we report RMSE, MAE, bias and R², plus RPD = SD(y)/RMSE. Results are given per protein and pooled, with predicted-vs-reference scatter plots.

**T3 (compliance)**

- Accuracy and macro-F1.
- Sensitivity and specificity with `>3%` as the positive (illegal) class.
- **False-accusation rate**: the share of `C` and `<=3%` patties labelled `>3%`.
- 3 × 3 confusion matrix.

**T4 (cell: type and level class)**

T4 has 19 classes: `C-0` and the 18 protein × level cells ([ADR-0018](adr/0018-level-classes-psnet19.md)). A patty is correct only if its type **and** its level (1–6 %) are both right. Regressed levels are rounded to the nearest class, so every model gets a T4 score.

- `t4_balanced_accuracy` (**headline**): mean recall over the 19 cells. Chance is 5.3 %.
- `t4_accuracy` and `t4_macro_f1`. Plain accuracy is higher, because a quarter of the patties are controls.
- `t4_se_<cell>`: recall per cell.
- `t4_level_accuracy`, also per protein: the level class alone, read from the output of the true protein, so typing errors do not count. Chance is 16.7 %.
- `t4_level_within_1`: the same, counting errors of one level (1 % w/w) as correct.
- `t4_log_loss`, for models with level-class probabilities.

**Comparability metrics**

These mirror how the reference study reports results ([§11](#11-targets-against-the-published-results)):

- **Within-protein compliance accuracy:** among patties of true protein *p*, the accuracy of the `<=3%` vs `>3%` decision. This is the equivalent of the reference hierarchy's node 2.
- **Per-protein T3 accuracy:** T3 accuracy restricted to C plus the patties of protein *p*. This is the equivalent of the reference per-protein models (Tables 3–4 of the article).
- **Joint accuracy:** type and compliance both correct, over 7 classes: C, and PP / SP / CP × `<=3%` / `>3%`.

**Pixel level (descriptive only)**

- Pixel accuracy.
- Distribution of pixel class fractions per cell.

## 6. Baselines (reference models)

These reproduce the reference study's models in Python ([ADR-0004](adr/0004-python-stack.md)).

- **Input:** the patty mean spectra (`hsAllrec`, 224 bands).
- **Pre-processing:** fixed a priori to the configurations the reference study reported for HSI. There is no per-fold search over pre-processing.
- **Fairness note:** these configurations were already selected on this very dataset by its authors, which slightly favours the baselines. We accept that.

| ID | Task | Pipeline | Tuned in inner CV |
|---|---|---|---|
| **B1** | T1 | SG 2nd derivative (w = 15, p = 2) → SNV → mean centring → PLS-DA: `PLSRegression(scale=False)` on one-hot Y, predict argmax; probabilities `softmax(scores / T)` with `T` fitted on inner-CV out-of-fold scores of the training patties ([ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md)) | LV 1–20, max balanced accuracy, ties → fewer LV |
| **B2** | T1 | SG 1st derivative (w = 15, p = 2) → mean centring → PCA → LDA | PCs 1–20 |
| **B3** | T2 | Per protein *p*: SG 1st derivative → mean centring → PLSR trained on protein-*p* patties and controls (levels 0–6) | LV 1–20, min RMSE |
| **RH** | T1 and T3 | Reference hierarchy. Node 1 = B2. Node 2 = per-protein PLS-DA `<=3%` vs `>3%` (1st derivative + MC). Level, for T2, from B3. | as above |

- **PLS-DA decision rule:** argmax of Ŷ, instead of PLS_Toolbox's probability-of-membership rule. The difference is noted in reports.
- **microNIR baselines:** the same pipelines, run (a) on the patty-averaged spectrum, as in the paper, and (b) on each scan, with predictions averaged per patty.

**M5 implementation:** `configs/baseline_hsi.yaml` runs B1+B3, B2+B3 and RH+B3
on cached HSI means. `evaluate --protocol p1` (or `p2`, `p3`) loads shared saved
folds. B3 supplies levels for every classifier; it has no standalone type head.
Component-selection scores and patty memberships are saved in `fit_details/`.
RH's binary compliance outputs are recorded separately from regressed levels.
The sparse-cell CV rule, PLS score conversion and validation refit policy are
fixed in [ADR-0009](adr/0009-baseline-selection-and-hierarchy.md).

## 7. Statistics

**Point estimates and spread**

- For each repeat `r`, the out-of-fold predictions of its 5 folds are pooled, so every patty is predicted exactly once. A metric `M_r` is computed on that pool.
- We report the **mean ± SD over the 5 repeats**.

**Confidence intervals**

- 95 % CIs come from a **cluster bootstrap over patties** on the predictions pooled across repeats.
- Each draw resamples 240 patties, stratified by cell, and keeps all of each patty's predictions. B = 2,000 draws, percentile intervals.

**Model comparison under P1**

- **Corrected resampled t-test** (Nadeau & Bengio, 2003), on per-fold differences `d` in balanced accuracy over the 25 folds:
  `t = mean(d) / sqrt((1/25 + n_test/n_train) · var(d))`, with `n_test/n_train = 48/192` and df = 24.
- **McNemar's exact test** on the T1 correctness of the repeat-0 pooled predictions.
- Holm correction over the hypothesis family H1–H5.

**Label-permutation control (E7)**

- Permute the patty labels across patties, keeping the splits, and rerun B1 and PSNet on P1 repeat 0.
- Balanced accuracy must stay within chance (25 % ± 7 pp). Anything higher signals leakage and blocks all reporting.

For B1, run `python -m data_in_beef evaluate --config configs/baseline_hsi.yaml
--protocol p1 --permutation-control`. This preserves P1 repeat-0 patty membership
and records the seed-0 donor-code mapping in `permuted_labels.json`. It uses
paired permuted protein/level labels for both fitting and evaluation. E7 for
PSNet remains part of M6.

## 8. Experiments

| ID | Name | Models | Protocols | Main outputs |
|---|---|---|---|---|
| **E0** | Confound audit | PLS-DA probes | probe CV | 1) White-reference drift per day (`White-profile.mat`). 2) **Day probe**: classify `250131_01` vs `250205` controls (29 vs 29) from mean spectra; 5 × 5 CV accuracy and AUC; 1,000-permutation p-value; raw and B1 pre-processing. 3) PCA score plots coloured by day for the multi-day cells `C-0`, `SP-4`, `CP-1`. |
| **E1** | Baselines | B1, B2, B3, RH | P1, P2, P3 | Full metric set. **Gate:** B1/B2 T1 accuracy under P2 must land near the paper's 85–97 %. Below 80 %, stop and debug the pipeline before E2. |
| **E2** | PSNet | PSNet | P1, P2 | Full metric set; out-of-fold predictions saved for maps |
| **E3** | Day robustness | PSNet, B1, B2, RH | P3 | Per-day and overall metrics; the gap `M(P1) − M(P3)` per model |
| **E4** | Ablations and sensitivity | PSNet variants | P1 | A1 **mean-spectrum PSNet** (same network trained on patty means, augmented by means of random 50 % pixel subsets): do pixels help? A2 no augmentation. A3 single input channel (SNV only, SG1 only). A4 single-task heads. A5 aggregation (mean probabilities vs majority vote vs mean logits). S1 hyperparameter sensitivity ([04 §11](04-method-psnet.md#11-hyperparameters)), inner loop only. |
| **E5** | Interpretation | PSNet, B1 | P1 repeat 0 | E5a band-importance curves. E5b optional top-10-window retrain. E5c out-of-fold chemical maps for all 240 patties. |
| **E6** | microNIR | PSNet-mNIR, B1, B2, RH | P1, P3 | Instrument comparison on identical patties and splits |
| **E7** | Permutation control | PSNet, B1 | P1 repeat 0 | Chance-level check ([§7](#7-statistics)) |
| **E8** | Instrument fusion | PSNet-HSI ⊕ PSNet-mNIR; B1-HSI ⊕ B1-mNIR | P1, P2, P3 | Late fusion of patty probabilities and levels ([04 §14](04-method-psnet.md#14-instrument-fusion)); H5 |
| **E9** | Improvement ladder (conditional) | PSNet rungs R1–R4 | P1, P2, then confirmation repeats | Run only if a target of [§11](#11-targets-against-the-published-results) or H1 is missed ([§12](#12-improvement-ladder)) |
| **E10** | Level classes (exploratory) | PSNet-19 | P1, P2, P3, and E7 on P1 repeat 0 | T4 over 19 classes against the primary PSNet and B1+B3; loss and validation diagrams ([04 §16](04-method-psnet.md#16-level-class-variant-psnet-19)) |
| **E11** | Combined model and level distance loss (exploratory) | B1 type + PSNet-19 level, μ ∈ {0, 1, 4} | P1 for every μ; P2, P3 and E7 for the chosen one | Does B1's type repair PSNet-19's weak cells, and does a distance-aware level loss help? μ is chosen on inner validation ([04 §17](04-method-psnet.md#17-combined-model-and-level-distance-loss)) |

**Order of execution:** E0 → E1 (gate) → E7 → E2 → E3 → E4 → E5 → E6 → E8 → E9 (only if triggered).

**E0 implementation details:** [ADR-0008](adr/0008-fixed-confound-audit-probe.md)
fixes the day probe at two PLS components before inspecting results. Accuracy
and AUC are computed from pooled out-of-fold predictions per repeat. The
permutation statistic is mean repeat accuracy, with the add-one p-value.
Observed and permuted labels and stratified folds are saved before fitting and
shared by RAW and B1. PCA is descriptive only. Run with
`python -m data_in_beef audit --config configs/audit.yaml` after building the cache.

## 9. Pre-registered hypotheses and decision rules

| ID | Hypothesis | Test |
|---|---|---|
| **H1** (primary) | Under P1, PSNet's T1 balanced accuracy exceeds the better of B1/B2 by ≥ 2 pp | corrected t-test, one-sided, Holm-adjusted α = 0.05 |
| **H2** | Under P1, PSNet's T3 macro-F1 is non-inferior to RH (margin 1 pp) | bootstrap CI of the difference > −1 pp |
| **H3** | PSNet's P1 → P3 drop in T1 balanced accuracy ≤ the drop of the best baseline | bootstrap CI of the difference of drops |
| **H4** | Under P1, PSNet's T0 sensitivity on 1 % patties is ≥ 0.80 | Wilson 95 % CI lower bound reported |
| **H5** | Under P1, fused PSNet (HSI ⊕ microNIR) has a higher T1 balanced accuracy than the better single-instrument PSNet | corrected t-test, one-sided, Holm-adjusted α = 0.05 |

| Outcome | Decision |
|---|---|
| H1 ✔ and H3 ✔ | PSNet is the recommended model |
| H1 ✔, H3 ✘ | PSNet's advantage may be day-driven. Report both; recommend the model with the higher **P3** balanced accuracy. |
| H1 ✘ | Say so plainly. Recommend the best baseline for T1. PSNet remains the map model only if its P1 balanced accuracy is within 2 pp of the best baseline. |
| E0 day probe accuracy ≥ 0.80 with p < 0.01 | Every P1/P2 headline number must be shown next to its P3 number, in the same table |
| E7 above chance | Stop: there is a leakage bug. No results may be reported until it is fixed. |
| Claiming "better than the published results" | Allowed only under the claim rules of [§11](#11-targets-against-the-published-results) |
| A target of §11 or H1 missed | Climb the improvement ladder of [§12](#12-improvement-ladder); never tune on test folds |

## 10. Reporting

Every evaluation run writes machine-readable outputs ([06 §7](06-software-architecture.md#7-run-directory-and-output-files)). The final report is built from them by `report`, never by hand.

`full-run` builds the full report as the immutable run directory `runs/full-report-<tag>/` and copies it, with every figure and table, into a new folder under `outputs/`. Only the final report of M10 is copied into `documentation/results/` ([ADR-0013](adr/0013-end-to-end-pipeline-outputs-and-menu.md)).

**Required tables**

- **A. Headline:** one row per model. Columns:
  - T1 balanced accuracy under P1 (mean ± SD, CI);
  - T1 accuracy under P2 (seed 0, and mean ± SD over seeds);
  - T1 balanced accuracy under P3;
  - T2 RMSE under P1;
  - T3 macro-F1 under P1;
  - T0 sensitivity at 1 %.
- **B.** T1 per-class sensitivity and specificity (P1).
- **C.** Per-cell accuracy (19 cells).
- **D.** Per-day P3 results.
- **E.** Ablations.
- **F.** Hypothesis tests with p-values and decisions.
- **G.** Published results vs ours: targets G1–G8 with met / not met ([§11](#11-targets-against-the-published-results)).
- **H.** Improvement-ladder log: every rung run, its results, and the confirmation numbers ([§12](#12-improvement-ladder)). Only if E9 was triggered.
- **I.** Exact levels (T4) of PSNet, B1+B3, PSNet-19 and the combined model, for P1–P3. Exploratory; only when the run includes the combined model ([ADR-0021](adr/0021-combined-model-in-the-full-run.md)).

**Required figures**

- Confusion matrices (T1, T3).
- Level scatter (T2).
- Detection-limit curve (T0 sensitivity vs level).
- P3 per-day bars.
- E0 day-probe PCA.
- Band importance.
- Contact sheet of chemical maps.
- Loss and validation diagrams of every trained network: `loss.png` (total, type and level loss), `validation.png` (accuracy per epoch) and `loss_per_fit.png`. A median over fits is drawn only while at least half of the fits are still training.
- For PSNet-19: the 19 × 19 confusion matrix and the level confusion matrix per protein.

**Required caveat**, verbatim in every results summary:

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 11. Targets against the published results

The project goal is to **beat the reference study** (León-Ecay et al., *Food Control* 181, 2026). Its test results come from **one** random 70:30 split, reported for the best pre-processing per model. Our closest equivalent is P2. We judge the targets on the **mean over the 10 P2 seeds**, which is stricter than a single split. The published numbers below are copied from the article (Tables 2–5 and text).

| ID | Task, measured as | Instrument | Published best (test) | Target (P2, mean of 10 seeds) |
|---|---|---|---|---|
| G1 | T1 type: accuracy | HSI | 97.42 % (PLS-DA, 2nd der + SNV + MC); LDA 94.64 % | **≥ 97.4 %** |
| G2 | T1 type: accuracy | microNIR | 98.61 % (PLS-DA); LDA 97.42–97.72 % | **≥ 98.6 %** |
| G3 | Within-protein compliance (hierarchy node 2) | HSI | PP 100 %, SP 83.34 %, CP 88.89 % | **≥ 95 %** for every protein |
| G4 | Within-protein compliance (hierarchy node 2) | microNIR | PP 94.44 %, SP 94.44 %, CP 100 % | **≥ 95 %** for every protein |
| G5 | Per-protein T3 (C, `<=3%`, `>3%`) | HSI | 100 % for PP, SP and CP (LDA, best pre-processing) | **≥ 97 %** for every protein |
| G6 | Per-protein T3 (C, `<=3%`, `>3%`) | microNIR | > 89.42 % overall; LDA 100 % for SP and CP | **≥ 97 %** for every protein |
| G7 | T2 level: RMSE, RPD | both | not reported | new result; aim RPD ≥ 3 (an aim: reported, never a ladder trigger; [ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md)) |
| G8 | T0 sensitivity on 1 % patties | both | "1 % detectable", with no per-level figure | **≥ 0.80** (H4); aim ≥ 0.95 |

**How the targets were set:**

- **Where the article reports 100 %, it can only be matched, not beaten.** G5 and G6 allow on average at most one error among the 36 P2 test patties of C plus that protein. That is the most a lucky single split can hide.
- **G3 and G4 aim for a clear gain** where the reference hierarchy was weakest (SP and CP on HSI).
- **With fusion:** if instrument fusion (E8) is used, its result counts against the better of the HSI and microNIR targets.

**Claim rules:**

1. **"Matches the published results"** for an instrument: every applicable target among G1–G6 is met.
2. **"Better than the published method"**: H1 holds (PSNet beats the *reproduced* reference models on identical P1 splits) **and** G1, or G2 for microNIR, is met.
3. **Every claim shows P3 alongside:** it reports the leave-one-day-out (P3) number next to it, and carries the caveat of [§10](#10-reporting).
4. **Published numbers are quoted exactly as printed.** They are never re-derived or re-interpreted.

## 12. Improvement ladder

**When it is used:** if PSNet misses a target of §11 or H1, it may be improved **only** by the rungs below.

**What is fixed now:** the rungs, their order, and every rule. All of this is set before any PSNet result exists, so improvement cannot turn into tuning on test patties. The technical definitions are in [04 §15](04-method-psnet.md#15-improvement-ladder-rungs), and the rationale is in [ADR-0007](adr/0007-pre-declared-improvement-ladder.md).

| Rung | Change | What is chosen, and on what |
|---|---|---|
| R1 | **Seed ensemble**: 5 PSNets per fold, outputs averaged | nothing (fixed at 5 members) |
| R2 | **Binned test-time inference**: predict on means of 4 random pixels, averaged over 4 draws | nothing |
| R3 | **Attention pooling head** (multiple-instance learning) fine-tuned on the PSNet encoder | early stopping on inner validation only |
| R4 | **Stacking with the reference model**: `w · PSNet + (1 − w) · B1/B3` | `w ∈ {0, 0.25, 0.5, 0.75, 1}`, per fold, by inner-validation log-loss on calibrated B1 probabilities (ADR-0014) |

**Rules:**

1. **Trigger.** A rung is run only if the best configuration so far misses at least one target of §11 (aims excluded) or H1. Each rung extends the best configuration so far, not simply the rung before it ([ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md)). "Best" means the highest inner-validation T1 balanced accuracy, averaged over the rung's P1 and P2 runs and chosen per instrument; log-loss breaks exact ties only ([ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md)).
2. **Stop.** Stop at the first rung that meets all targets. Never climb further "to see if it gets better". If all four rungs run and the best configuration still misses a target, the ladder is **exhausted**. Nothing is selected or confirmed, and the primary results remain the headline ([ADR-0014](adr/0014-ladder-revision-and-calibrated-stacking.md)).
3. **Report everything.** Every rung that was run is reported in Table H, including those that did not help.
4. **No test peeking.** No choice inside a rung may use outer test patties.
5. **Confirmation.** Choosing the rung uses outer-fold results, so the selected configuration is re-evaluated on **fresh repeats**: P1 repeats 5–9 and P2 seeds 10–19.
   - The headline numbers come from these confirmation runs.
   - The report states how many rungs were tried.
   - Because the patties are the same, this limits but cannot remove selection bias. The report says so.
6. **Instrument fusion (E8) is not a rung.** It is always run and reported as its own experiment.

## 13. M5 baseline results

Completed 2026-12-04 with `configs/baseline_hsi.yaml` and the selection rules of
ADR-0009. The generated review is
`runs/20261204-200345_baseline-review_m5/baseline_report.md`; its `run_manifest.json`
lists all nine E1 runs and the E7 control. Every run has a `DONE` marker.

| Model | P1 T1 balanced accuracy (mean ± SD) | P2 T1 accuracy | P3 T1 balanced accuracy | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---:|---:|---:|---:|---:|
| B1+B3 | 98.00% ± 0.54 pp | 98.06% | 40.42% | 0.597 | 0.9607 |
| B2+B3 | 95.50% ± 0.54 pp | 96.81% | 41.25% | 0.596 | 0.9605 |
| RH+B3 | 95.50% ± 0.54 pp | 96.81% | 41.25% | 0.596 | 0.9502 |

P1 uses five repeats of five-fold CV, P2 averages ten seeds, and P3 pools all
eight held-out days. Run `metrics.json` files contain 2,000-draw cluster-bootstrap
intervals; `p3_per_day.csv` in the review contains per-day results. The B1 P2
accuracy gate passes. B1's permuted-label balanced accuracy is **24.17%**,
within the required 18–32% range, so E7 also passes. The large P1-to-P3 decline
limits interpretation of the high random-split accuracies. P3 level and
compliance scores partly involve extrapolation to levels absent from training.

B3 regressors accompany every classifier; RH uses its binary nodes for compliance
without changing B3 levels. B1 probabilities are uncalibrated softmax transforms
of PLS scores, preserving the specified argmax decision. These differences from
the original toolbox remain part of the baseline reproduction caveat.

To regenerate the M5 review from the recorded runs (choose a new output directory):

```python
import json
from pathlib import Path
from data_in_beef.evaluation.baseline_reporting import write_baseline_review

manifest = Path("runs/20261204-200345_baseline-review_m5/run_manifest.json")
paths = [Path(p) for p in json.loads(manifest.read_text())]
write_baseline_review(paths, Path("runs/m5-review-rebuilt"))
```

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 14. M6 PSNet results

Completed 2026-12-05 using the fixed `configs/psnet_hsi.yaml` settings and
ADR-0010. The review is
`runs/20261205-072000_psnet-review_m6/psnet_report.md`; its manifest identifies
the PSNet P1/P2/E7 runs and matched B1 comparison runs.

| Model | P1 T1 balanced accuracy (mean ± SD) | P2 T1 accuracy | P3 T1 balanced accuracy | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---:|---:|---:|---:|---:|
| PSNet | 85.08% ± 1.16 pp | 84.58% | 18.33% (E3, §15) | 1.135 | 0.8701 |
| B1+B3 | 98.00% ± 0.54 pp | 98.06% | 40.42% | 0.597 | 0.9607 |

PSNet's P1 balanced-accuracy bootstrap interval is 82.08–87.92%. Its P2
accuracy interval is 81.07–88.12%, and P2 level RMSE is 1.184% w/w. P1 pools
out-of-fold predictions within each repeat and averages five repeats; P2
averages ten saved splits. The supplied run metrics retain all task, cell and
uncertainty results.

The E7 permutation control scored **20.00%** balanced accuracy and passed the
predeclared 18–32% gate on exactly the baseline control's saved repeat-0 folds.
The artifact review checked all 40 folds across P1/P2/E7, including 2,160
patty predictions and instance-output files, fitting-code provenance, validation
indices, selected epochs and checkpoint presence.

The fixed PSNet configuration underperforms the reproduced B1 baseline on
P1/P2; these results support no superiority claim. The subsequent M7 P3
result is recorded in §15. Complete the planned ablations and sensitivity
before reviewing the conditional M7b improvement ladder; do not tune
the current configuration using these test results.

To regenerate the review into a new directory:

```python
import json
from pathlib import Path
from data_in_beef.evaluation.psnet_reporting import write_psnet_review

manifest = json.loads(Path("runs/20261205-072000_psnet-review_m6/run_manifest.json").read_text())
write_psnet_review(
    [Path(p) for p in manifest["psnet"]],
    [Path(p) for p in manifest["baselines"]],
    Path("runs/m6-review-rebuilt"),
)
```

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 15. M7 acquisition-day robustness (E3)

Completed 2026-12-05. PSNet used `configs/psnet_hsi_p3.yaml`, which changes
only the protocol allowlist from the fixed M6 settings. All eight saved P3
folds completed in `runs/20261205-073110_psnet-hsi_p3/`. The report command
validated matching data, patty metadata, folds and within-model settings across
eight P1/P3 runs and wrote
`runs/20261205-074200_robustness_e3/robustness_report.md`.

| Model | P1 T1 balanced accuracy | P3 T1 balanced accuracy | Drop (pp) | P3 T2 RMSE (% w/w) | P3 T3 macro-F1 |
|---|---:|---:|---:|---:|---:|
| PSNet | 85.08% | 18.33% | 66.75 | 1.969 | 0.3526 |
| B1+B3 | 98.00% | 40.42% | 57.58 | 1.397 | 0.7051 |
| B2+B3 | 95.50% | 41.25% | 54.25 | 1.400 | 0.6183 |
| RH+B3 | 95.50% | 41.25% | 54.25 | 1.400 | 0.3966 |

P1 averages pooled out-of-fold metrics across five repeats. P3 pools all 240
held-out predictions before calculating its overall metrics. Per-day balanced
accuracy averages recall only over classes present that day; it must not be
averaged to obtain the overall P3 score. The report includes all 32 model/day
rows and C/PP/SP/CP support counts. Control-only days have no T2 RMSE.

PSNet's P3 balanced-accuracy bootstrap interval is 14.17–22.50%. Its observed
P1-to-P3 drop exceeds every baseline's drop. These descriptive results do not
support improved acquisition-day robustness. Formal H3 inference remains in
the full M10 statistical report. A1–A4 ablations and inner-only S1 sensitivity
are still required before M7 is complete or the M7b ladder is considered.

The artifact audit checked eight folds, 240 predictions and 240 instance-output
files, fitting-code provenance, validation indices and selected epochs. All
eight checkpoints loaded on CPU with the restricted tensor loader and contained
finite tensors. Fitting took 613.95 s total (76.74 s mean, 149.27 s maximum).

To regenerate the report into a new directory:

```python
import json
from pathlib import Path
from data_in_beef.cli import main

manifest = Path("runs/20261205-074200_robustness_e3/run_manifest.json")
paths = list(json.loads(manifest.read_text()).values())
raise SystemExit(main([
    "report", *paths, "--section", "robustness", "--out", "runs/e3-review-rebuilt"
]))
```

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 16. M7 aggregation ablation (A5)

Completed 2026-12-05 in `runs/20261205-124308_psnet-aggregation_p1/`, using
`configs/ablations/a5_aggregation.yaml` and the saved M6 P1 checkpoints from
`runs/20261205-010421_psnet-hsi_p1/`. Every checkpoint predicted all of its
held-out pixels once. The three rules used these same outputs and the same
per-protein median levels. No fitting, model selection or checkpoint changes
were performed.

Mean-logit probabilities are softmax of the mean raw logits. Replaying the
checkpoints avoids the information loss of taking logarithms of the stored
float16 probabilities. Majority voting uses pixel argmax counts, with ties
resolved in the fixed C/PP/SP/CP order.

| Aggregation | P1 T1 balanced accuracy | Change from mean (pp) | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---:|---:|---:|---:|
| Mean probabilities | 85.08% | 0.00 | 1.135 | 0.8701 |
| Majority vote | 85.08% | 0.00 | 1.130 | 0.8725 |
| Mean logits | 85.08% | 0.00 | 1.131 | 0.8667 |

Each rule has 1,200 predictions across 25 folds and five repeats. The mean
replay equals the original P1 output numerically, with maximum absolute
difference zero. Majority vote changes 17 type decisions and mean logits
changes 18, despite the identical overall balanced accuracy. The report
retains all three results; these test observations do not select a new default.

The output contains per-rule predictions and bootstrap metrics, saved folds,
the reference configuration, device/data provenance, `replay_checks.json`,
`ablation_summary.csv`, `ablation_report.md` and `DONE`. The balanced-accuracy
intervals are 82.08–87.92% (mean), 82.08–88.00% (vote) and 82.08–88.08% (logits).
A1–A4 and inner-only S1 remain before M7 is complete.

```bash
python -m data_in_beef evaluate --config configs/ablations/a5_aggregation.yaml --protocol p1 --reference-run runs/20261205-010421_psnet-hsi_p1 --device cuda
```

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.


## 17. M7 no-augmentation ablation (A2)

Completed 2026-12-05 in `runs/20261205-133207_psnet-hsi_p1/`, using
`configs/ablations/a2_no_augmentation.yaml`. Relative to the fixed M6 settings,
only `training.augment` and the protocol allowlist change. The augmentation
switch disables pixel binning, baseline tilt, band shift and Gaussian noise.
Balanced sampling, train-only preprocessing, dropout, label smoothing, learning
rate schedule, seeds and saved folds remain fixed.

The matched report is `runs/a2-augmentation-review/ablation_report.md`.
It checks the two runs' configuration, data, device, folds, prediction metadata,
seeds, statistics provenance and fixed validation subsets before writing results.

| Variant | P1 T1 balanced accuracy | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---:|---:|---:|
| Reference, augmentation enabled | 85.08% | 1.135 | 0.8701 |
| A2, no augmentation | 85.75% | 1.129 | 0.8862 |

A2 minus reference balanced accuracy is +0.67 percentage points. A2's bootstrap
interval is 83.00-88.42%. Metrics pool held-out predictions within each repeat
and average five repeats; paired per-repeat changes are retained in the report.
These are descriptive test results, not a basis for choosing a new default.
The original augmentation configuration remains the primary method.

All 25 folds, 1,200 predictions and 1,200 instance-output files passed the
artifact audit. All saved tensors are finite, and every checkpoint's fitted
preprocessing mean and scale match the reference exactly. Fitting took
1,189.71 s total, 47.59 s mean and 130.08 s maximum. The first fold initially
ran at about six seconds per epoch; disabling execution-speed throttling for
that process restored sub-second epochs without changing experiment settings.

```bash
python -m data_in_beef report --section augmentation --out runs/a2-review-rebuilt runs/20261205-010421_psnet-hsi_p1 runs/20261205-133207_psnet-hsi_p1
```

A1, A3, A4 and inner-only S1 sensitivity remain before M7 is complete.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.


## 18. M7 single-channel ablation (A3)

Both P1 evaluations completed on 2026-12-05: SNV-only in
`runs/20261205-174009_psnet-hsi_p1/`, SG1-only in
`runs/20261205-180720_psnet-hsi_p1/`. Each contains 25 folds and 1,200 predictions.
The matched comparison with the primary two-channel P1 run is
`runs/a3-channel-review/ablation_report.md`.

Only channel selection and the protocol allowlist differ from the primary
configuration. SG1 remains the first derivative of the SNV spectrum. All other
layers and training settings are fixed; reducing the stem to one input channel
removes 224 weights (107,655 parameters instead of 107,879).

| Variant | P1 T1 balanced accuracy | Change from reference (pp) | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---:|---:|---:|---:|
| Reference, both channels | 85.08% | 0.00 | 1.135 | 0.8701 |
| SNV only | 83.00% | -2.08 | 1.271 | 0.8382 |
| SG1 only | 84.25% | -0.83 | 1.245 | 0.8631 |

Scores pool held-out predictions within each repeat and average five repeats.
Balanced-accuracy bootstrap intervals are 80.00-85.83% for SNV-only and
81.42-87.08% for SG1-only. The report retains paired per-repeat changes and
all three results. These descriptive comparisons do not select a new default;
the primary method continues to use both channels.

The report validates matching configurations, data, device, folds, prediction
metadata, seeds, statistics provenance and fixed validation subsets. The artifact
audit checked 50 folds and 2,400 prediction/instance-output files across the two
variants. All 50 checkpoints contain finite tensors; their retained-channel
means and scales equal the corresponding reference statistics exactly.

```bash
python -m data_in_beef report --section channels --out runs/a3-review-rebuilt runs/20261205-010421_psnet-hsi_p1 runs/20261205-174009_psnet-hsi_p1 runs/20261205-180720_psnet-hsi_p1
```

A1, A4 and the inner-only S1 sensitivity are reported in [§19](#19-m7-remaining-ablations-a1-a4-and-s1-sensitivity).

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 19. M7 remaining ablations (A1, A4) and S1 sensitivity

**A4, single-task heads.** Both variants completed all 25 P1 folds on 2026-12-05:

- type-only in `runs/20261205-222949_psnet-hsi_p1/`;
- level-only in `runs/20261205-225654_psnet-hsi_p1/`.

Each removes the unused head ([ADR-0011](adr/0011-remaining-experiment-details.md)). Level-only cannot predict the type, so its regression is scored with the known protein type ("oracle type"). The multitask reference is scored the same way for comparison.

| Variant | P1 T1 balanced accuracy | P1 oracle-type T2 RMSE (% w/w) |
|---|---:|---:|
| Multitask reference | 85.08% | 0.901 |
| Type head only | 84.83% | — |
| Level head only | — | 0.937 |

Sharing the encoder costs nothing for T1 and helps the level slightly. The default stays multitask.

**A1, patty-mean training.** The first run (`runs/20261205-222513_psnet-hsi_p1/`, 33.08% balanced accuracy) is **superseded**. With 16 draws per patty and batch 512, it had about five optimiser steps per epoch and stopped at epoch 3 ([ADR-0012](adr/0012-equal-optimisation-budget.md)). The re-run with 256 draws per patty is a `full-run` stage. A confirmation probe on two folds of repeat 0 reached 52%, still far below pixel training.

**S1, inner-validation sensitivity.** `runs/20261205-231514_sensitivity_s1/` fitted all 17 settings of [04 §11](04-method-psnet.md#11-hyperparameters) on the five inner folds of P1 repeat 0. No outer-test patty was read.

- **Metric:** the recorded score is the inner-validation loss used for early stopping (lower is better). The default scored 0.808 ± 0.082 (mean ± SD, 5 folds).
- **λ rows:** the `level_loss_weight` rows are not comparable with the others, because λ scales the loss itself.
- **Other settings:** none moved the mean by more than about one SD. The lowest were label smoothing 0 (0.780), double width (0.779), 512 pixels per patty (0.783) and lr 4e-3 (0.786). The highest was 128 pixels per patty (0.892).
- **Decision:** the defaults stay fixed, as pre-registered.
- **Later runs:** runs made after commit `3c5d447` also record λ-independent scores: type NLL, level Huber loss and T1 balanced accuracy.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 20. M8 interpretation (E5)

**Chemical maps.** `runs/20261205-223917_chemical-maps_e5/` holds an out-of-fold map for each of the 240 patties and a contact sheet for each of the 19 cells. Each map comes from a PSNet HSI P1 checkpoint (`runs/20261205-010421_psnet-hsi_p1/`) that never trained on that patty. The fold provenance is stored in the map manifest and checked by a test. Pixel predictions inherit weak patty labels, so the maps are not validated pixel ground truth. Because H1 failed, they are exploratory ([§22](#22-primary-review-and-improvement-ladder-e9)).

**Band importance.** Occlusion replaced 8-band windows (stride 4) with the training mean, on the held-out patties of the five folds of P1 repeat 0. The runs are:

- PSNet: `runs/20261205-224328_importance-psnet_e5/`
- B1: `runs/20261205-224108_importance-b1_e5/`

| Model | Windows with the largest T1 balanced-accuracy loss (centre, loss in pp) | Largest T2 RMSE increase |
|---|---|---|
| PSNet | 1250 nm (8.8), 1237 nm (8.3), 1162 nm (7.9), 1175 nm (6.7) | 1225–1250 nm |
| B1 (PLS-DA) | 1425 nm (29.6), 1413 nm (26.7), 1175 nm (22.9), 1162 nm (21.7) | 1425, 1237, 1363 nm |

The reference bands are 1019, 1154, 1248, 1378 and 1450 nm.

- Both models use the region just above 1154 nm, and PSNet also uses the 1248 nm band.
- B1 leans most heavily on 1413–1425 nm, between the 1378 and 1450 nm water bands.
- These curves describe the fitted models. With the day confound, they do not prove chemical specificity.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 21. M9 microNIR and fusion (E6, E8)

**microNIR models.** The baselines were run on the 5-scan means (as in the reference study) and on the individual scans, under P1–P3. microNIR PSNet was first run on 2026-12-06 and then corrected by [ADR-0012](adr/0012-equal-optimisation-budget.md). The superseded rows below are kept for transparency; the report must not use them.

| Input | Model | P1 T1 balanced accuracy | P2 T1 accuracy | P3 T1 balanced accuracy | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| means | B1 | 98.17% | 98.47% | 31.25% | 0.641 | 0.9703 |
| means | B2 | 99.67% | 99.17% | 35.83% | 0.608 | 0.9748 |
| means | RH | 99.67% | 99.17% | 35.83% | 0.608 | 0.9785 |
| scans | B1 | 97.75% | 98.06% | 16.25% | 0.749 | 0.9657 |
| scans | B2 | 98.67% | 99.31% | 31.25% | 0.690 | 0.9776 |
| scans | RH | 98.67% | 99.31% | 31.25% | 0.690 | 0.9620 |
| scans | PSNet (ADR-0012) | 96.42% | 97.08% | 34.17% | 0.781 | 0.9519 |
| scans | PSNet, superseded | 38.92% | 37.78% | 1.67% | 3.408 | 0.3153 |
| means | PSNet, superseded | 37.00% | 37.08% | 1.67% | 3.418 | 0.2856 |

The corrected scan runs are:

- P1: `runs/20261206-132906_psnet-micronir_scans_p1/`
- P2: `runs/20261206-140019_psnet-micronir_scans_p2/`
- P3: `runs/20261206-142116_psnet-micronir_scans_p3/`

They were made by `full-run` with the presets of ADR-0012.

- **Against the baselines:** corrected microNIR PSNet trails them by 1.3–3.3 pp in P1. Under P2 it would miss G2 (97.08% against ≥ 98.6%), G4 for SP (92.2%), and G6 for PP and SP (95.8% and 95.3%). The report decides these formally.
- **Under P3:** like every model, it collapses to chance level or below.
- **Not yet available:** the corrected microNIR-mean PSNet, the two PSNet fusion variants and H5 are `full-run` stages still in progress.

**B1 fusion (E8).** This uses equal weights (primary) or inner-tuned weights (variant), from the per-patty probabilities of B1 on HSI means and B1 on microNIR means.

| Model | P1 T1 balanced accuracy | P2 T1 accuracy | P3 T1 balanced accuracy | P2 T2 RMSE (% w/w) | P2 T2 RPD |
|---|---:|---:|---:|---:|---:|
| B1, HSI | 98.00% | 98.06% | 40.42% | 0.577 | 3.08 |
| B1, microNIR means | 98.17% | 98.47% | 31.25% | 0.635 | 2.74 |
| B1 fusion, equal weights | 98.25% | 98.61% | 49.58% | 0.516 | 3.41 |
| B1 fusion, inner weights | 98.25% | 98.75% | 37.92% | 0.546 | 3.21 |

- Equal-weight fusion is the most day-robust result so far, at 49.58% under P3.
- It also gives the best level prediction (RPD 3.41, above the G7 aim of 3).
- Inner-tuned weights do not improve on equal weights.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 22. Primary review and improvement ladder (E9)

`runs/20261206-primary-results-review/` applied the targets of §11 and the hypotheses of §9 to the original fixed models. It was made before ADR-0012: its HSI rows stand, but its microNIR rows, H5 and its ladder trigger used the superseded microNIR PSNet runs. `full-run` recomputes all three.

**HSI targets (PSNet, P2, mean of 10 seeds)**

| Target | Value | Threshold | Met |
|---|---:|---:|---|
| G1 T1 accuracy | 84.58% | ≥ 97.4% | no |
| G3 within-protein compliance PP / SP / CP | 93.33% / 65.56% / 90.00% | ≥ 95% each | no |
| G5 per-protein T3 PP / SP / CP | 97.50% / 77.78% / 93.89% | ≥ 97% each | PP only |
| G7 T2 RPD | 1.47 | aim ≥ 3 | no |
| G8 T0 sensitivity at 1 % | 100% | ≥ 0.80 | yes |

**Hypotheses (HSI, P1)**

| Hypothesis | Estimate | Interval / test | Decision |
|---|---|---|---|
| H1 PSNet beats the better of B1/B2 by ≥ 2 pp | −12.92 pp vs B1 | corrected one-sided t-test, p = 1.00 | not supported |
| H2 T3 non-inferior to RH (margin 1 pp) | −8.02 pp | CI −10.49 to −5.57 pp | not supported |
| H3 P1 → P3 drop no larger than the best baseline's | +9.17 pp larger | CI 2.33 to 16.00 pp | not supported |
| H4 T0 sensitivity at 1 % ≥ 0.80 | 1.00 | Wilson 95% CI 0.887–1.00 (repeat 0, n = 30) | supported |
| H5 fusion beats the better single instrument | — | re-test pending (superseded inputs) | pending |

- **Decision rule (§9, H1 ✘):** B1 (PLS-DA) is the recommended model for protein typing.
- **Maps:** PSNet is 12.9 pp behind the best baseline, so its maps are exploratory only.
- **Reproduced baselines:** in P2 they already reach the published level. B1 on HSI scores 98.06% against the published 97.42%, and B2/RH on microNIR means score 99.17% against 98.61%. These are reproductions of the reference method, not claims about PSNet (§11 claim rules). Under P3, the same baselines fall to 31–41%.

**Ladder.** The ladder is triggered by G1 and H1 on HSI alone, independent of the microNIR correction. R1 (five seeds per fold, outputs averaged) completed for HSI on 2026-12-06:

- P1: `runs/20261206-033713_ladder-r1-hsi_pixels_p1/`
- P2: `runs/20261206-055041_ladder-r1-hsi_pixels_p2/`
- P3: `runs/20261206-063559_ladder-r1-hsi_pixels_p3/`

| HSI model | P1 T1 balanced accuracy | P2 T1 accuracy | P3 T1 balanced accuracy | P1 T2 RMSE (% w/w) | P1 T3 macro-F1 |
|---|---:|---:|---:|---:|---:|
| PSNet, single network | 85.08% | 84.58% | 18.33% | 1.135 | 0.8701 |
| R1, five-seed ensemble | 85.25% | 85.56% | 15.83% | 1.136 | 0.8748 |

- Seed averaging changes nothing that matters, so PSNet's gap is not a variance problem.
- R1 still misses every HSI target that the single network missed. Under P2, SP within-protein compliance is 66.11%.
- R2–R4, the fresh-repeat confirmation (P1 repeats 5–9, P2 seeds 10–19), the final models and the full report (tables A–H) all run inside `full-run`. Its R1 step adopts these three HSI runs and re-runs microNIR R1 with the corrected preset.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 23. Level classes with PSNet-19 (E10)

Completed 2026-12-22 with `configs/psnet19_hsi.yaml` and the rules of [ADR-0018](adr/0018-level-classes-psnet19.md), which were fixed before the first run. The results are exploratory: they do not change H1–H5, the targets or the ladder. The runs were made from an uncommitted working tree on top of `581c07e` (`git_dirty: true`).

- P1: `runs/20261222-113002_psnet19-hsi_p1/`
- E7 control: `runs/20261222-115141_psnet19-hsi-permuted_p1/`
- P2: `runs/20261222-115310_psnet19-hsi_p2/`
- P3: `runs/20261222-120028_psnet19-hsi_p3/`
- Loss, validation and confusion diagrams: `outputs/20261222-120844_psnet19/figures/models/psnet19_hsi/`

**T4: type and level class both right (19 classes, chance 5.3 %)**

All three models use identical folds. The levels of PSNet and B3 are regressed and rounded to the nearest class.

| Model | P1 balanced accuracy | P2 balanced accuracy | P3 balanced accuracy | P1 accuracy |
|---|---:|---:|---:|---:|
| **PSNet-19** | **73.16%** ± 2.23 pp | **70.61%** | 0.70% | 77.92% |
| PSNet (regression) | 46.68% ± 2.15 pp | 45.00% | 0.53% | 56.75% |
| B1+B3 | 67.02% ± 2.01 pp | 68.13% | 11.75% | 73.33% |

**The parts of the decision, P1**

| Metric | PSNet-19 | PSNet | B1+B3 |
|---|---:|---:|---:|
| Protein type (T1), balanced accuracy | 86.17% | 85.08% | **98.00%** |
| Level class, true protein known | **85.89%** | 54.11% | 66.89% |
| Level within ± 1 % w/w, true protein known | 94.78% | 86.11% | **98.89%** |
| Level RMSE (T2, % w/w) | 0.947 | 1.135 | **0.597** |
| Compliance (T3), macro-F1 | 0.9329 | 0.8701 | **0.9607** |

- **Against the primary PSNet:** T4 balanced accuracy rises by 26.5 pp (corrected t-test, p < 0.001). The gain comes from the level; the type is unchanged (+1.1 pp, two-sided p = 0.57).
- **Against B1+B3:** +6.1 pp, which is not significant (two-sided p = 0.11). B1 is still much better at the type, and B3 makes smaller level errors.
- **Uncertainty:** the 95 % bootstrap interval of T4 balanced accuracy in P1 is 68.9–77.2 %.
- **Weakest cells (P1 recall):** CP-1 22 %, PP-1 24 %, SP-4 34 %, SP-6 40 %, CP-2 56 %. PP-1 is mostly read as soybean 1–2 %.
- **Permutation control (E7):** type balanced accuracy 21.25 % (allowed 18–32 %) and T4 3.42 % (chance 5.3 %). There is no sign of leakage.

**Loss and validation diagrams.** Validation loss falls and then flattens, without rising again, so there is no visible overfitting. It lies **below** the training loss because the two are measured differently: training loss is per augmented pixel, with dropout and label smoothing, while validation loss is per patty after averaging up to 1,024 pixels. In P1, 15 of 25 fits used all 60 epochs; their loss had levelled off by then.

**The level is tied to the acquisition day**

- 14 of the 18 protein cells were measured on **one day only**. Under P3, 140 of the 180 protein patties therefore belong to a class the model has never seen, and it cannot name them.
- For the 40 patties whose cell also occurs on another day, the level was right in **0 of 40** cases.
- The soybean errors follow the position of the level within its day. Held-out levels 1, 2, 3 are read as 4, 5, 6 (90–100 % of patties), and 5, 6 as 2, 3 (80–90 %). SP-4 is read as 6 % on `250128`, where it was the highest level, and as 1 % on `250130`, where it was the lowest. This suggests that day conditions, not only the amount of protein, drive the level output. It is an observation, not a test.
- Knowing only the day would already give 36.7 % T4 balanced accuracy (always naming the most frequent cell of that day). The P1 value must be read against that number as well as against 5.3 %.
- **Conclusion:** P1 and P2 show that PSNet-19 separates the 19 classes **within the measured days**. They do not show that it can read the level of a patty measured on a new day. That needs every level measured on several days.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 24. Combined model (E11)

Completed 2026-12-23 under [ADR-0019](adr/0019-combined-type-and-level-models.md) and [ADR-0020](adr/0020-level-steered-by-b3.md). **Exploratory:** the idea of combining B1 and PSNet-19 came after their test results were known. Every setting was chosen on inner-validation patties. The runs come from an uncommitted working tree (`git_dirty: true`).

**T4: type and level class both right (19 classes, chance 5.3 %), balanced accuracy**

| Model | P1 | P2 | P3 |
|---|---:|---:|---:|
| PSNet-19 | 73.16% | 70.61% | 0.70% |
| B1+B3 (levels rounded) | 67.02% | 68.13% | **11.75%** |
| Combined: B1 type + PSNet-19 level | 85.23% | 83.57% | 3.33% |
| **Combined, level steered by B3** (s = 1.5) | **88.91%** | **88.83%** | 4.39% |

**The parts of the decision, P1**

| Metric | B1+B3 | PSNet-19 | Combined | Combined, steered |
|---|---:|---:|---:|---:|
| Protein type (T1), balanced accuracy | 98.00% | 86.17% | 98.00% | 98.00% |
| Level class, true protein known | 66.89% | 85.89% | 85.89% | **90.22%** |
| Level within ± 1 % w/w, true protein known | **98.89%** | 94.78% | 94.78% | 96.78% |
| Level RMSE (T2, % w/w) | 0.597 | 0.947 | 0.747 | **0.498** |
| Compliance (T3), macro-F1 | 0.9607 | 0.9329 | 0.9592 | **0.9717** |

- **Combining works.** The combined model gains 12.1 pp over PSNet-19 (corrected t-test, two-sided p < 0.001). PP-1 rises from 24 % to 94 % and SP-6 from 40 % to 96 %.
- **Steering adds 3.7 pp** in P1 (p = 0.10, not significant) and 5.3 pp in P2. The 95 % interval of the steered model in P1 is 85.1–92.1 %.
- **Per-fold check (ADR-0020, point 3):** choosing the width separately in every fold gives 87.86 % in P1. So the gain does not come from the pooled choice alone.
- **Permutation control:** T4 4.30 % for the combined and 5.35 % for the steered model (chance 5.3 %); type 24.17 %.

**Level distance loss: no gain**

| μ | Inner validation, combined T4 (used for the choice) | Test P1, combined T4 | Test P1, PSNet-19 alone |
|---:|---:|---:|---:|
| **0 (kept)** | 83.02% | 85.23% | 73.16% |
| 1 | 82.60% | 85.12% | 72.25% |
| 4 | 83.02% | 84.49% | 70.63% |

The tie between μ = 0 and μ = 4 keeps the smaller μ. Most level mistakes of PSNet-19 are one level, which a distance term barely punishes. Mistakes of two levels or more stayed as common on the test patties (5.2 %, 4.9 % and 5.1 % for μ = 0, 1 and 4).

**Width chosen on inner validation (P1):** none 83.0 %, 4: 85.5 %, 3: 87.0 %, 2: 87.4 %, **1.5: 87.9 %**, 1: 85.3 %, 0.75: 82.6 %, 0.5: 75.2 %.

**Remaining weak cells (steered, P1 recall):** CP-5 64 %, CP-1 74 %, CP-2 and CP-6 80 %, PP-5 82 %. Steering helps SP-4 (64 → 94 %) and CP-2 (56 → 80 %) but costs CP-5 (74 → 64 %), CP-6 (88 → 80 %) and SP-1 (96 → 90 %).

**A new day is still not solved.** Under P3 the steered model is right for 4.4 %, below B1+B3 (11.8 %). As in [§23](#23-level-classes-with-psnet-19-e10), 14 of the 18 protein cells were measured on one day only.

Runs: `runs/20261222-234717_combined-b1-psnet19_{p1,p2,p3}/`, `runs/20261223-004311_combined-b1-psnet19-steered_p1/`, `runs/20261223-004348_combined-b1-psnet19-steered_{p2,p3}/`, and the matching `-permuted` and `-d1`, `-d4` runs.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.

## 25. Full run with the combined model

Completed 2026-12-26 with `full-run --reuse` under [ADR-0021](adr/0021-combined-model-in-the-full-run.md). The runs come from an uncommitted working tree on top of `9eb8e8b` (`git_dirty: true`).

- **What ran:** PSNet-19 and the combined model for P1–P3, with their permutation controls. The 47 other stages were still valid and were reused. The ladder reused its R1–R3 runs; stacking (R4), the attention maps, the two final models and the report were made again.
- **Report:** `runs/full-report-4a7579c3f53a/`, with the new table I. Export: `outputs/20261226-180442_full-run/`.
- **Reproducibility:** the predictions of all eight new runs are identical to those of [§23](#23-level-classes-with-psnet-19-e10) and [§24](#24-combined-model-e11). Every value shared with the previous report (tables A–C, E–H and S1) is unchanged. Table D gained the T4 columns.
- **Width:** P1 chose s = 1.5 % w/w again on inner validation.

**Table I: exact levels (T4, 19 classes, chance 5.3 %)**

| Model | T4 P1 | T4 P2 | T4 P3 | Type P1 | Exact level P1 | RMSE P1 |
|---|---:|---:|---:|---:|---:|---:|
| PSNet | 46.68% | 45.00% | 0.53% | 85.08% | 54.11% | 1.135 |
| B1+B3 | 67.02% | 68.13% | **11.75%** | **98.00%** | 66.89% | 0.597 |
| PSNet-19 | 73.16% | 70.61% | 0.70% | 86.17% | 85.89% | 0.947 |
| **Combined, steered** | **88.91%** | **88.83%** | 4.39% | **98.00%** | **90.22%** | **0.498** |

The type and T4 columns are balanced accuracies. "Exact level" assumes that the protein is known.

- **Permutation controls (type, allowed 18–32 %):** PSNet-19 21.25 %, combined 24.17 %.
- **Conclusions are unchanged.** H1, H2, H3 and H5 are not supported, H4 is met, the ladder is exhausted, and B1 is recommended for the protein type. The combined model is exploratory and does not enter these decisions.

> All patties come from one animal and one pilot batch, measured with one instrument of each type. Protein type is confounded with acquisition day; leave-one-day-out results (P3) are the more conservative estimate.
