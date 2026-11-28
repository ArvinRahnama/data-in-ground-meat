# 01 — Problem statement

## 1. Background

Plant proteins are added to minced-meat products as binders, extenders and fat replacers. They are cheaper than muscle protein, so adding them is economically tempting. Soybean is also a major declared allergen in the EU and US. In Spain, Royal Decree 474/2014 limits added plant protein in burger meat to **3 % w/w**. Undeclared protein, or protein above that limit, is fraud.

The official methods (ELISA, HPLC, DNA-based) are destructive and slow. NIR spectroscopy and NIR hyperspectral imaging (HSI) are fast and non-destructive. The reference study showed they can detect pea, soybean and chickpea protein at levels as low as 1 % in beef patties (León-Ecay et al., *Food Control* 181, 2026).

## 2. Objective

Build **one** detection-and-classification method, PSNet (see [04](04-method-psnet.md)), for the public León-Ecay dataset ([02](02-dataset.md)), with the explicit goal of **beating the reference study's published results**. Evaluate it rigorously against the reference chemometric approach ([05](05-evaluation-protocol.md)). Concrete numeric targets are set per task and instrument ([05 §11](05-evaluation-protocol.md#11-targets-against-the-published-results)).

## 3. Tasks

All tasks are defined **per patty**. Pixel outputs exist only to produce patty decisions and maps.

| ID | Task | Type | Classes / range | Derived from |
|---|---|---|---|---|
| T0 | Detection | binary | adulterated vs control | T1 (`type != C`) |
| T1 | Protein type | 4-class | C, PP, SP, CP | type head |
| T2 | Inclusion level | regression | 0–6 % w/w | level head, read for the predicted protein |
| T3 | Legal compliance | 3-class | `C`, `<=3%`, `>3%` | T1 and T2 with threshold 3.5 % ([04 §7](04-method-psnet.md#7-inference-and-patty-decisions)) |
| M | Chemical map | per pixel | type and level per pixel | pixel outputs mapped back onto the patty mask |

## 4. Inputs

- **Primary:** HSI pixel spectra. There are 240 patties with 1,796–3,033 masked pixels each, at 900–1700 nm (224 bands used).
- **Secondary:** microNIR scans. There are 240 patties × 5 scans, at 908–1676 nm (125 bands). The same pipeline handles them, so the two instruments can be compared.

## 5. In scope

- Data ingestion, validation and caching of the published files.
- The confound audit (acquisition day) before any modelling.
- Reproducing the reference models (PLS-DA, PCA-LDA, PLSR) as the benchmark.
- PSNet: training, patty-level evaluation, ablations, band importance, chemical maps.
- The same analysis on microNIR spectra.

## 6. Out of scope (non-goals)

- New data acquisition, commercial burgers, or other meat species. The dataset cannot support these claims ([02 §9](02-dataset.md#9-limitations-stated-by-the-dataset-authors)).
- Patty segmentation. The ground-truth masks are provided and used as they are.
- Calibration transfer between instruments. This is noted as future work.
- Real-time or embedded deployment.

## 7. Constraints

- **Small effective sample size:** 240 patties, all from **one animal and one pilot batch**. Pixels and scans are not independent samples.
- **Confounded acquisition days:** each protein type was imaged on its own days ([02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound)). Every reported number must survive the leave-one-day-out stress test, or carry that caveat.
- **Compute:** one laptop GPU (NVIDIA RTX 5070 Laptop, 8 GB). The pixel cache (~0.6 GB float32) fits in RAM.

## 8. Success criteria

The pre-registered hypotheses and decision rules are in [05 §9](05-evaluation-protocol.md#9-pre-registered-hypotheses-and-decision-rules). In short:

1. On T1, PSNet must beat the reproduced reference PLS-DA under the primary protocol by a statistically supported margin.
2. On T3, PSNet must be at least as good as the reference hierarchy.
3. Its performance drop under leave-one-day-out must be no larger than the reference's.
4. On the paper-comparable split (P2, mean of 10 seeds), PSNet must meet or exceed the article's published test numbers. These are targets G1–G8 in [05 §11](05-evaluation-protocol.md#11-targets-against-the-published-results), and the claim "better than the article" is allowed only under the claim rules there.
5. Fusing the two instruments must beat the better single instrument (H5). The reference study compared the instruments but never combined them.
6. If a target is missed, improvement may only use the pre-declared ladder ([05 §12](05-evaluation-protocol.md#12-improvement-ladder)).

If these fail, the final report must say so plainly. The recommended model is then whichever wins under the protocols in [05](05-evaluation-protocol.md).
