# Data in Beef

This project detects and classifies plant proteins (pea, soybean, chickpea) added to beef patties, using near-infrared (NIR) hyperspectral images.

> **Status:** M0–M5 implemented, including the confound audit, chemometric baselines under P1/P2/P3, and the B1 permutation control. Both M5 gates passed. `evaluate` runs the HSI baseline suite; PSNet training (M6) and the general `report` command remain planned. See the [implementation plan](documentation/08-implementation-plan.md); [`documentation/`](documentation/README.md) is the code specification.

## What the system will do

For every beef patty it answers four questions and draws a map:

| # | Question | Output |
|---|---|---|
| T0 | Was plant protein added? | yes / no |
| T1 | Which protein? | Control (C), Pea (PP), Soybean (SP), Chickpea (CP) |
| T2 | How much? | Inclusion level in % w/w (0–6) |
| T3 | Is the patty legal? | `C`, `<=3%` (compliant), `>3%` (non-compliant), per Spanish Royal Decree 474/2014 |
| Map | Where is it? | A per-pixel protein-type and level map of the patty |

## Method in one paragraph

**PSNet (Pixel Spectral Network)** is a compact multi-task 1D convolutional network with about 0.1 M parameters.

- **Input:** it reads one pixel spectrum at a time, covering 224 bands from 1000 to 1700 nm, after SNV and a Savitzky–Golay first derivative.
- **Outputs:** two heads predict the protein type and a protein-specific inclusion level.
- **Training:** it learns from the ~560,000 masked pixel spectra of the dataset. Every pixel inherits the label of its patty.
- **Patty decision:** each patty's decision averages the predictions of all its pixels. The same network also reads the hand-held microNIR scans.

The two instruments can also be fused at the patty level.

**Goal:** beat the published results of the reference study. Concrete targets per task and instrument are set in [05 §11](documentation/05-evaluation-protocol.md#11-targets-against-the-published-results). If a target is missed, the model may be improved only through a pre-declared ladder of steps, never by tuning on test data.

PSNet is compared against a faithful reproduction of the reference chemometric models (PLS-DA and PCA-LDA on mean spectra). All evaluation is done at the patty level, with leakage-free splits. There is also an explicit stress test for the acquisition-day confound found in the dataset. See [04 — Method](documentation/04-method-psnet.md) and [05 — Evaluation](documentation/05-evaluation-protocol.md).

## Repository layout

```
.
├── README.md               this file
├── documentation/          specification: dataset, method, evaluation, architecture, standards, plan, ADRs
├── configs/                paths and audit configuration (YAML)
├── src/data_in_beef/        Python package
├── tests/                  unit and integration tests
├── notebooks/              exploration only, never the source of results [planned]
├── Datasets/               raw dataset (git-ignored, see below)
├── Docs/                   reference papers (PDFs git-ignored)
├── data/                   generated caches (git-ignored)
└── runs/                   experiment outputs (git-ignored)
```

## Data

The data is **not** part of this repository. Download the *Burger_Dataset* from Zenodo ([doi:10.5281/zenodo.21639596](https://doi.org/10.5281/zenodo.21639596)) and extract it to `Datasets/Burger-Dataset/`, or set the environment variable `DIB_DATA_ROOT` to its location. The dataset is described in [02 — Dataset](documentation/02-dataset.md).

## Quick start

```bash
python -m pip install -e ".[dev]"
python -m data_in_beef catalog                    # index the 240 patties
python -m data_in_beef cache                      # build the pixel cache (~0.6 GB)
python -m data_in_beef audit --config configs/audit.yaml  # E0: confound audit
```

The audit writes its report, figures, prediction tables and saved randomisation
to a new `runs/*_audit_e0/` directory. Its findings and the resulting P3 reporting
requirement are recorded in [Dataset §7](documentation/02-dataset.md#7-acquisition-days-and-the-day-confound).

Run the implemented baseline suite and control with:

```bash
python -m data_in_beef evaluate --config configs/baseline_hsi.yaml --protocol p1
python -m data_in_beef evaluate --config configs/baseline_hsi.yaml --protocol p2
python -m data_in_beef evaluate --config configs/baseline_hsi.yaml --protocol p3
python -m data_in_beef evaluate --config configs/baseline_hsi.yaml --protocol p1 --permutation-control
```

These commands save models, predictions, component-selection provenance and
bootstrap intervals in immutable run directories. The completed M5 review is
`runs/20261204-200345_baseline-review_m5/baseline_report.md`; its manifest lists
the ten input runs. [Evaluation §13](documentation/05-evaluation-protocol.md#13-m5-baseline-results)
records the results and their day-confound limitation.

The following commands are planned for later milestones:

```bash
python -m data_in_beef evaluate --config configs/psnet_hsi.yaml --protocol p1
python -m data_in_beef report runs/<baseline-run> runs/<psnet-run>
```

## References

- León-Ecay, S., Insausti, K., Arazuri, S., López-Molina, C., López-Maestresalas, A. (2026). Dataset of near-infrared hyperspectral images and 2D point-based spectra of beef patties with plant-based proteins added. *Data in Brief* 69, 113304. doi:10.1016/j.dib.2026.113304
- León-Ecay, S., López-Maestresalas, A., Arazuri, S., Insausti, K. (2026). Rapid detection of pea, soybean and chickpea protein in beef patties using chemometrics: comparing hand-held NIR and NIR hyperspectral imaging. *Food Control* 181, 111793. doi:10.1016/j.foodcont.2025.111793

## License

The dataset is distributed by its authors under CC BY-NC 4.0, and this repository does not redistribute it. The license for the code in this repository is still to be chosen by the project owner.
