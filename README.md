# Data in Beef

This project detects and classifies plant proteins (pea, soybean, chickpea) added to beef patties, using near-infrared (NIR) hyperspectral images.

> **Status:** M0–M9 are implemented, and M10 runs end to end with `full-run` or the [interactive menu](#interactive-menu). The final run is in progress. Findings so far are in [Evaluation §13–§22](documentation/05-evaluation-protocol.md#13-m5-baseline-results):
>
> - The reproduced PLS-DA/LDA baselines reach the published accuracies in random splits.
> - PSNet does not beat them (H1 fails).
> - Every model collapses when a whole acquisition day is held out.
> - The microNIR PSNet results from before [ADR-0012](documentation/adr/0012-equal-optimisation-budget.md) are superseded; the corrected scan model reaches 96–97%.
>
> See the [implementation plan](documentation/08-implementation-plan.md); [`documentation/`](documentation/README.md) is the code specification.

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
├── configs/                paths and experiment configurations (YAML)
├── src/data_in_beef/        Python package
├── tests/                  unit and integration tests
├── notebooks/              exploration only, never the source of results [planned]
├── Datasets/               raw dataset (git-ignored, see below)
├── Docs/                   reference papers (PDFs git-ignored)
├── data/                   generated caches (git-ignored)
├── runs/                   experiment outputs (git-ignored)
└── outputs/                browsable exports of every figure and table (git-ignored)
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

## Interactive menu

Open a terminal in the project folder and run the package without a command:

```bash
python -m data_in_beef
```

You can also run `python -m data_in_beef menu`, or `data-in-beef` once the package is installed.

- **Keys:** Up/Down choose, Enter selects, Space ticks items in a list, `a` ticks all, and Esc goes back.
- **What it offers:**
  - checking the environment and showing the full-run plan
  - running the whole project, or only the stages you tick
  - running one experiment (preset, protocol, device)
  - exporting every figure and table, drawing the plots of a run, and listing runs with their scores
  - predicting patties with a saved model, and opening the `outputs/` folder
- **Reuse or fresh:** before a full run or selected stages start, the menu asks whether to reuse earlier results (only missing or outdated parts run) or to start a fresh run (everything is trained again, earlier runs are kept and marked old).
- **Commands:** before anything starts, the menu prints the equivalent command, so everything it does can also be typed or scripted.
- **Ctrl+C:** stops a long run. The completed stages are kept, and choosing the same item again resumes it.

## Full run and outputs

One command runs the whole project and resumes where it stopped:

```bash
python -m data_in_beef doctor                       # check packages, GPU, dataset and cache
python -m data_in_beef status --adopt configs/full_run.yaml   # what would run, and why
python -m data_in_beef full-run --adopt configs/full_run.yaml --device cuda   # asks: reuse or fresh?
```

- **Stages:** catalogue and cache, E0 audit, B1/B2/RH on HSI and microNIR, PSNet on HSI and microNIR (P1–P3), PSNet-19 and the combined model, the permutation controls, fusion, ablations A1–A5, maps, band importance, S1 sensitivity and the E3/A2/A3 reviews. Then come the improvement ladder (only if a target is missed), its fresh-repeat confirmation, the final models and the full report (tables A–I).
- **Resuming:** progress is kept in `runs/full-run/`. Re-running `full-run` skips every stage whose runs are complete and whose inputs have not changed.
- **Reuse or fresh:** every full run first asks whether to reuse earlier results or start a fresh run ([ADR-0017](documentation/adr/0017-reuse-or-fresh-runs.md)). `--reuse` or `--fresh` answers in advance (required in scripts). A fresh run trains everything again; earlier runs stay in `runs/` and are marked old.
- **Reusing earlier runs:** `--adopt configs/full_run.yaml` reuses earlier runs, but only those whose saved configuration still matches the current preset. Anything that no longer matches is re-run, together with everything that depends on it.
- **Useful options:**
  - `--dry-run` shows the plan without running anything.
  - `--no-combined` leaves out PSNet-19 and the combined model, which are included by default ([ADR-0021](documentation/adr/0021-combined-model-in-the-full-run.md)). The menu asks the same question.
  - `--no-ladder` stops after the primary experiments.
  - `--only STAGE …` runs just those stages (names as shown by `status`).
  - `--no-export` skips the export.
  - `--device cpu` works without a GPU.
  - `--workers N|auto` runs folds in parallel processes (`auto`: 6 on the GPU). Results are identical for any worker count.
- **Speed:** long commands opt out of Windows power throttling and keep the computer awake until they finish. On this laptop the GPU, not the CPU, limits PSNet: 6 workers give about 1.3× ([ADR-0015](documentation/adr/0015-parallel-folds-and-process-runtime.md)).
- **Ladder:** rungs extend the best configuration so far by inner-validation balanced accuracy, B1 probabilities are calibrated, and an exhausted ladder is not confirmed ([ADR-0014](documentation/adr/0014-ladder-revision-and-calibrated-stacking.md), [ADR-0016](documentation/adr/0016-rung-comparison-by-inner-accuracy.md)).
- **Outputs:** every figure and table ends up in a new folder `outputs/<YYYYmmdd-HHMMSS>_full-run/`, whose `README.md` holds the headline table and an index. The folder contains:
  - `figures/comparison/`: all models × protocols
  - `figures/models/<model>/<protocol>/`: confusion matrices, level scatter, per-cell accuracy, held-out days, loss and validation diagrams
  - `figures/audit/`, `figures/maps/` and `figures/importance/`
  - `tables/`, and `report/` (the full report)

  `outputs/README.md` lists every export, newest first.

Other commands:

| Command | Purpose |
|---|---|
| `export [--state DIR \| --manifest YAML]` | Export the current results again without running anything |
| `plots RUN …` | Draw the figures of any completed run into `outputs/plots/<run>/` |
| `runs [--filter TEXT]` | List runs with their T1/T2/T3 means |
| `evaluate`, `audit`, `fuse`, `maps`, `importance`, `sensitivity`, `report`, `train-final`, `predict` | Run a single step (see below and [Architecture §9](documentation/06-software-architecture.md#9-command-line-interface)) |

## Single steps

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

Run PSNet's permutation control before its full evaluations:

```bash
python -m data_in_beef evaluate --config configs/psnet_hsi.yaml --protocol p1 --permutation-control --device cuda
python -m data_in_beef evaluate --config configs/psnet_hsi.yaml --protocol p1 --device cuda
python -m data_in_beef evaluate --config configs/psnet_hsi.yaml --protocol p2 --device cuda
python -m data_in_beef evaluate --config configs/psnet_hsi_p3.yaml --protocol p3 --device cuda
python -m data_in_beef train-final --config configs/psnet_hsi.yaml --run runs/<completed-psnet-p1-run> --device cuda
python -m data_in_beef predict --model runs/<final-run>/model.pt --codes 20304
```

PSNet-19 names the protein type **and** the exact level (1–6 %), 19 classes in total
([Method §16](documentation/04-method-psnet.md#16-level-class-variant-psnet-19)). `plots` then draws its
loss, validation and confusion diagrams into `outputs/plots/<run>/`:

```bash
python -m data_in_beef evaluate --config configs/psnet19_hsi.yaml --protocol p1 --device cuda
python -m data_in_beef plots runs/<completed-psnet19-run>
```

The combined model takes the protein from B1 and the level from PSNet-19, without new training
([Method §17](documentation/04-method-psnet.md#17-combined-model-and-level-distance-loss)):

```bash
python -m data_in_beef combine --type-run runs/<completed-b1-run> --level-run runs/<completed-psnet19-run>
```

Use `--device cpu` when CUDA is unavailable. Training restores the best
inner-validation epoch; test inference uses every pixel. Final fitting uses all
patties for the median P1 best epoch. Its outputs are demonstrations, with no
independent performance estimate. The general cross-run `report` command is
planned for M10.

For the E3 comparison, pass the eight completed P1/P3 runs (PSNet, B1, B2 and
RH) to `python -m data_in_beef report --section robustness --out runs/<new-report>
<RUN1> <RUN2> <RUN3> <RUN4> <RUN5> <RUN6> <RUN7> <RUN8>` on one line. The report
checks matching data, folds and settings, then writes per-day metrics and
P1-to-P3 balanced-accuracy drops. The P3 preset changes only the protocol
allowlist; training settings stay fixed.
The completed E3 report is `runs/20261205-074200_robustness_e3/robustness_report.md`;
[Evaluation §15](documentation/05-evaluation-protocol.md#15-m7-acquisition-day-robustness-e3)
records its results and limitations.

Run the A5 aggregation ablation on a completed PSNet P1 run:

```bash
python -m data_in_beef evaluate --config configs/ablations/a5_aggregation.yaml --protocol p1 --reference-run runs/<completed-psnet-p1-run> --device cuda
```

Use the reference run's device type. A5 replays its saved checkpoints, verifies
the original mean-probability predictions, then reports mean probabilities,
majority vote and mean logits together. It performs no retraining and does not
select a rule from test scores.
The completed report is `runs/20261205-124308_psnet-aggregation_p1/ablation_report.md`;
[Evaluation §16](documentation/05-evaluation-protocol.md#16-m7-aggregation-ablation-a5)
records the results and remaining work.

Run the A2 no-augmentation comparison with:

```bash
python -m data_in_beef evaluate --config configs/ablations/a2_no_augmentation.yaml --protocol p1 --device cuda
python -m data_in_beef report --section augmentation --out runs/<new-a2-review> runs/<reference-p1> runs/<a2-p1>
```

The report checks matching folds, data, seeds, validation subsets and all
non-augmentation settings. [Evaluation §17](documentation/05-evaluation-protocol.md#17-m7-no-augmentation-ablation-a2)
records the completed comparison.

The A3 single-channel presets are also implemented. Run their P1 evaluations with:

```bash
python -m data_in_beef evaluate --config configs/ablations/a3_snv_only.yaml --protocol p1 --device cuda
python -m data_in_beef evaluate --config configs/ablations/a3_sg1_only.yaml --protocol p1 --device cuda
```

These keep the fixed training settings and saved folds. Both full P1 evaluations
are complete; the comparison is `runs/a3-channel-review/ablation_report.md`.
Use `report --section channels --out runs/<new-review> <reference-p1> <snv-p1>
<sg1-p1>` on one line to regenerate it. The primary model continues to use both
channels. [Evaluation §18](documentation/05-evaluation-protocol.md#18-m7-single-channel-ablation-a3)
records the results and limitations.

The M6 review is `runs/20261205-072000_psnet-review_m6/psnet_report.md`;
[Evaluation §14](documentation/05-evaluation-protocol.md#14-m6-psnet-results)
records the results and limitations. The final model is
`runs/20261205-072014_psnet-hsi_final/model.pt`, fitted for the P1-selected
45 epochs. Run outputs and weights remain local.

## References

- León-Ecay, S., Insausti, K., Arazuri, S., López-Molina, C., López-Maestresalas, A. (2026). Dataset of near-infrared hyperspectral images and 2D point-based spectra of beef patties with plant-based proteins added. *Data in Brief* 69, 113304. doi:10.1016/j.dib.2026.113304
- León-Ecay, S., López-Maestresalas, A., Arazuri, S., Insausti, K. (2026). Rapid detection of pea, soybean and chickpea protein in beef patties using chemometrics: comparing hand-held NIR and NIR hyperspectral imaging. *Food Control* 181, 111793. doi:10.1016/j.foodcont.2025.111793

## License

The dataset is distributed by its authors under CC BY-NC 4.0, and this repository does not redistribute it. The license for the code in this repository is still to be chosen by the project owner.
