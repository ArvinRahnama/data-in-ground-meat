# 06 — Software architecture

## 1. Quality goals (in priority order)

1. **Correct by construction:** no leakage between patties, and fitted statistics confined to training folds. These are enforced by types and assertions, not by discipline alone.
2. **Reproducible:** every number traces to a run directory holding its config, splits, environment, seeds and catalogue/cache hashes.
3. **Testable without the data:** a synthetic mini-dataset that mimics the real file layout lets the whole pipeline run on any machine, with no copy of the real dataset.
4. **Simple:** few layers, plain functions, frozen dataclasses. One model interface for PSNet and the baselines.
5. **Fast enough:** the pixel cache is memory-mapped and pre-processing runs on the GPU. One P1 run should finish in under an hour on the laptop GPU.

## 2. Repository layout

```
.
├── pyproject.toml                  package metadata, dependencies, ruff / mypy / pytest config
├── README.md
├── configs/
│   ├── paths.yaml                  data_root, cache_dir, runs_dir (overridable by env vars)
│   ├── audit.yaml                  E0
│   ├── baseline_hsi.yaml           B1, B2, B3, RH on HSI mean spectra
│   ├── baseline_micronir.yaml
│   ├── psnet_hsi.yaml              E2 defaults (04 §11)
│   ├── psnet_micronir.yaml
│   ├── psnet19_hsi.yaml            E10: type and level class, 19 classes (04 §16)
│   ├── psnet19_hsi_d1.yaml, _d4    E11: the same with a level distance loss (04 §17)
│   └── ablations/                  E4 variants, each a small override of psnet_hsi.yaml
├── src/data_in_beef/
│   ├── __init__.py                 version, public re-exports
│   ├── __main__.py                 `python -m data_in_beef` → cli.main()
│   ├── cli.py                      argparse sub-commands (§9)
│   ├── menu.py                     interactive arrow-key menu over the same commands (§9)
│   ├── config.py                   frozen dataclasses + strict YAML loader
│   ├── errors.py                   exception hierarchy
│   ├── domain.py                   Protein, Compliance, Patty, code parsing, decision rules
│   ├── data/
│   │   ├── catalog.py              build / load / hash the 240-row patty catalogue
│   │   ├── hsi_files.py            readers for .mat cubes, masks, unfolded, mean spectra, references
│   │   ├── micronir_files.py       reader for All_data.csv
│   │   ├── cache.py                build / verify / open the pixel and scan caches
│   │   └── sources.py              InstanceSource protocol + HsiPixelSource, HsiMeanSource, MicroNirSource
│   ├── spectra/
│   │   ├── preprocess.py           SNV, MSC, Savitzky–Golay, band selection (NumPy, reference implementation)
│   │   ├── preprocess_torch.py     the same operations as batched torch ops for the GPU
│   │   ├── transformers.py         scikit-learn-compatible wrappers (for baseline pipelines)
│   │   └── augment.py              training augmentations (04 §6)
│   ├── splits.py                   P1 / P2 / P3 fold generation, validation, JSON I/O
│   ├── models/
│   │   ├── base.py                 PattyModel protocol, PattyPredictions
│   │   ├── day_probe.py            fixed E0 PLS probe, saved randomisation, descriptive PCA
│   │   ├── chemometrics.py         inner-CV pipeline selection for B1/B2/B3/RH
│   │   ├── psnet_net.py            the torch nn.Module (04 §4)
│   │   ├── psnet.py                PsnetModel: PattyModel adapter (fit / predict / save / load)
│   │   ├── psnet_mil.py            attention-pooling head for ladder rung R3 (04 §15)
│   │   └── baselines.py            PlsDa, PcaLda, PlsrLevel, ReferenceHierarchy
│   ├── training/
│   │   ├── sampling.py             per-epoch pixel sampler (k per patty), torch Dataset
│   │   ├── losses.py               multi-task losses: level regression (04 §5) or classes (04 §16)
│   │   ├── validation.py           patty-level inner-validation loss and accuracies
│   │   └── trainer.py              loop, early stopping, AMP, checkpointing, training log
│   ├── inference.py                pixel inference + patty aggregation + decisions (04 §7)
│   ├── evaluation/
│   │   ├── metrics.py              T0–T4 metrics (05 §5), pure NumPy / pandas
│   │   ├── statistics.py           cluster bootstrap, corrected t-test, McNemar, Holm, Wilson
│   │   ├── reporting.py            tables (Markdown / CSV) and standard figures
│   │   ├── plotting.py             shared colours, axis style, heatmap and saving
│   │   ├── figures.py              per-run and cross-model PNG figures from saved run files
│   │   ├── cell_figures.py         19-class and per-protein level confusion matrices (T4)
│   │   ├── learning_curves.py      loss and validation diagrams from training_log.csv
│   │   ├── export.py               copies every figure and table into outputs/<stamp>_<name>/
│   │   └── audit_reporting.py      E0 reference drift, tables, figures and audit report
│   ├── interpretation/
│   │   ├── band_importance.py      occlusion importance (04 §9)
│   │   └── maps.py                 chemical maps (04 §8)
│   ├── experiments/
│   │   ├── audit.py                E0
│   │   ├── evaluate.py             runs any PattyModel over any protocol → run directory
│   │   ├── baselines.py            E1 suite and E7 label permutation orchestration
│   │   ├── final.py                final all-patty model
│   │   ├── fuse.py                 late fusion / stacking of two completed runs (04 §14, R4)
│   │   ├── combine.py              type of one run + level classes of another (04 §17)
│   │   ├── complete.py             ladder, confirmation, final models and full report
│   │   ├── pipeline.py             `full-run`: resumable end-to-end stage table (§9)
│   │   ├── provenance.py           does a completed run still match the current preset?
│   │   └── outputs.py              export, plots, run listing and environment checks
│   └── utils/
│       ├── seeding.py              seed_everything, derived fold seeds
│       ├── logging_setup.py        stdlib logging configuration
│       └── runs.py                 run directory creation, environment capture, DONE marker
├── tests/
│   ├── conftest.py                 synthetic mini-dataset fixture (§11)
│   ├── unit/                       one test module per source module
│   └── integration/                end-to-end on the synthetic dataset; real-data checks (marker)
├── notebooks/                      exploration only (07 §10)
├── documentation/
├── data/                           generated caches, git-ignored
├── runs/                           experiment outputs, git-ignored
└── outputs/                        browsable exports of every figure and table, git-ignored
```

## 3. Module responsibilities

| Package | Owns | Must not |
|---|---|---|
| `domain` | Names, enums, code parsing, the compliance rule, constants (`N_PATTIES = 240`, `LEVEL_THRESHOLD = 3.5`, class order) | import anything from the project; do I/O |
| `data` | All reading of dataset files; catalogue; caches; `InstanceSource` implementations | know about models, folds or metrics |
| `spectra` | Pure spectral transforms and augmentations (NumPy and torch twins) | do I/O; hold fitted state outside transformer objects |
| `splits` | Fold generation and validation | read spectra |
| `models` | Learnable models behind one `PattyModel` interface | choose folds; read config files |
| `training` | PSNet optimisation loop | compute evaluation metrics on test patties |
| `inference` | Turning instance outputs into patty decisions | train |
| `evaluation` | Metrics and statistics on prediction tables | import torch; touch raw data |
| `interpretation` | Band importance, maps | train |
| `experiments` | Orchestration: wiring config → data → folds → models → run directory | contain modelling logic |
| `cli` | Argument parsing, calling `experiments` | contain logic beyond dispatch |
| `menu` | Interactive arrow-key menu; turns choices into command lines run through `cli.main` | import `cli` (the dispatcher is passed in); contain experiment logic |

## 4. Dependency rules

```mermaid
graph TD
  cli --> experiments
  cli --> menu
  menu --> experiments
  experiments --> config
  experiments --> data
  experiments --> splits
  experiments --> models
  experiments --> training
  experiments --> inference
  experiments --> evaluation
  experiments --> interpretation
  experiments --> utils
  interpretation --> inference
  interpretation --> data
  training --> models
  training --> spectra
  training --> data
  training --> splits
  inference --> models
  inference --> spectra
  models --> spectra
  models --> domain
  models --> data
  models --> splits
  data --> domain
  splits --> domain
  splits --> data
  evaluation --> domain
```

- Arrows point from importer to imported. Cycles are forbidden. A test (`tests/unit/test_architecture.py`) parses the imports and fails on any edge not in this graph.
- **Shared leaves.** `domain`, `errors`, `config`, `utils` and the package root (`__version__`) may be imported by every package, so their edges are not drawn. In return they import almost nothing from the project:
  - `domain` imports only `errors`;
  - `config` imports `errors` and `domain`;
  - `utils` imports `errors` and the root;
  - `errors` imports nothing.
- Only `experiments`, `cli` and `config` may read config files or environment variables. Everything else receives typed config objects.
- Only `data`, `utils.runs`, `evaluation.reporting`, `evaluation.plotting` (which saves every figure), `evaluation.figures`, `evaluation.export`, `experiments.pipeline` (its state file), `evaluation.audit_reporting`, `evaluation.baseline_reporting`, `evaluation.psnet_reporting`, `evaluation.robustness_reporting`, `evaluation.ablation_reporting`, `interpretation.maps`, `interpretation.band_importance` and `models.*.save/load` may touch the file system. Orchestration delegates output writing to these modules; `utils.logging_setup` owns log files and `splits` owns split JSON I/O.
- `torch` may be imported only in `spectra.preprocess_torch`, `spectra.augment`, `models.psnet*`, `training`, `inference`, `interpretation`, `utils.seeding` (which seeds torch) and `utils.runtime` (which limits torch threads, importing it only when it is already loaded). `utils/__init__.py` must not re-export `seeding`, so that importing `utils` (as `cli` does) never loads torch.

## 5. Core types and interfaces

```python
# domain.py
class Protein(IntEnum):
    """Model class index. The dataset file code is `value + 1`."""
    CONTROL = 0   # "C"
    PEA = 1       # "PP"
    SOY = 2       # "SP"
    CHICKPEA = 3  # "CP"

    @property
    def label(self) -> str: ...
    @classmethod
    def from_file_code(cls, digit: int) -> Protein: ...

class Compliance(StrEnum):
    CONTROL = "C"
    COMPLIANT = "<=3%"
    NON_COMPLIANT = ">3%"

@dataclass(frozen=True, slots=True)
class Patty:
    code: str          # "20304"
    protein: Protein
    level: int         # % w/w, 0..6
    replicate: int     # 1..10, controls 1..60
    day: str           # HSI acquisition-day folder, e.g. "250124"

    @property
    def cell(self) -> str: ...                  # "PP-3", "C-0"
    @property
    def compliance(self) -> Compliance: ...

def parse_code(code: str) -> tuple[Protein, int, int]: ...      # (protein, level, replicate)
def decide_compliance(protein: Protein, level: float,
                      threshold: float = LEVEL_THRESHOLD) -> Compliance: ...
```

```python
# data/sources.py
class InstanceSource(Protocol):
    """Spectra ('instances') of each patty for one instrument and representation."""
    name: str                                   # "hsi_pixels" | "hsi_mean" | "micronir_scans" | "micronir_mean"
    wavelengths_nm: NDArray[np.float64]         # (n_bands,)

    def instances(self, code: str) -> NDArray[np.float32]: ...        # (n_instances, n_bands)
    def coords(self, code: str) -> NDArray[np.int16] | None: ...      # (n_instances, 2) row/col; HSI pixels only
```

```python
# splits.py
@dataclass(frozen=True, slots=True)
class Fold:
    protocol: Literal["p1", "p2", "p3"]
    repeat: int
    fold: int
    train: tuple[str, ...]    # patty codes; the outer training set is train ∪ val
    val: tuple[str, ...]      # inner validation; depends only on the fold, not on the instrument
    test: tuple[str, ...]

def make_folds(catalog: Catalog, protocol: str, cfg: EvaluationConfig) -> list[Fold]: ...
def validate_folds(folds: Sequence[Fold], catalog: Catalog) -> None: ...   # raises LeakageError
```

```python
# models/base.py
@dataclass(frozen=True)
class PattyPredictions:
    codes: tuple[str, ...]
    type_proba: NDArray[np.float64]        # (n, 4), order of Protein
    level_by_protein: NDArray[np.float64]  # (n, 3), order PP, SP, CP; % w/w
    n_instances: NDArray[np.int32]         # (n,)
    level_proba: NDArray[np.float64] | None  # (n, 3, 6), PSNet-19 only

    def decisions(self) -> pd.DataFrame: ...   # pred_type, pred_level, pred_compliance (04 §7)

class PattyModel(Protocol):
    def fit(self, fold: Fold, source: InstanceSource, catalog: Catalog, seed: int) -> FitReport: ...
    def predict(self, codes: Sequence[str], source: InstanceSource) -> PattyPredictions: ...
    def instance_outputs(self, code: str, source: InstanceSource) -> InstanceOutputs | None: ...  # for maps
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> Self: ...
```

- **One interface for every model:** `experiments.evaluate.run(model_factory, source, catalog, folds, run_dir)` is the **only** evaluation loop, used for PSNet and every baseline alike. That guarantees identical splits and metrics.
- **Baselines** implement `fit` on the training patties' mean spectra (or scans). They return `level_by_protein` from B3 or the reference hierarchy.

## 6. Configuration

- **Format:** YAML files are read with `config.read_yaml(path)` and converted to frozen dataclasses with `config.from_mapping`.
- **Strictness:** unknown keys and wrong types raise `ConfigError`. Silent defaults for misspelled keys are forbidden.
- **Overrides:** environment variables take precedence over `paths.yaml`:
  - `DIB_DATA_ROOT` sets `paths.data_root`;
  - `DIB_CACHE_DIR` sets `paths.cache_dir`;
  - `DIB_RUNS_DIR` sets `paths.runs_dir`.
- **Snapshot:** the resolved config is written to every run directory.

```yaml
# configs/psnet_hsi.yaml
source:
  kind: hsi_pixels
  band_start: 32          # wvrec: drop the first 32 low-SNR bands
  band_stop: 256
preprocess:
  channels: [snv, sg1]
  sg_window: 15
  sg_polyorder: 2
model: psnet
training:
  pixels_per_patty: 256
  batch_size: 512
  lr: 2.0e-3
  min_lr: 1.0e-5
  weight_decay: 1.0e-4
  warmup_epochs: 2
  max_epochs: 60
  patience: 10
  dropout: 0.3
  label_smoothing: 0.05
  level_loss_weight: 0.5
  huber_delta: 1.0
  statistics_pixels: 200000
  validation_pixels: 1024
  binning_p: 0.5
  binning_sizes: [2, 4]
  augment: true
evaluation:
  protocols: [p1, p2]
  p1: {n_splits: 5, n_repeats: 5}
  p2: {test_fraction: 0.3, n_seeds: 10}
  inner_val: {per_protein_cell: 1, controls: 6}
  base_seed: 0
  save_instance_outputs: true
n_boot: 2000
```

Select the device with `--device auto|cuda|cpu`. The network widths, SE reduction
and embedding size are fixed by Method §4. Tilt, shift and noise use the fixed
`AugmentSettings` defaults of Method §6. Ensemble, attention-pooling and binned
test-time inference options belong to M7b and are not accepted configuration keys
yet. Unknown keys fail rather than silently changing the experiment.

## 7. Run directory and output files

Each invocation of `evaluate`, `audit` or `train-final` creates one immutable directory:

```
runs/20261201-143012_psnet-hsi_p1/
├── config.yaml               resolved configuration
├── environment.json          python / OS / package versions, GPU, git commit + dirty flag,
│                             catalogue hash, cache manifest hash, command line
├── splits.json               list of Fold objects
├── predictions.csv           one row per (protocol, repeat, fold, patty)
├── predictions_val.csv       inner-validation patties per fold (input to fusion and stacking weights)
├── fold_metrics.csv          one row per fold: all scalar metrics (input to the corrected t-test)
├── metrics.json              per protocol: mean, sd, 95 % CI of every metric
├── training_log.csv          PSNet: repeat, fold, epoch, lr, seconds, training and validation
│                             loss (total, type, level), validation accuracies (04 §16)
├── instance_outputs/         optional: r{repeat}_{code}.npz → type_proba (n,4) f16, level (n,3) f16
├── models/                   r{repeat}_f{fold}.pt: weights + standardisation stats + config + provenance
├── figures/
├── run.log
└── DONE                      written last; `report` ignores directories without it
```

`predictions.csv` has these columns:

```
protocol, repeat, fold, code, cell, day, true_type, true_level, true_compliance,
pred_type, p_C, p_PP, p_SP, p_CP, lvl_PP, lvl_SP, lvl_CP, pred_level, pred_compliance, n_instances
```

PSNet-19 runs (`*_psnet19-hsi_*`) add `pred_cell` (e.g. `PP-3`) and the 18 level-class
probabilities `plvl_<protein>_<level>`, each given that protein ([04 §16](04-method-psnet.md#16-level-class-variant-psnet-19)).

`predictions_val.csv` has the same columns. It always holds predictions from a model fitted on the fold's `train` patties only. PSNet produces it naturally. Baselines, which select components on `train ∪ val`, produce it with one extra fit on `train`.

E0 audit runs use `config.yaml`, `environment.json`, `run.log`, `splits.json` and
`DONE`, but replace the T0–T3 prediction files with `probe_predictions.csv`,
`probe_repeats.csv`, `probe_permutations.csv`, `probe_summary.csv`,
`white_reference_curves.csv`, `white_reference_summary.csv`, `pca_scores.csv`,
`pca_variance.csv`, `metrics.json`, `audit_report.md` and three figures.
Their split file records observed and null day labels and test-fold assignments
in a shared patty-code order. Environment metadata includes cache/catalogue and
full white-profile content hashes. See ADR-0008 for the E0-specific protocol.

M5 runs additionally write `config.yaml` and `fit_details/<fold-key>.json`, holding
independent outer-training and validation-only component-selection provenance.
Models are trusted local pickle payloads in the existing `models/*.pt` slots.
RH predictions add `illegal_PP`, `illegal_SP`, `illegal_CP`: these binary node
decisions determine compliance; the `lvl_*` columns remain B3 regression outputs.
The optional `PattyPredictions.compliance_by_protein` field carries those decisions.
E7 saves `permuted_labels.json`; its fold digest matches unpermuted repeat 0, while
its catalogue digest describes permuted labels. The original catalogue digest is
retained in environment metadata. `evaluation.baseline_reporting` writes the M5
gate review from completed runs; `evaluation.reporting.write_full_report` writes
the M10 report (tables A–H) from a manifest of completed runs.

PSNet `fit_details/` files additionally record fitting codes, fixed validation
indices, selected epochs, device and precision. `train-final` writes `model.pt`,
`training_log.csv`, `fit_details.json`, configuration, environment and `DONE`;
its environment identifies the reference P1 run. It produces no test metrics.
`predict` writes decisions and checkpoint provenance to a separate completed run.
`evaluation.psnet_reporting.write_psnet_review` validates the M6 artifacts and
writes a comparison with B1, explicitly retaining the pending PSNet P3 limitation.
`evaluation.robustness_reporting` supplies the M7 E3 report from eight completed
P1/P3 runs. It checks matching folds, catalogue/cache hashes, patty metadata and
within-model configurations (excluding the protocol allowlist). P3 requires one
held-out day per fold with that day absent from fitting and validation. Overall
P3 metrics pool predictions; per-day metrics include class support. Outputs
include CSV tables, a source-run manifest, Markdown and a final `DONE` marker.

A5 uses `evaluate --config configs/ablations/a5_aggregation.yaml --protocol p1
--reference-run RUN --device DEVICE`. It restores each P1 checkpoint and predicts
all held-out pixels once. `inference.aggregate_variants` applies mean probabilities,
majority vote and softmax of mean raw logits to those same outputs. Raw logits
avoid the rounding and probability-floor errors of saved float16 probabilities.
`evaluation.ablation_reporting` writes the three prediction/metric tables and
the comparison. Mean replay must match the reference's identities, metadata and
categorical decisions exactly, with numerical differences within 1e-6 absolute
plus relative tolerance. Dataset, folds, configuration, statistics provenance,
wavelengths and device type are checked before accepting a replay. No fitting,
checkpoint modification or test-based choice of aggregation occurs.

A3 configures `preprocess.channels` as `[snv]` or `[sg1]`. Channel construction
and train-only standardisation retain only the selected channel; SG1 remains
the first derivative of the SNV spectrum. The stem accepts one input channel,
while every other layer and training setting stays fixed. Single-channel models
have 107,655 parameters versus 107,879 for the primary two-channel model.
Checkpoints retain their channel configuration and fitted statistics, so both
variants and existing two-channel checkpoints use the same restricted loader.
`report --section channels` requires all three completed P1 runs, matching their
data, device, folds, prediction metadata, seeds and validation subsets. It permits
only channel selection and the protocol allowlist to differ, and retains both
variants with paired per-repeat changes instead of choosing a test-score winner.

A2 uses `configs/ablations/a2_no_augmentation.yaml` with the ordinary PSNet
evaluation loop. `training.augment: false` disables both sampler binning and
batch-level spectral transforms. `report --section augmentation` compares two
completed P1 runs, requiring matching non-augmentation configuration, data,
device, folds, prediction metadata, seeds, statistics provenance and validation
subsets. It writes mean metrics, paired per-repeat changes, a source manifest
and a report; it makes no test-based configuration choice.

**Pipeline state, full report and exports** ([ADR-0013](adr/0013-end-to-end-pipeline-outputs-and-menu.md)):

```
runs/full-run/
├── state.json                manifest entries (dotted keys), the inputs each stage used,
│                             and a history of executed stages with durations
├── manifest.json             the same entries as a nested report manifest
├── archive/state-<time>.json the state a fresh run started over from (ADR-0017)
└── ladder-<tag>/             resumable ladder, confirmation and final-model progress
runs/full-report-<tag>/       immutable full report: tables/A_headline … I_level_classes (.csv, .md),
                              figures/, run_manifest.json, source_hashes.json, README.md, DONE
outputs/<YYYYmmdd-HHMMSS>_<name>/
├── README.md                 index, headline table and the required caveat
├── manifest.json             the runs the export was made from
├── figures/comparison/       T1, T2, T3 by model and protocol; detection by level; ablations; S1
├── figures/models/<model>/<protocol>/  confusion_type, confusion_compliance, levels, cells,
│                             per_day (P3), PSNet loss, validation, loss_per_fit (training for
│                             older logs), PSNet-19 confusion_cells, confusion_levels PNGs
├── figures/{controls,ablations,ladder,confirmation,audit,maps,importance}/
├── tables/                   metrics_by_model, ablations, sensitivity_s1, importance (.csv, .md)
├── data/models/<model>/<protocol>/  predictions.csv, metrics.json, fold_metrics.csv
├── report/                   copy of runs/full-report-<tag>/ when it exists
└── reports/<name>/           copies of the E3, A2 and A3 reviews
outputs/README.md             list of exports, newest first
```

`runs/superseded.json` lists runs that a re-run stage replaced, with the reason and the replacing run. Completed runs stay immutable, so the mark lives in this index; `runs` shows them as `old`, and the menu hides them. Replayed ensemble members are stored as a path and SHA-256 of the source checkpoint, not copied ([ADR-0015](adr/0015-parallel-folds-and-process-runtime.md)).

`<tag>` is a hash of the primary manifest and of the ladder rules (`LADDER_RULES`, [ADR-0016](adr/0016-rung-comparison-by-inner-accuracy.md)), so a changed input or rule starts a new ladder state
and report instead of overwriting an old one. Figures are drawn by `evaluation.figures`
from saved run files only. `export` and `plots` can therefore redraw them at any time.

## 8. Data flow

```mermaid
flowchart LR
  A[Datasets/Burger-Dataset] -->|catalog| B[catalog.csv]
  A -->|cache| C[pixel + scan caches]
  B -->|make_folds| D[splits.json]
  C --> E[InstanceSource]
  D --> F[experiments.evaluate]
  E --> F
  F -->|fit / predict per fold| G[PattyModel]
  G --> H[predictions.csv]
  H --> I[evaluation.metrics]
  I --> J[metrics.json, fold_metrics.csv]
  J --> K[experiments.compare / report]
  G -->|instance outputs| L[interpretation.maps]
```

## 9. Command-line interface

`python -m data_in_beef <command> [options]`. Every command logs to stderr, writes outputs to a run directory, the cache or `outputs/`, and exits non-zero on failure.

**Interactive menu.** `python -m data_in_beef` without a command, in an interactive terminal, opens an arrow-key menu (`menu` opens it explicitly). Each choice is translated into one of the commands below, printed, and run through the same dispatcher. Up/Down move, Enter selects, Space ticks, `a` ticks all, Esc goes back. Without a terminal, a command is still required.

**Whole project**

| Command | Does | Key options |
|---|---|---|
| `menu` | Interactive menu: environment check, plan, full run, selected stages, one experiment, export, plots, run list, prediction, open `outputs/` | — |
| `full-run` | Runs every stage end to end: catalogue and cache, E0, baselines, PSNet, controls, PSNet-19 and the combined model (default; `--no-combined` leaves them out, [ADR-0021](adr/0021-combined-model-in-the-full-run.md)), microNIR, fusion, ablations, maps, importance, S1, the E3/A2/A3 reviews, then the ladder (if triggered), confirmation, final models and the full report. Finally exports every figure and table to `outputs/`. Resumable: a stage is skipped while its runs are complete and its inputs unchanged. With `--adopt`, completed runs are reused only when their saved configuration still matches the current preset; downstream stages of anything re-run are re-run too. Before starting, it asks whether to **reuse** earlier results or start a **fresh** run, which trains every stage and ladder run again, archives the old state and marks replaced runs old ([ADR-0017](adr/0017-reuse-or-fresh-runs.md)); `--reuse`/`--fresh` answer in advance and are required without a terminal. Refuses to start while another experiment is writing to `runs/` | `--device`, `--reuse` \| `--fresh`, `--adopt YAML`, `--state DIR`, `--out DIR`, `--dry-run`, `--no-combined`, `--no-ladder`, `--only STAGE …`, `--no-export`, `--workers N\|auto`, `--force` |
| `status` | Shows each stage as done, adopt, run or rerun, with the reason; `--fresh` shows the fresh plan | `--state`, `--adopt`, `--fresh`, `--no-combined` |
| `export` | Copies and draws every figure and table of a pipeline state (or a manifest) into a new `outputs/<stamp>_<name>/` folder with a `README.md` index | `--state` or `--manifest`, `--out`, `--name` |
| `plots` | Draws the figures of any completed run (confusion matrices, level scatter, per-cell accuracy, held-out days, loss and validation diagrams) | `RUN …`, `--out` |
| `runs` | Lists run directories with completion state and T1/T2/T3 means | `--filter`, `--all` |
| `doctor` | Checks Python, packages, CUDA, dataset, cache and folders | `--data-root` |

**Single steps**

| Command | Does | Key options |
|---|---|---|
| `catalog` | Builds `data/interim/catalog.csv` and validates counts (240; 10 per protein cell; 60 C; the day table of [02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound)) | `--data-root` |
| `cache` | Builds the HSI pixel cache and the microNIR scan cache, with a manifest | `--force` |
| `splits` | Writes the folds of a protocol for inspection | `--protocol {p1,p2,p3}` |
| `audit` | E0 confound audit | `--config configs/audit.yaml` |
| `evaluate` | Runs a model config over a protocol; folds run in parallel worker processes with identical results ([ADR-0015](adr/0015-parallel-folds-and-process-runtime.md)) | `--config`, `--protocol`, `--repeats`, `--device`, `--workers N\|auto` |
| `train-final` | Trains the final all-patty model using a completed P1 run's median best epoch | `--config`, `--run`, `--device` |
| `predict` | Predicts patties with a saved model | `--model`, `--codes …` or `--all`, `--device` |
| `sensitivity` | Inner-only S1 sensitivity | `--config`, `--device` |
| `importance` | Band importance for a run | `--run` |
| `maps` | Chemical maps from a run's instance outputs | `--run`, `--codes` |
| `fuse` | Late fusion (E8) or stacking (R4) of two completed runs with identical splits → a new run directory | `RUN_A RUN_B`, `--weights {equal,inner}` |
| `combine` | Protein type of one run with the level classes of a PSNet-19 run ([ADR-0019](adr/0019-combined-type-and-level-models.md)) → a new run directory. Of several level runs, the best on inner validation is used, and all scores are saved in `level_selection.csv`. `--level-width` lets the type run's regressed level steer the level class ([ADR-0020](adr/0020-level-steered-by-b3.md)) | `--type-run RUN`, `--level-run RUN …`, `--level-width {none,inner,PCT}` |
| `report` | E3 robustness, A2 augmentation and A3 channel comparisons; with `--manifest`, the full tables A–H, hypotheses and targets | `RUN …` or `--manifest`, `--section {all,robustness,augmentation,channels}`, `--out` |

## 10. Caches

The caches are built once by `cache` and read through memory maps:

```
data/interim/
├── catalog.csv                 240 rows: code, protein, level, replicate, cell, day, n_pixels, file paths
├── hsi_pixels_f32.npy          (559855, 256) float32, ~573 MB, rows grouped by patty in catalogue order
├── hsi_pixel_index.csv         code, start, stop (row range into hsi_pixels_f32.npy)
├── hsi_pixel_coords_i16.npy    (559855, 2) int16, (row, col) from np.argwhere(mask)
├── hsi_means_f32.npy           (240, 256) float32 from All_mean.mat/hsAll, catalogue order
├── micronir_f32.npy            (1200, 125) float32 absorbance
├── micronir_index.csv          code, scan, timestamp, temperature
└── manifest.json               builder version, source file sizes and mtimes, SHA-256 of every output
```

- **Pixel source:** pixels come from `unfolded/*-2D.mat`, the files with the authors' dead-pixel and spike repairs.
- **Coordinate check:** coordinates come from the mask. `cache` checks that the row count equals the mask sum for every patty.
- **Bands stored:** all 256 bands are kept, and band selection is a source parameter. Decision record: [ADR-0005](adr/0005-pixel-cache-format.md).
- **Integrity on open:** `open_cache()` verifies the manifest, its version, the array shapes and the catalogue hash. A mismatch raises `CacheIntegrityError` with the fix: run `cache --force`.

## 11. Synthetic test dataset

`tests/conftest.py` builds a miniature dataset in `tmp_path` with the **real layout and file formats**:

- **Patties:** 2 per cell (38 in total).
- **Spectra:** small cubes (e.g. 12 × 16 × 256) with masks; unfolded and mean files consistent with them; a matching `All_mean.mat`; an `All_data.csv` with BOM, decimal commas and trailing empty rows; day folders.
- **Signal:** each class gets a known, separable spectral bump, so tests can assert that the models learn it.

All integration tests and the default test gate run on this fixture. Tests against the real dataset carry the `realdata` marker and run only when `DIB_DATA_ROOT` is set.

## 12. Performance budget

| Item | Budget |
|---|---|
| `catalog` | < 10 s |
| `cache` (reading 240 unfolded files) | < 5 min, run once |
| HSI pixel cache in RAM | ~0.6 GB (memory-mapped) |
| PSNet per fold | < 2 min on the RTX 5070 laptop GPU |
| P1 (25 folds) | < 1 h |
| Baselines, P1 | < 5 min on CPU |

**M6 measurements (2026-12-05):** on the RTX 5070 laptop GPU, P1 fitting took
30.87 minutes total across 25 folds (median 66.77 s, mean 74.08 s, maximum
359.54 s). P2 took 10.98 minutes across ten splits (median 57.01 s, mean
65.87 s, maximum 147.38 s). These fitting times include preprocessing and
validation but exclude final test inference and output writing.

The two-minute per-fold figure is a steady-state target, not a hard upper bound
on this laptop. P1 had a prolonged slowdown in repeat 2, fold 4; changing only
that process's execution-speed power policy restored epoch times from about
10 s to 1.1 s. The experimental configuration and folds were unchanged, and the
slow interval is retained in the recorded timings. P1 stayed within its one-hour
total budget. Future timing comparisons should record the power policy and
avoid treating the slowest observed fold as steady-state throughput.

Pre-processing during training runs on the GPU in float32, using
`spectra.preprocess_torch`. The SG filter multiplies by the exact linear operator
for `mode="interp"`, including edge handling. A unit test checks the NumPy and
torch implementations against each other (`atol = 1e-5`). Network operations
use bfloat16 autocast on CUDA. [ADR-0010](adr/0010-psnet-training-and-checkpoints.md)
records the training, validation and checkpoint boundaries.

## 13. Extension points

- **New model:** implement `PattyModel`, add a typed model configuration and an experiment factory. No change to the evaluation loop is needed.
- **New input representation:** implement `InstanceSource`.
- **Fusion and stacking:** these operate on completed runs through `fuse`, so they need no model code. `fuse` refuses runs whose `splits.json` hashes differ.
- **New protocol:** add a generator to `splits.py`, together with its invariants and tests.
- **Calibration transfer (future work):** a source pair plus a new protocol that trains on one instrument and tests on the other. The patty codes are shared, so the splits carry over.
