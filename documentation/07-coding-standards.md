# 07 — Coding standards

These rules apply to everything under `src/`, `tests/` and `configs/`. Where a rule conflicts with a tool default, the rule wins. Configure the tool accordingly in `pyproject.toml`.

## 1. Language and tooling

| Item | Rule |
|---|---|
| Python | `requires-python = ">=3.12"`; developed and tested on 3.14 |
| Layout | `src/` layout, package `data_in_beef`, installed editable (`pip install -e ".[dev]"`) |
| Formatter | `ruff format`, line length **100** |
| Linter | `ruff check` with rule sets `E, W, F, I, UP, B, SIM, C4, NPY, PT, RUF, D, PL` (pydocstyle convention `numpy`); per-file ignores only with a comment explaining why |
| Types | `mypy --strict` on `src/`; tests are type-checked non-strictly |
| Tests | `pytest`, `pytest-cov`; markers `slow`, `gpu`, `realdata` |
| Gate | `ruff format --check && ruff check && mypy src && pytest -m "not slow and not gpu and not realdata"` must pass before every commit to `master` |

**Dependencies:**

- **Runtime:** numpy, scipy, pandas, scikit-learn, torch, matplotlib, pillow, pyyaml.
- **Dev:** pytest, pytest-cov, ruff, mypy, types-PyYAML, pandas-stubs.
- **Adding more:** a new runtime dependency needs an ADR.

## 2. Naming

- **Domain vocabulary is fixed** and must be used everywhere, in identifiers, docstrings and logs:
  - **patty**, not sample or burger;
  - **pixel** for HSI and **scan** for microNIR, or **instance** generically;
  - **level** for % w/w, and **protein**, **cell**, **day**, **fold**, **repeat**, **protocol**.
- **Python conventions:** modules and functions `snake_case`, classes `PascalCase`, constants `UPPER_SNAKE` (living in `domain.py` unless local).
- **Array names** carry their meaning, not just `X`:
  - `spectra` is `(n_instances, n_bands)`;
  - `type_proba` is `(n, 4)`;
  - `level_by_protein` is `(n, 3)`.
  - Use `X` and `y` only inside scikit-learn-style `fit` / `predict` signatures.
- **Unit suffixes** where ambiguous: `wavelengths_nm`, `level_pct`, `elapsed_s`.
- **Booleans** read as predicates: `is_control`, `has_coords`.
- **No abbreviations** beyond the established ones: SNV, MSC, SG, PLS, PCA, LDA, HSI, NIR, LV, CV, BA, RMSE, RPD.

## 3. Functions, classes and state

- **Prefer pure functions.** A function takes arrays and config values and returns arrays. It does not read files, globals or the clock.
- **Fitted state lives in objects** with an explicit `fit` / `transform` (or `fit` / `predict`) split. Nothing data-dependent is computed at import time or in `__init__`.
- **Configuration is passed explicitly.** Use typed, frozen dataclasses (`@dataclass(frozen=True, slots=True)`). There are no module-level mutable singletons and no reading of environment variables outside `config.py`.
- **Keep it small.** Functions stay under ~50 lines and modules under ~400. Split when a unit has more than one reason to change.
- **No speculative abstraction.** Add an interface only when there are two implementations. `InstanceSource` and `PattyModel` qualify.
- **Composition over inheritance.** The only inheritance is from `torch.nn.Module`, scikit-learn base classes and the exception hierarchy.
- **Public API.** Every package `__init__.py` declares `__all__`. Names starting with `_` are private and must not be imported across packages. Imports are always absolute (`from data_in_beef.spectra.preprocess import snv`).

## 4. Types and array contracts

- Every public function is fully annotated. Use `numpy.typing.NDArray[np.float32]` and friends, not bare `np.ndarray`.
- **Shapes, dtypes and units** go in the docstring for every array argument and return value, and are checked at module boundaries:

```python
def snv(spectra: NDArray[np.float32]) -> NDArray[np.float32]:
    """Standard normal variate, applied per spectrum.

    Parameters
    ----------
    spectra : (n_instances, n_bands) float32
        Reflectance or absorbance spectra.

    Returns
    -------
    (n_instances, n_bands) float32
        Each row centred to mean 0 and scaled to unit standard deviation.
    """
```

- **Dtypes:** spectra are `float32` end to end. Statistics, metrics and fitted chemometric models use `float64`. Do not mix them silently; cast explicitly.
- **Enums** (`Protein`, `Compliance`) are used instead of magic integers or strings. The class order `[C, PP, SP, CP]` is defined once, in `domain.py`.

## 5. Leakage rules (non-negotiable)

1. **Patty codes, not row indices.** Split functions return patty codes. Rows are always looked up through the catalogue and the source.
2. **Assert disjointness at runtime.** `experiments.evaluate` calls `validate_folds` before any training, and the trainer re-asserts train/val/test disjointness. Violations raise `LeakageError`.
3. **Fit only on training patties.** Anything with `fit` is fitted only on the current fold's training patties. That includes standardisation statistics, PCA, PLS, LDA, component counts and early stopping.
4. **Folds come from `splits.json` only.** No code path may reshuffle or regenerate folds inside a run.
5. **No peeking at test patties.** Test patties are predicted exactly once per fold, after training ends. No metric on test patties is logged during training.
6. **Augmentation stays within a patty.** It never mixes pixels across patties.

Each rule has at least one unit test that constructs a violation and expects the error.

## 6. Randomness and reproducibility

- **No hidden randomness.** Every stochastic function takes an explicit `np.random.Generator` or `seed: int`. Global `np.random.*`, `random.*` or unseeded torch calls are forbidden. Ruff rule `NPY002` is enabled.
- **Seeds are derived, never hard-coded:** `seed = base_seed + 1000 * repeat + fold`. `utils.seeding.seed_everything(seed)` sets Python, NumPy and torch, and configures deterministic torch algorithms (`warn_only=True`).
- **Runs are reproducible from their directory.** Every run records config, splits, seeds, package versions, GPU, git commit and dirty flag, catalogue hash and cache hash. Re-running the same config on the same commit must give identical patty predictions on CPU, and predictions within floating-point tolerance on GPU.

## 7. Errors, logging and output

- **Exception hierarchy** in `errors.py`:
  - `DataInBeefError`
  - ├─ `DatasetLayoutError`
  - ├─ `CacheIntegrityError`
  - ├─ `ConfigError`
  - └─ `LeakageError`
- **Fail fast** with a message that says what was expected, what was found, and how to fix it, e.g. `"run python -m data_in_beef cache --force"`.
- **Never** swallow exceptions with a bare `except`. Catch only what you can handle, and re-raise with context (`raise … from err`).
- **Validate inputs at boundaries:** file readers, config loading, `InstanceSource` constructors and public model methods. Internal functions trust their callers.
- **Logging:**
  - Use stdlib `logging` with `logger = logging.getLogger(__name__)` in every module.
  - `print` is allowed only in `cli.py`, for the final summary.
  - Use INFO for progress, one line per fold or epoch at most. Use DEBUG for detail and WARNING for recoverable anomalies.
  - Never log inside per-pixel loops, and never log test-patty metrics during training.

## 8. Testing

**Layout:** `tests/unit/test_<module>.py` mirrors `src/data_in_beef/<package>/<module>.py`, and `tests/integration/` holds end-to-end tests.

**Required tests.** The implementation is not complete without these:

| Area | Test |
|---|---|
| Domain | `parse_code` for normal codes and **controls `10101`–`10160`** (level 0, replicate 1–60); compliance at levels 3 → `<=3%` and 4 → `>3%`, and at predicted 3.49 / 3.51 |
| Catalogue (`realdata`) | 240 patties; 10 per protein cell; 60 C; the day table of [02 §7](02-dataset.md#7-acquisition-days-and-the-day-confound) |
| HSI readers (`realdata`) | `unfolded == cube[mask]` row-major for ≥ 99 % of rows; pixel counts equal mask sums; `hsAllrec == hsAll[:, 32:]` |
| microNIR reader | BOM, decimal commas, 5 trailing empty rows dropped, 1,200 scans, codes parsed from `XXXXX-r.sam` |
| Pre-processing | SNV rows have mean 0 and SD 1; SG matches `scipy.signal.savgol_filter`; NumPy and torch implementations agree (`atol = 1e-5`) |
| Splits | disjointness; stratification (P1: exactly 2 per protein cell + 12 C per test fold); P3 class coverage; JSON round-trip; deliberate overlap raises `LeakageError` |
| Metrics | hand-computed confusion matrices, Se/Sp, balanced accuracy, RMSE, RPD; corrected t-test against a worked example |
| Inference | aggregation (mean probabilities, median level); level read from the predicted protein; control → level 0 |
| PSNet | output shapes for L = 224 and L = 125; parameter count in [80 k, 150 k]; overfits a single batch (loss → ~0) |
| Trainer | early stopping restores the best epoch; deterministic on CPU (two runs give identical weights) |
| Architecture | the import graph matches [06 §4](06-software-architecture.md#4-dependency-rules) |
| End-to-end | on the synthetic fixture: `catalog` → `cache` → `evaluate` (P1, 1 repeat, tiny model) produces a complete run directory with above-chance accuracy |

**Rules:**

- Tests are deterministic, independent, and run in < 60 s total for the default marker set.
- Use the synthetic fixture ([06 §11](06-software-architecture.md#11-synthetic-test-dataset)). Do not mock NumPy or pandas.
- Coverage: ≥ 90 % for `domain`, `spectra`, `splits`, `evaluation` and `inference`; ≥ 75 % overall.

## 9. Performance

- **Vectorise.** There are no Python loops over pixels or bands. Loops over patties (240) or folds are fine.
- **Memory-map the pixel cache.** Never load all cubes into memory. Read `.mat` files one at a time.
- **Keep the GPU fed.** Pre-processing and augmentation run on the GPU in batches. Use `pin_memory=True`. Move data to the device once per batch.
- **Measure before optimising.** Use `python -m cProfile` or `torch.profiler`. Record budgets in [06 §12](06-software-architecture.md#12-performance-budget).

## 10. Notebooks

- **What they are for:** `notebooks/` is for exploration and figure drafts only. Notebooks import from `data_in_beef` and contain no logic that results depend on.
- **Naming:** `NN-short-topic.ipynb`, e.g. `01-explore-mean-spectra.ipynb`.
- **Before committing:** strip outputs (`nbstripout` or *Clear All Outputs*).
- **Results:** reported numbers always come from run directories, never from notebook cells.

## 11. Comments and documentation

- **Comments explain *why*,** not what. Reference the specification where relevant, e.g. `# threshold 3.5: levels are integers, see 04 §7`.
- **Docstrings:** every public module, class and function has a NumPy-style docstring. Module docstrings state the module's responsibility in one sentence.
- **Change documentation with behaviour.** A change in behaviour updates the relevant `documentation/` page in the same commit. A change in a recorded decision adds a new ADR that supersedes the old one.
- **Language:** English throughout, in code, comments, docs and commit messages.

## 12. Git workflow

- **Branches:** the default branch is `master`. Work goes on short-lived branches: `feat/<topic>`, `fix/<topic>`, `exp/<experiment-id>`, `docs/<topic>`. Merge only when the gate in §1 passes.
- **Commits:** follow Conventional Commits:
  - the types are `feat`, `fix`, `refactor`, `test`, `docs`, `exp`, `chore`, `perf`, `build`, `ci`;
  - use the imperative mood and a subject under 72 characters, with a body explaining *why*;
  - example: `feat(splits): add leave-one-day-out protocol with class-coverage check`.
- **Never committed:** data, caches, run directories, model weights or PDFs. `.gitignore` covers `Datasets/`, `data/`, `runs/`, `*.pdf` and Python and tool caches.
- **Results:** experiment results are reported from run directories by the `report` command or by `full-run`. Every figure and table is exported to the git-ignored `outputs/` folder. Only the final report goes into `documentation/results/`, once the experiments are done ([ADR-0013](adr/0013-end-to-end-pipeline-outputs-and-menu.md)).
