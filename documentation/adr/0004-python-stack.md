# 0004 — Python stack: NumPy / SciPy / scikit-learn / PyTorch

- Status: Accepted
- Date: 2026-11-28

## Context

- **What the reference study used:** PLS_Toolbox, a commercial package, in MATLAB R2024a.
- **What is available here:**
  - MATLAB R2025b (no PLS_Toolbox licence assumed);
  - Python 3.14 with numpy, scipy, pandas, scikit-learn, torch (CUDA 13) and matplotlib;
  - an NVIDIA RTX 5070 Laptop GPU with 8 GB.
- **File formats:** the data files are MATLAB v5 `.mat`, which `scipy.io.loadmat` reads; PNG masks; and a CSV.

## Decision

Implement everything in Python:

| Library | Used for |
|---|---|
| NumPy and SciPy | arrays, Savitzky–Golay, `.mat` reading, statistics |
| pandas | tables |
| scikit-learn | baselines (`PLSRegression`, `PCA`, `LinearDiscriminantAnalysis`) and stratified splitting |
| PyTorch | PSNet |
| matplotlib | figures |
| Pillow | masks |
| PyYAML | configuration |

The CLI uses the standard library `argparse`. Any further runtime dependency needs a new ADR.

## Consequences

- The baselines are reimplementations, not the original toolbox. Known differences are recorded and reported, for example the argmax decision rule versus PLS_Toolbox's probability-of-membership rule ([05 §6](../05-evaluation-protocol.md#6-baselines-reference-models)).
- One language for data, models, evaluation and tests keeps the pipeline reproducible and testable in CI.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| MATLAB with PLS_Toolbox | Commercial licence; hard to test in CI; PSNet would need a second language |
| Hydra or pydantic for configuration | Not installed and not needed. Frozen dataclasses with a strict loader are enough. |
| PyTorch Lightning | Hides the training loop that must enforce the leakage rules. The plain loop is small. |
