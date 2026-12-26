# Architecture decision records

An ADR records one significant decision: its context, the decision itself, its consequences, and the alternatives that were rejected.

- **When to write one:** for any decision that changes the method, the evaluation, the data format or the dependencies.
- **Changing a decision:** ADRs are never edited after acceptance, apart from status links. To change a decision, add a new ADR that supersedes the old one.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-psnet-primary-algorithm.md) | PSNet, a pixel-level multi-task 1D CNN, is the primary algorithm | Accepted |
| [0002](0002-patty-is-the-unit-of-analysis.md) | The patty is the unit of analysis | Accepted |
| [0003](0003-acquisition-day-confound.md) | Acquisition-day confound: audit and leave-one-day-out stress test | Accepted |
| [0004](0004-python-stack.md) | Python stack: NumPy / SciPy / scikit-learn / PyTorch | Accepted |
| [0005](0005-pixel-cache-format.md) | Pixel cache: one memory-mapped float32 array with a CSV index | Accepted |
| [0006](0006-late-fusion-of-instruments.md) | Late fusion of HSI and microNIR at the patty level | Accepted |
| [0007](0007-pre-declared-improvement-ladder.md) | Pre-declared improvement ladder | Accepted; cumulative rungs and exhausted-ladder handling superseded by 0014 |
| [0008](0008-fixed-confound-audit-probe.md) | Fixed component count and saved randomisation for the E0 day probe | Accepted |
| [0009](0009-baseline-selection-and-hierarchy.md) | Baseline selection, hierarchy outputs and permutation control | Accepted |
| [0010](0010-psnet-training-and-checkpoints.md) | PSNet training, validation and checkpoint boundaries | Accepted |
| [0011](0011-remaining-experiment-details.md) | Fixed details for the remaining experiments | Accepted; A1 draw count superseded by 0012 |
| [0012](0012-equal-optimisation-budget.md) | Equal optimisation budget for every PSNet input | Accepted |
| [0013](0013-end-to-end-pipeline-outputs-and-menu.md) | End-to-end pipeline, run reuse, outputs folder and interactive menu | Accepted |
| [0014](0014-ladder-revision-and-calibrated-stacking.md) | Ladder revision: best-so-far rungs, calibrated stacking, aims and the exhausted ladder | Accepted; the comparison score amended by 0016 |
| [0015](0015-parallel-folds-and-process-runtime.md) | Parallel fold workers and process runtime settings | Accepted |
| [0016](0016-rung-comparison-by-inner-accuracy.md) | Ladder rungs are compared by inner-validation balanced accuracy | Accepted |
| [0017](0017-reuse-or-fresh-runs.md) | Every full run asks: reuse earlier results or start fresh | Accepted |
| [0018](0018-level-classes-psnet19.md) | PSNet-19: protein type and level class as 19 classes | Accepted; its place outside `full-run` replaced by 0021 |
| [0019](0019-combined-type-and-level-models.md) | Combined model: B1 names the protein, PSNet-19 names the level | Accepted |
| [0020](0020-level-steered-by-b3.md) | B3 steers the level class of the combined model | Accepted |
| [0021](0021-combined-model-in-the-full-run.md) | The combined model is part of every full run by default | Accepted |

## Template

```markdown
# NNNN — Title

- Status: Proposed | Accepted | Superseded by NNNN
- Date: YYYY-MM-DD

## Context
What forces are at play? What facts (with references) constrain the choice?

## Decision
The decision, stated in one or two sentences, then details.

## Consequences
What becomes easier, what becomes harder, what must now be done.

## Alternatives considered
Each alternative with the reason it was rejected.
```
