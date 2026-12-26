# ADR-0018 — PSNet-19: protein type and level class as 19 classes

- Status: Accepted. Adds a model variant; the pre-registered primary PSNet of [ADR-0001](0001-psnet-primary-algorithm.md) and its results stay as they are.
- Date: 2026-12-22

## Context

- The primary PSNet predicts the protein type (4 classes) and a **continuous** inclusion level. The level only becomes a decision through the 3 % threshold.
- The project now also needs the exact formulated level as a class: 1, 2, 3, 4, 5 or 6 % for each added protein.
- The dataset holds 19 such classes, not 24. Pea, soybean and chickpea each have six levels (10 patties per level). The fourth type, control, is pure beef: its level is always 0 % (60 patties).
- The training log held only the total loss, so the type and level parts, and the validation accuracy, could not be drawn.

## Decision

1. **New variant, new preset.** `configs/psnet19_hsi.yaml` sets `training.level_output: classes`. The encoder, input, sampling, augmentation, optimiser, schedule, seeds and folds equal `psnet_hsi.yaml`. The default, `regression`, is the primary PSNet, so completed runs still match their presets.
2. **Two-step output.** The type head keeps 4 logits. The level head gives 3 × 6 logits: the level class for pea, soybean and chickpea. The probability of a class is `p(type) · p(level | type)`; for the control it is `p(C)`.
3. **Loss.** Cross-entropy of the type plus cross-entropy of the level of the true protein. Controls have no level term. Both are averaged over the whole batch with `level_loss_weight = 1`, so without label smoothing the loss is exactly the negative log-likelihood of the 19 classes.
4. **Patty decision.** Pixel probabilities are averaged over the patty. The type is the most probable type, and the level is the most probable level class of that type. Compliance (T3) follows from the level class: 1–3 % is `<=3%`, 4–6 % is `>3%`.
5. **New task T4** ([05 §5](../05-evaluation-protocol.md#5-metrics)): type and level class both right, over 19 classes. Balanced accuracy is the headline. Regressed levels are rounded to the nearest class, so every model can be compared on T4.
6. **Loss and validation diagrams.** The training log records the type and level parts of the training and validation loss, and three validation accuracies. `plots` and `export` draw `loss.png`, `validation.png` and `loss_per_fit.png` from it.
7. **Fixed before any result.** All settings above were set before PSNet-19 was run on an outer fold. The results are exploratory: H1–H5, the targets G1–G8 and the improvement ladder still refer to the primary PSNet.
8. **Protocols.** P1, P2 and P3, plus the label-permutation control (E7) on P1 repeat 0.

## Consequences

- The model reports one class per patty, such as "pea, 3 %", with a probability.
- Chance level for T4 is 1/19 = 5.3 % balanced accuracy.
- Each protein level has only 10 patties, 7 of them for training per P1 fold (2 for testing, 1 for validation). Exact-level results are therefore noisy.
- Cross-entropy ignores the order of the levels: confusing 3 % with 4 % costs as much as 3 % with 6 %. `t4_level_within_1` shows how large the errors are.
- **P3 cannot test every class.** Some days hold every patty of a class (for example, all PP-1 and PP-2 on `250122`). When such a day is held out, the model has never seen that class and cannot name it.
- The ladder, S1, A5 and instrument fusion are defined for regressed levels and refuse PSNet-19 runs.
- PSNet-19 is not a stage of `full-run`. It is run with `evaluate`, so the existing pipeline state and ladder stay valid. *(Replaced by [ADR-0021](0021-combined-model-in-the-full-run.md): it is now a default stage.)*

## Alternatives considered

- **One flat head with 19 outputs.** Rejected: it does not share the type decision between levels, and the type probability would only exist as a sum. The two-step form gives the same 19 probabilities.
- **24 classes (four types × six levels).** Rejected: control patties with 1–6 % do not exist.
- **Replace the primary PSNet.** Rejected: it would invalidate the pre-registered hypotheses and every completed run.
- **Ordinal loss.** Not used now: the request is for plain level classes. It is a possible later variant.
