# 0007 — Pre-declared improvement ladder

- Status: Accepted
- Date: 2026-11-28

## Context

- **The goal is to beat the published results** ([05 §11](../05-evaluation-protocol.md#11-targets-against-the-published-results)). If the first PSNet run falls short, the natural reaction is to keep changing things until the numbers improve.
- **With only 240 patties, that loop overfits the evaluation itself.** Every change judged on the outer test folds leaks test information into the model choice, the "garden of forking paths". The result would look better than the method really is. That is exactly the kind of optimism we criticise in single-split, best-of reporting.

## Decision

Fix now, before any PSNet result exists, a **ladder of improvement rungs**:

| Rung | Change |
|---|---|
| R1 | seed ensemble |
| R2 | binned test-time inference |
| R3 | attention-pooling head |
| R4 | stacking with the reference model |

The technical definitions are in [04 §15](../04-method-psnet.md#15-improvement-ladder-rungs). The governance rules are in [05 §12](../05-evaluation-protocol.md#12-improvement-ladder):

- **Trigger:** a rung is run only after a missed target.
- **Order:** one rung at a time, in the fixed order.
- **Stop:** at the first rung that meets all targets.
- **Report:** every rung that was run.
- **Inner validation:** any choice inside a rung uses inner validation only.
- **Confirmation:** the selected configuration is confirmed on fresh CV repeats (P1 repeats 5–9, P2 seeds 10–19), and the headline numbers come from those runs.

## Consequences

- The improvement effort is bounded and auditable. A reader can see how many attempts were made.
- The targets may remain unmet after R4. In that case the report says so, and the decision rules of [05 §9](../05-evaluation-protocol.md#9-pre-registered-hypotheses-and-decision-rules) apply.
- The confirmation runs cost one extra P1 + P2 evaluation. They limit, but cannot remove, selection bias, because the patties are the same.
- Any lever not on the ladder needs a new ADR **before** it is tried.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Free tuning judged on outer CV | Optimistically biased. This is the forking-paths problem. |
| Full nested selection over all rungs inside every outer fold | Clean, but about 4× the compute, plus rungs that depend on each other. The confirmation repeats are an acceptable compromise. |
| A held-out lockbox set of patties | 20 % of 240 is 48 patties, too few for a stable estimate; it would also shrink training further |
