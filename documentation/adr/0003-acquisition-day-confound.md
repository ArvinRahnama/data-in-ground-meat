# 0003 — Acquisition-day confound: audit and leave-one-day-out stress test

- Status: Accepted
- Date: 2026-11-28

## Context

Each protein type was imaged on its own days ([02 §7](../02-dataset.md#7-acquisition-days-and-the-day-confound), verified from the day folders):

- PP on `250122` and `250124`;
- SP on `250128` and `250130`;
- CP on `250130`, `250131_02` and `250204`;
- C on `250131_01`, `250204` and `250205`.

The microNIR timestamps follow the same dates.

**Why this matters:**

- **Day-level effects could separate the classes on their own.** These include illumination and white-reference drift, plus the state of the meat after thawing and storage, which is known to change spectra (Crichton 2017).
- **The reference study does not discuss this.**
- **Every class does appear on at least two days.** So leave-one-day-out evaluation still trains on all four classes.

## Decision

1. **Run an audit (E0) before any modelling:**
   - white-reference drift per day;
   - a **day probe** that classifies controls of `250131_01` vs `250205` from mean spectra, with a permutation test;
   - PCA plots of the multi-day cells.
2. **Add protocol P3, leave-one-day-out,** as a mandatory stress test for every model. Report the P1 → P3 gap.
3. **Put robustness into the method:** SNV and derivative inputs, plus tilt and band-shift augmentation ([04 §3, §6](../04-method-psnet.md#3-input-pipeline)).
4. **Pre-register hypothesis H3** (PSNet's P3 drop is no larger than the best baseline's), with a reporting rule: if the day probe is strong, P3 numbers sit next to every headline number.
5. **Include the caveat sentence** of [05 §10](../05-evaluation-protocol.md#10-reporting) in every results summary.

## Consequences

- P3 adds 8 folds per model, which is cheap.
- **Level results under P3 are partly extrapolations**, since some levels exist on only one day. They are reported with a caveat.
- **The confound cannot be fully removed** with this dataset. We can only measure its likely influence and choose the more robust model.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Ignore it, as the reference study does | Results would be uninterpretable if day signatures drive accuracy |
| Per-day re-normalisation, e.g. centring each day's spectra | Each day is nearly one class, so per-day centring would also remove the class signal |
| Domain-adversarial training against the day label | The day label is nearly collinear with the class label, so removing day information removes class information. It also adds complexity. Possible future work for the multi-day cells only. |
