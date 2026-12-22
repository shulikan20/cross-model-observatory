# algsel report: is algorithm selection in neural networks a race?

Updated 22 December 2026. Every number is in `LOG.md`, with run folders under `runs/`.

## In plain language

When two different strategies can each solve the training data, I asked whether the network's choice is a **race**: each strategy grows at its own speed, the faster one wins, and they meet only because, once one strategy fits the data, there is less error left to drive the other (they get "explained away").

1. **Two strategies of the same kind (two parities on different bits) do race.** From two separate runs, each with only one strategy available, I can predict which strategy an individual network will adopt. The prediction is as accurate as knowing what repeat runs of the same network did. Training on the combined task takes as long as the faster strategy alone. *(Confirmed on held-out initialisations, E1b.)*

2. **An abrupt strategy (parity) paired with a gradual one (a linear cue) does not race.** The race model, written as a parameter-free "clock", says the parity should be delayed many-fold once the cue is learned. Instead, in ordinary networks trained with SGD, the parity is learned 4–9× *sooner* than that. In a control network where the two pathways are physically separated, the clock is accurate to about 5%. *(Confirmed, E2.)*

3. **Why: the first strategy inflates shared output weights, and that speeds up the second.** *(Investigative, P4–P5.)*
   - Learning the cue grows the output weights of the shared hidden units about 10×. Under SGD, the update to a unit's input weights is proportional to its output weight, so the later parity is learned faster.
   - The speed-up survives even when the cue is useless while the parity is being learned.
   - Resetting just the output layer removes 85–90% of it; resetting the hidden layer does not.
   - Random-label pretraining does nothing.
   - Simply multiplying the output weights at initialisation reproduces it.

4. **Whether strategies cooperate or compete depends on the optimiser, not only on the strategies.** *(Confirmed, E4, 8/8 criteria.)*
   - Under SGD, the cue accelerates the parity (×1.5–1.9).
   - Under Adam, which normalises away gradient scale, the same cue *slows* the parity (×0.5–0.7), and output scaling has no effect.

5. **A combined model only partly predicts the size of the effect.** "Explaining-away × scale speed-up", with the scale speed-up calibrated separately, removes about 70–90% of the clock's error on fresh seeds. It still misses the pre-registered ±0.25 band, always in the facilitation direction. *(E3: partial.)*

6. **Removing the scale channel removes the facilitation.** *(Investigative, P9.)* With the output layer frozen, the plain clock is roughly right again (R ≈ −0.12 to −0.16), and a strong cue then *blocks* the parity entirely. Any facilitation that doesn't go through scale is at most about ×1.15.

7. **Under Adam, mixed preferences are only a slower transient.** *(Investigative, P7, P8, P10.)* Early stops make Adam look like it produces lasting coexistence of both strategies. With a long fixed budget, every network still ends up using one strategy (H6 falsified).

8. **The initial weights carry only part of the outcome.** *(Exploratory, replicated on one held-out set.)* A closed-form alignment score computed from the initial weights rank-correlates about 0.3–0.6 with which parity is learned faster. It predicts the adopted strategy only about 60% of the time, against about 85% from the isolated runs.

9. **The analysis code checks out.** An independent re-implementation of E2's statistic, written from the protocol text alone, reproduces every number. This rules out analysis bugs; it is not an independent replication.

## Hypothesis board

| id | claim | status |
|---|---|---|
| H1-pop | the strategy that is faster in isolation is adopted (population level) | **confirmed** for induction vs lookup in transformers (E5, 10/10) |
| H1 a–c | same-kind strategies race (winner predictable from isolated runs; no speed-up or slow-down; winner-take-all) | **confirmed** on held-out initialisations (E1b); not independently replicated |
| H1-e | explained-away clock for abrupt + gradual strategies | **falsified** in shared-unit SGD networks (E2); holds with separated pathways; SGD-specific (P6) |
| H2 | strategies interact through shared parameters | **supported**: facilitation under SGD, competition under Adam (E2, E4) |
| H0 | adoption unrelated to isolated kinetics | **rejected** for same-kind pairs |
| H4 | facilitation through the cue's input to the parity units, strict "degree 3 → 2" version | strict form **falsified** (P3) |
| H4′ | facilitation needs the valid cue during parity learning | **not necessary** (P4) |
| H5 | facilitation is carried by output-weight growth (scale) | **supported**: causal decomposition (P5), optimiser dependence confirmed (E4); quantitative model partial (E3) |
| H6 | gradient-normalising optimisers produce lasting coexistence | **falsified** (P10: transient only) |
| H3 | long training re-selects toward the simpler solution | not yet tested |

## Failures and diagnoses
- **E1: positive control failed narrowly.** Diagnosis: grid ties in the measurement. Fixed, and re-tested on fresh seeds (E1b).
- **E2: one control cell was uninterpretable** (too many runs where neither the network nor the clock reached the threshold); the summary line missed this rule. Disclosed.
- **E3: partial.** The calibration range was checked and is not the cause. Remaining candidates:
  - (i) the distribution of the output weights across units, beyond their norm;
  - (ii) a small extra push from the valid cue;
  - (iii) changes in the hidden layer's activation statistics.
- **Gradient-signal diagnostic (P4):** too insensitive; dropped. Diagnosis: measurement sensitivity.

## Most surprising
1. Standard shortcut-learning results predict that an easy cue *suppresses* a harder feature. Under SGD with shared units it does the opposite, and the reason is a plain scale effect, not anything about what the cue means.
2. The sign of the interaction flips with the optimiser.
3. Same-kind strategies still race cleanly, even in fully shared networks.

10. **The race law for *who wins* extends to two genuinely different algorithms in a transformer.** *(Confirmed, E5.)* The algorithms are in-context induction (copy what followed the trigger earlier) and an in-weights lookup table.
    - I tuned the lookup's difficulty with the number of tables K. Adoption flips exactly where the isolated learning times cross, in 10/10 non-tie cells across 2- and 3-layer models.
    - *How fast* the winner is learned shows competition: close races take about 1.45× longer than the faster algorithm alone (Adam; SGD did not train these transformers).

## In progress
- **E6:** does SGD's facilitation overturn the race law's winner prediction? Post hoc, the slower parity won every decided SGD run, while the faster cue won 60/60 Adam runs. Now being tested on fresh seeds.

## Next
1. Transformer race: per-seed prediction, clock, and SGD-vs-Adam interaction sign.
2. Diagnose E3's residual (distribution of output weights).
3. Initialisation-time prediction of same-kind race winners.
4. An independent re-implementation of the key analyses.

Compute: everything ran on the CPU container and the user's Mac. No cloud compute.
