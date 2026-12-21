# algsel report: is algorithm selection in neural networks a race?

21 December 2026, first day of the project. Every number below is in `LOG.md`, with run folders under `runs/`.

## In plain language

A network trained on data that two different strategies can both solve ends up using one of them, or both. I asked whether the choice is simply a **race**: each strategy grows at its own speed, the faster one wins, and they meet only because, once one strategy fits the data, there is less error left to drive the other (they get "explained away").

**For two strategies of the same kind** (two parities on different input bits), the answer is **yes**, even when they share every hidden unit:
- From two separate runs, each with only one strategy available, I can predict which strategy an individual network will adopt. The prediction is as accurate as knowing what other replicates of the same network did.
- Training on the combined task takes as long as the faster of the two isolated runs.
- One strategy almost always takes over completely.

**For an abrupt strategy (parity) paired with a gradual one (a linear cue)**, the answer is **no**, and the deviation is large:
- The race-with-explaining-away model, written as a parameter-free "clock", predicts that once the cue is learned the parity should be delayed many-fold or never learned.
- In ordinary networks, the parity is instead learned *faster* than on its own: 4–9× sooner than the clock predicts.
- When the two pathways are physically separated (two towers whose outputs add), the same clock predicts the parity's timing to within about 5%.
- A follow-up shows the cooperation requires the cue to enter the same units that must learn the parity. A separate tower whose output is merely added does not produce it.
- The cooperation is weaker than a simple "the cue turns a 3-bit problem into a 2-bit problem" account predicts, so that account is falsified in its strict form.

## Hypotheses

| id | claim | status | evidence |
|---|---|---|---|
| H1 a–c | race between same-kind strategies (winner predicted from isolated runs; no speed-up or slow-down; winner-take-all) | **confirmed on held-out initialisations** (not independently replicated) | E1b; E1's control failed narrowly, diagnosed as measurement ties |
| H1-e | explained-away clock predicts timing for abrupt + gradual strategies | **falsified** in shared-unit MLPs (4/4 cells); **holds** in the separated control | E2 |
| H2-fac | strategies facilitate each other through shared parameters | **supported** for abrupt + gradual (E2); not for same-kind pairs (E1b) | E1b, E2 |
| H0 | adoption unrelated to isolated kinetics | **rejected** for same-kind pairs | E1, E1b |
| H4 | facilitation via cue input into the parity units, strict degree-2 version | qualitative part supported; strict form **falsified** | P3 (investigative) |
| H4′ | facilitation scales with the cue's partial representation | proposed | to test |
| H3 | long training re-selects toward the simpler solution | not yet tested | — |

## Failures and diagnoses
- **E1 (confirmatory): positive control failed narrowly** (−0.055 vs margin −0.10).
  - Diagnosis: the prediction rule scored 4% grid ties as half-correct, and noise was asymmetric between the predictor and the ceiling. It was not a training-pipeline problem.
  - Fixed and re-tested on fresh seeds (E1b), where the control passed. The E1b criterion was designed after seeing E1, which is why only fresh seeds count.
- **E2: one control cell was uninterpretable** under the pre-registered rule (more than 30% of runs censored; in all of those runs the clock and the network agreed on "never"). The analysis script's summary line missed this rule. Disclosed in `LOG.md`.

## Most surprising
1. **The size of the facilitation.** Classic shortcut-learning results (gradient starvation, simplicity bias) predict an easy cue *suppresses* a harder feature. Here it accelerates it whenever the two share hidden units.
2. **Same-kind vs different-kind.** The race law holds for same-kind strategies even in shared units. What breaks it is pairing two strategies of different learning shape.
3. **Coexistence.** At width 512 with a strong cue, 60% of networks keep both strategies at once, again contrary to winner-take-all.

## Next experiments, in priority order
1. **H4′ mechanism.** Decompose the parity's gradient signal at matched parameters as a function of cue strength; an α dose-response in towerZ and MLP.
2. **Init-time prediction (E4).** For same-kind races, can the winner be predicted from the initialisation alone, without training?
3. **Generality.** Adam optimiser, depth 2, other nonlinearities. An independent re-implementation of the E2 analysis from the protocol text.
4. **E3: qualitatively different algorithms** in a small transformer (induction head vs positional shortcut). The CPU pilot is to be sized first.
5. **H3 and hysteresis** with long training.

No cloud compute has been used, and none is needed for items 1–3.
