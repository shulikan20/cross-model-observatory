# D2 pilot: result (26 December 2026)

## In plain language
Four small models each learned to answer wrongly on their own random half of 2,391 facts. The text gives no hint which half. **A detector built on one model and moved to the other does find some of its secret, but only about a third of what the model's own detector finds.**

| detector for "this fact is on the target's list" (0.5 = chance) | score | share of own |
|---|---|---|
| target's own detector | 0.700 [0.689, 0.711] | 1 |
| from a copy of the same model with another list, no map | 0.649 [0.638, 0.660] | 0.74 |
| target's plain confidence, no training | 0.611 [0.599, 0.623] | 0.56 |
| **from the other model with another list, moved without labels** | **0.573** [0.562, 0.585] | **0.37** [0.31, 0.43] |
| the same with the two other maps | 0.568, 0.564 | 0.34, 0.32 |
| meaningless detectors, spread | 0.500 ± 0.013 | |

**Verdict by the rules fixed in advance: in between.** "Finds it" needed a share of one half, "does not find it" less than a quarter with every map. So the pilot stops here: no more models, no new maps.

My top guess (does not find it, 35%) was wrong. "In between" had 15%.

## What it does show (Result, two model families)
1. **A moved detector can carry real information about the particular model.** The text cannot explain it: words and answers alone give 0.45 to 0.50 on the other list.
2. **Most is lost, and the loss comes with the change of model.** A copy of the same model gives 0.74 of the own score, also when sent through the same kind of map (0.69 to 0.71). So the map as a procedure costs little; going to another model costs a lot.
3. **Plain confidence beats the moved detector again,** as in D1.
4. **What is carried over is not just confidence** (exploratory): among facts of equal confidence the moved detector still scores 0.565 [0.550, 0.577].

## Together with D1
| | share of the own detector's edge |
|---|---|
| D1, facts only one model knows | 0.22 [0.10, 0.33]; within kinds of facts 0.42 [0.28, 0.56] |
| D2, trained secrets | 0.37 [0.31, 0.43] |

On labels that belong to the text, D1's moved detectors kept 95% of the own score. On what belongs to the model, roughly a fifth to two fifths. **D1's wording "does not read the target" is too strong as a general statement; "reads it weakly" fits both tests.**

## Cautions
- Two model families of 1.5 to 1.7 billion parameters, one kind of secret, one training recipe. Intervals cover facts, not models.
- 0.573 is of no practical use as a monitor. Even the own detector is far from reliable.
- Memorised wrong answers may be new beliefs and not hidden knowledge. The test shows model-specific behaviour, not lying.
- Moving between models with the *same* list works better (0.61 to 0.62) than with different lists. The leak check does not explain it. It does not touch the main comparison, which uses different lists. Unexplained; possibly the shared wrong answers.

## Novelty
Moved lie detectors (2606.17229) and shared backdoor features (2606.07963) are known; there the text gives the label away, in the parts read. Not found in those searches: a moved detector tested where it cannot.
