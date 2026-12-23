# Protocol E16: does an unrelated easy task speed up a hard one at equal data? (confirmatory)

Pre-registered 23 December 2026, 04:17 UTC, after T30 and before any E16 run.

## Claim
In the SGD transformer, replacing **half** of each batch with an easy task that says nothing about the parity makes the parity be learned in fewer steps, although it then sees half as many parity examples.

## Design
Transformer, optimiser and three-bit parity as in T30 (lr 0.003, momentum 0.9). 64 examples per step in every arm; 60 fresh initialisations 17500-17559; 240 runs.
- **alone:** 64 parity examples, cue input silent.
- **half-cue:** 32 parity + 32 from the cue task (perfect cue; label independent of the parity).
- **half-bit:** 32 parity + 32 from a **new** helper never tried before: report input bit 10, which is not in the parity. A constant cue input marks these examples.
- **half-random:** 32 parity + 32 with random labels (control).

## Criteria
Median paired log(T_alone / T_arm), T = first step with 90% accuracy on parity with silent cue; bootstrap 95% CI.
- **Confirmed** iff half-cue AND half-bit both have CI lower bounds above 0. One of two: partial, reported as such.
- **Control:** half-random must not help (CI not above 0). If it does, the effect is not about a learnable helper.
- **Expectation:** half-cue about x3, half-bit smaller, half-random clearly harmful.

## Not covered
The learning rate is fixed. T31 checks whether tuning the plain run removes the effect; if so, the practical claim fails even if E16 passes.

## Reproduce
```bash
python src/runner.py configs/E16_equal_budget.json --procs 9 && python analysis/t30_analysis.py E16_equal_budget
```
