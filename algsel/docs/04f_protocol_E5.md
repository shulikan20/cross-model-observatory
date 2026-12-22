# Protocol E5: race law for two different algorithms in a transformer (confirmatory)

Pre-registered 22 December 2026, after pilots T1/T2 (initialisations 0–2 and 10–14) and before any E5 run.

## Set-up
- Testbed `src/tf_race.py`: induction (I) vs in-weights table lookup (P), Adam 1e-3, batch 64, sequence length 16, vocabulary 32.
- Two architectures:
  - "L2": 2 layers, d = 64 (as in the pilot);
  - "L3": 3 layers, d = 64. **New**: tests whether the law transfers to an architecture where the crossing K is unknown in advance.
- K ∈ {12, 16, 20, 24, 28, 32}.
- Isolated runs (I, P): up to 6,000 steps, stopping 5 evaluations after accuracy ≥ 0.95. Mixed runs: 4,000 steps, no stop. Evaluation every 50 steps.
- Fresh initialisations 20–39; data stream 0. 2 × 6 × 20 × 3 = 720 runs, on the user's Mac.

## Variables (fixed now)
- **Isolated times:** T_I = first evaluation with accI ≥ 0.9 in the I run; T_P = the same with accP in the P run.
- **Adoption** = final prefI in the mixed run: I if > 0.75, P if < 0.25, else coexist.
- **T_mix:** first evaluation with accmixed ≥ 0.9.

## Hypotheses and criteria
- **H1-pop (race law at population level).** For each (architecture, K):
  - the predicted majority strategy is I if median T_I < median T_P, else P;
  - cells with |log(median T_I / median T_P)| < 0.05 are "ties" and are excluded;
  - **supported** if the prediction is correct in all non-tie cells of both architectures, allowing at most one error in total;
  - **falsified** if there are ≥ 3 errors.
- **H1-a (per seed), secondary.** Paired prediction (I if T_I(i) < T_P(i)) vs adoption. Accuracy over decided runs is reported with a cluster bootstrap CI. Because seed variance is low, a near-chance result here will not be read as evidence against H1.
- **H2-comp (competition under Adam).** Over runs with |log(T_I / T_P)| < 0.3 (close races): median log(T_mix / min(T_I, T_P)), bootstrap CI over initialisations.
  - **Supported** if the CI lower bound > +0.15;
  - **H1-b (no interaction)** if the CI lies within ±0.15;
  - **facilitation** if the upper bound < −0.15.
- **Winner-take-all:** coexistence < 10% of mixed runs.

## Failure diagnoses
| failure | diagnosis |
|---|---|
| Isolated runs fail to reach 0.9 in > 10% of a cell | budget too small; exclude the cell |
| L3 has no crossing within the K range | H1-pop is still testable in the non-tie cells (all predictions point one way) |

## Reproduce
```bash
python src/runner.py configs/E5_tf_race.json --procs 9
python analysis/e5_analysis.py
```
