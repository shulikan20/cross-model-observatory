# Protocol E2: abrupt vs gradual strategy, explained-away clock (confirmatory)

Pre-registered 21 December 2026, after pilot P2 (initialisations 200–205; see `LOG.md`) and before any E2 run.

**Honest risk statement.** P2 suggests H1-e fails in MLPs and holds in two-towers. E2 tests whether that pattern replicates on fresh initialisations with a fixed criterion. It could come out the other way: the P2 sample is small (6 initialisations per cell).

## Set-up
- **Strategies:** P = parity of bits {0,1,2} among 30 ±1 bits; L = sign(u·z), z ~ N(0, I_10), input block α·z.
  - Mixed: z is reflected through u·z = 0 where needed, so that sign(u·z) = y.
  - Isolated: the other cue is independent of y (unit test `test_linear_cue_conditions`).
- **Models:**
  - MLP width ∈ {128, 512}, α ∈ {0.1, 0.3};
  - two-tower (bits | z, split 30) width 128, α ∈ {0.03, 0.1}. These α values give finite clock predictions within budget in P2.
- **Training:** SGD learning rate 0.1, batch 32, logistic loss, 20,000 steps, evaluation every 50 steps, no early stop.
- **Seeds:** initialisations 3000–3019, data stream 0, conditions A (= P only), B (= L only), mixed. 360 runs.

## Variables (fixed now)
- **T_P^iso:** first evaluation with accA0 ≥ 0.9 in the A run (parity probe with the z block zeroed).
- **T_P^mix:** the same quantity in the mixed run.
- **Clock prediction T̂:** first t at which Σ 2·c_B(s)·Δs ≥ T_P^iso, with c_B(s) = E[σ(−y·f)] on the L-probe in the isolated B run.
- **R = log(T_P^mix / T̂).** Censoring rules:
  - T̂ beyond budget and T_P^mix finite: set T̂ = 20,000. This makes R an upper bound, which is conservative against facilitation.
  - T_P^mix censored and T̂ finite: set T_P^mix = 20,000 (a lower bound, conservative against competition).
  - Both censored: R is undefined. These runs are counted and reported, not included.
- **Secondary:** final prefA in mixed runs, and the coexistence rate (prefA in (0.25, 0.75)).

## Hypotheses and criteria
Test statistic: median R per cell, with a 95% bootstrap CI over initialisations (10,000 resamples, seed 0).

- **Clock positive control:** both two-tower cells must have a CI inside [−0.25, 0.25].
  - If not, the clock is not validated and no MLP conclusion is drawn.
- **H1-e** (clock holds in MLPs): MLP cell CI inside [−0.25, 0.25].
- **H2-fac:** MLP cell CI upper bound < −0.25.
- **H2-comp:** CI lower bound > 0.25.
- **Decision**, across the 4 MLP cells, given a valid control:
  - "H1-e falsified in shared-unit MLPs, facilitation" if ≥ 3 cells show H2-fac;
  - "H1-e supported" if ≥ 3 cells are inside ±0.25;
  - otherwise, mixed or inconclusive.
- **Sample size:** P2 MLP R values were about −0.8 to −2.5 with spread about 0.5, and two-tower R about −0.05 ± 0.1. With 20 initialisations, the CI half-width of the median is about 0.2 for the MLP and about 0.05 for the two-tower. That is enough to separate −0.25 from 0 in the control, and the P2 effect size from −0.25 in the MLP.

## Failure diagnoses
| failure | diagnosis |
|---|---|
| More than 30% of runs undefined in a cell | budget too small; report it and do not interpret that cell |
| Control fails | clock mis-specified, e.g. the factor 2 or the use of c on the L-probe rather than the training distribution; no MLP conclusion |

## Reproduce
```bash
python src/runner.py configs/E2_main.json
python analysis/e2_analysis.py
```
