# Protocol E1: is selection between two abrupt strategies a race? (confirmatory)

Pre-registered 21 December 2026, before any E1 run. Fixed alongside: the analysis script `analysis/e1_analysis.py` and the configs `configs/E1_main.json` and `configs/E1_control.json`.

**What the pilots already showed.** P0 and P1 were exploratory calibration runs (see `LOG.md`). They used initialisation seeds 0–11 and 100–109. In P1, paired race accuracy was 0.92 / 0.85 at widths 32 / 512, against a replicate ceiling of 0.90 / 0.90 and a base rate of 0.62 / 0.64. The median of T_mix / min(T_iso) was 1.00 / 1.03.

**What E1 adds.** E1 is therefore a confirmation on fresh initialisations (1000–1039), with one more width, a positive control and a negative control. Given the pilots, it is a **low-risk** test. The risky tests of H1 are E2 and E3.

## Purpose
Test H1-a, H1-b and H1-c against H2 and H0 for two abrupt strategies (two disjoint 3-sparse parities) in one-hidden-layer ReLU MLPs.

## Set-up
- **Inputs:** x ∈ {±1}^30, uniform, fresh samples every step (no finite training set, so no memorisation).
- **Strategies:**
  - A = parity of bits S_A = {0,1,2};
  - B = parity of bits S_B = {15,16,17}.
- **Conditions** (each implemented in `src/parity_race.py::sample`; tested in `tests/test_sampling.py`):
  - **mixed:** y = par(S_A) = par(S_B). Where the parities disagree, one random bit of S_A or S_B (chosen with probability ½ each) is flipped. Every proper subset of S_A ∪ S_B stays uncorrelated with y (unit test).
  - **A:** y = par(S_A); the S_B bits are independent of y.
  - **B:** y = par(S_B); the S_A bits are independent of y.
- **Pairing:** the same initialisation and the same data stream across the three conditions. The generator is consumed identically, so all bits outside S_A ∪ S_B match exactly (unit test).
- **Models:**
  - one-hidden-layer ReLU MLP, width ∈ {32, 128, 512}, PyTorch default initialisation;
  - positive control: two-tower network (width 128 split 64 + 64). Tower 1 sees bits 0–14, tower 2 sees bits 15–29, and their outputs add. By construction, the strategies can interact only through the shared error.
- **Training:**
  - SGD, learning rate 0.1, batch 32, logistic loss;
  - at most 30,000 steps; evaluation every 50 steps;
  - early stop once mixed-probe accuracy has stayed > 0.99 for 20 consecutive evaluations.
- **Probes:** fixed 2,000-sample sets (seed 12345):
  - accA, accB and accM (accuracy on A-, B- and mixed-distribution data);
  - prefA (fraction of conflict inputs answered as par(S_A));
  - mA (mean signed margin toward A on conflict inputs).
- **Seeds:** initialisations 1000–1039 (40); data streams 0, 1, 2 (3 replicates).
  - Runs: 3 widths × 40 × 3 × 3 conditions = 1,080 MLP runs.
  - Positive control: 40 × 3 × 3 = 360 runs.

## Variables

**Independent variables:**
- condition;
- width;
- architecture (MLP vs two-tower).

**Dependent variables (definitions fixed now):**
- **T_X^iso:** first evaluated step with accX ≥ 0.9 in the isolated-X run. If not reached by 30,000 steps, it is censored (treated as +∞).
- **T_mix:** first evaluated step with accM ≥ 0.9 in the mixed run.
- **Adopted strategy** in a mixed run, from prefA at the final evaluation:
  - A if prefA > 0.75;
  - B if prefA < 0.25;
  - "coexist" otherwise.
- **Paired race prediction:** A if T_A^iso(i,s) < T_B^iso(i,s); B if greater; ties count as 0.5 correct.
- **Initialisation-level prediction:** the same rule, using the medians over the three replicates.
- **Replicate ceiling:** for each mixed run (i,s), the majority adopted strategy of the other two replicates of initialisation i. A 1–1 split, or no other decided replicate, counts as 0.5.
- **Base rate:** frequency of the more common adopted strategy among decided mixed runs.
- **Shuffled-pairing control (negative control):** the paired prediction, but using the isolated times of initialisation i+1 (cyclic within width) with the same data seed.

## Statistics
- All CIs are cluster bootstraps over initialisations: 10,000 resamples, percentile 95% CI, numpy seed 0.
- **H1-a**, per width:
  - (i) the CI lower bound of [paired accuracy − ceiling] > −0.10 (non-inferiority);
  - (ii) the CI lower bound of [paired accuracy − base rate] > 0.
- **H1-b**, per width: median over decided mixed runs of log(T_mix / min(T_A^iso, T_B^iso)), using the same (i,s).
  - **H1** if the CI lies within [−0.15, 0.15];
  - **H2-fac** if the upper bound < −0.15;
  - **H2-comp** if the lower bound > 0.15;
  - otherwise inconclusive.
- **H1-c**, per width: coexistence rate < 0.05 (point estimate plus CI reported).
- **Close vs distant races (secondary):**
  - split runs at |log(T_A^iso / T_B^iso)| < 0.1;
  - report paired accuracy and median log-ratio in each part.
- **Multiple comparisons:** three widths. The overall decision rule ("≥ 2 of 3 widths") is fixed in advance. I report per-width results and do not apply a further correction.
- **Sample size:**
  - P1 gave ceiling ≈ 0.9 and per-run accuracy ≈ 0.9 with 10 initialisations × 4 replicates.
  - With 40 initialisations × 3 replicates, the cluster-bootstrap SE of an accuracy difference is about 0.03–0.04 (estimated from P1's between-initialisation variance). The CI half-width is therefore about 0.07, which resolves the 0.10 non-inferiority margin.
  - For H1-b, P1's IQR of the log-ratio (about 0.15) gives a CI half-width for the median of about 0.03 with 120 runs.

## Expected outcomes under each hypothesis

| hypothesis | H1-a | H1-b log-ratio | coexistence |
|---|---|---|---|
| H1 | ≈ ceiling, ≫ base | ≈ 0 | rare |
| H2-fac | may still be ≈ ceiling | < −0.15 | possibly more frequent |
| H2-comp | below ceiling, especially for close races | > +0.15 | — |
| H0 | ≈ base ≈ shuffled | undefined | — |

## Decision rules
- **H1 is supported in E1** if H1-a(i, ii) and H1-b-within hold at ≥ 2 of 3 widths, *and* the positive control passes H1-a and H1-b.
- **H1 is falsified in E1** if H1-a(i) fails or H1-b exits ±0.15 at ≥ 2 of 3 widths.
- **If the positive control fails,** no MLP conclusion is drawn. The pipeline is debugged first, and the cause is recorded.
- **If the shuffled-pairing accuracy is ≥ the paired accuracy,** per-network information is absent, and H1-a is recorded as "not per-network".

## Failure conditions and diagnoses
| failure | diagnosis |
|---|---|
| Censored isolated times > 10% at a width | insufficient training budget; report it and do not interpret that width |
| Ceiling ≤ base rate + 0.05 | outcomes are not determined by initialisation; per-network prediction is not testable at that width |

## Reproducibility
- Command:
  ```bash
  python src/runner.py configs/E1_main.json
  python src/runner.py configs/E1_control.json
  python analysis/e1_analysis.py
  ```
- Each run folder contains `meta.json` (git hash, pip freeze, the grid) and one JSON per run (config plus full evaluation log).
- CPU, PyTorch 2.15.0+cpu, single-threaded per process. Bit-identical reruns are expected on the same machine; across machines this has not been checked.
