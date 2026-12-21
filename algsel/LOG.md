# Research log (dated; entries are never edited after the fact)

## 2026-12-21: project start
- Brief: start a new research project from scratch; independent choice of direction.
- Literature review done (`docs/01_literature_review.md`). Candidates compared (`docs/02_candidate_directions.md`).
- Selected question: is selection between sufficient strategies a race decided by isolated learning kinetics, or do strategies interact?

## 2026-12-21: P0 calibration (EXPLORATORY)
- Config `configs/P0_calibration.json`: n=30, two 3-parities, widths 32/128/512, 12 initialisations, data seed 0.
- Purpose: check the step budget and learning-time spread. Not a hypothesis test.
- **Observation:** every run solves the task within about 1,500–7,000 steps. Mixed runs are almost always winner-take-all (final conflict preference 0 or 1). Paired race predictions agreed in 8/12, 10/11 and 8/12 runs (unresolved runs excluded).
- **Observation:** one mixed run per width ended with neither probe above 0.9 (prefA ≈ 0.55). This is a possible coexistence state, so a mixed-distribution probe and a conflict margin were added to the readout.
- **Fix:** the original sampler consumed the random generator differently across conditions, which de-synchronised the data streams. It was rewritten so all conditions consume the generator identically. Flips are now applied to S_A or S_B symmetrically. Four unit tests were added (`tests/test_sampling.py`).

## 2026-12-21: P1 noise floor (EXPLORATORY)
- Config `configs/P1_noisefloor.json`: widths 32 and 512; initialisations 100–109; 4 data streams each.
- **Result (exploratory):**

  | | width 32 | width 512 |
  |---|---|---|
  | paired race accuracy | 0.92 | 0.85 |
  | initialisation-median race accuracy | 0.85 | 0.90 |
  | replicate ceiling | 0.90 | 0.90 |
  | base rate | 0.62 | 0.64 |
  | median T_mix / min(T_A^iso, T_B^iso) | 1.00 (IQR 0.88–1.06) | 1.03 (IQR 0.97–1.08) |
  | log T_A SD within initialisation | 0.19 | 0.06 |
  | log T_A SD across initialisations | 0.47 | 0.08 |

- **Interpretation (hypothesis-level only):** for two abrupt strategies, the pilot looks like a pure race. The outcome is mostly fixed by the initialisation.
- **Observation:** a few close races at width 512 had T_mix about twice min(T_iso). This is a candidate signature of interference in close races, to be measured in E1 ("close" split).
- **Decision:** E1 becomes a confirmatory replication on fresh seeds, with a positive control (two-tower) and a negative control (shuffled pairing). The risky test of H1 moves to E2 (abrupt vs gradual strategy).

## 2026-12-21: E1 pre-registered
- `docs/04_protocol_E1.md`, `analysis/e1_analysis.py`, `configs/E1_*.json` committed before any E1 run.

## 2026-12-21: E1 running; code extended mid-run (no effect on E1)
- While E1_main was running, `src/parity_race.py` gained:
  - the linear-cue strategy for E2 (`sample_lin`, active only when `cfg["lin"]` is set);
  - logging of the residual factor c = E[σ(−y·f)] on each probe.
- E1_main workers were forked from the pre-change module. E1_control will start with the new code.
- **Check:** a P1 configuration rerun with the new code reproduces the stored trajectory exactly (31/31 evaluations identical). E1 results are unaffected.
