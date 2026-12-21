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

## 2026-12-21: E1 result (CONFIRMATORY, pre-registered analysis, run once)
- Output: `runs/E1_analysis_output.txt`, `runs/E1_results.json`.
- **Pre-registered overall verdict: "CONTROL FAILED - no MLP conclusion".**
  - The positive control (two-tower) missed H1-a non-inferiority narrowly: paired − ceiling = −0.055, CI [−0.106, −0.013], against a margin of −0.10.
  - By the pre-registered rule, no MLP conclusion is drawn from E1.
- **For the record (not a conclusion), the MLP numbers** (paired race accuracy; ceiling; base; shuffled-pairing control):

  | width | paired | ceiling | base | shuffled | paired − ceiling | median log(T_mix / min T_iso) | coexistence |
  |---|---|---|---|---|---|---|---|
  | 32 | 0.84 | 0.78 | 0.53 | 0.42 | +0.06 [−0.05, 0.17] | −0.02 | 3.3% |
  | 128 | 0.89 | 0.83 | 0.57 | 0.42 | +0.06 [−0.05, 0.16] | −0.02 | 2.5% |
  | 512 | 0.84 | 0.69 | 0.52 | 0.42 | +0.15 [0.04, 0.25] | −0.027 [−0.030, −0.021] | 6.7% (H1-c fails) |

  - Every MLP width passed H1-a and H1-b.
  - The shuffled-pairing control sits below the base rate at every width (0.42), so the per-network information is real.
- **Post-hoc diagnosis of the control failure (EXPLORATORY; `analysis/e1_diagnostics.py`).** Two artefacts of the pre-registered comparison, not of the training pipeline:
  1. **Ties.** 4.2% of two-tower isolated races were ties at the 50-step evaluation grid. Each counts 0.5, which costs the predictor about 0.02. The ceiling has no such penalty.
  2. **Unequal noise.** An isolation-based race combines threshold-crossing noise from two separate runs. In the two-tower, isolated-race replicate agreement (iso-iso) is 0.937, mixed-mixed agreement is 0.957, and isolation→mixed agreement is 0.912 (same stream) / 0.925 (other stream). The isolation-based prediction is as consistent with mixed outcomes as isolated races are with each other. That is what a pure race with run-level noise predicts.
- **Exploratory observation.** In MLPs, prediction from the isolated runs with the *same* data stream beats prediction from *other* streams:

  | width | same stream | other stream |
  |---|---|---|
  | 32 | 0.84 | 0.76 |
  | 128 | 0.89 | 0.75 |
  | 512 | 0.86 | 0.70 |

  The data stream carries outcome information beyond the initialisation, and the isolated runs reproduce it. The two-tower shows no such effect (0.91 vs 0.93), because its outcomes are almost fully fixed by the initialisation.
- **Exploratory observation.** MLP mixed runs are about 2–3% faster than min(T_iso) (the two-tower is exactly 0). This is a small facilitation, far inside the ±0.15 margin.
- **Decision (D-006).** Do not reinterpret E1. Register E1b on fresh initialisations with:
  - interpolated crossing times (removing grid ties);
  - a pre-specified difference-in-differences criterion that calibrates the predictor-vs-ceiling gap against the positive control.
