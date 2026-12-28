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

## 2026-12-21: P2 pilot, parity (abrupt) vs linear cue (gradual) (EXPLORATORY)
- Config `configs/P2_lin_calibration.json`; output `runs/P2_clock.txt` (`analysis/clock.py`).
  - Width 128, initialisations 200–205.
  - Amplitude α ∈ {0.03, 0.1, 0.3}.
  - MLP (shared units) vs two-tower (tower 1 sees the 30 bits, tower 2 sees z; outputs add).
- **Measures:**
  - observed T_P^mix: parity probe with z zeroed (accA0 ≥ 0.9) in the mixed run;
  - clock prediction: first t with ∫ 2·c_L(s) ds ≥ T_P^iso, where c_L comes from the isolated linear-cue run.
- **Observation (two-tower: interaction only through the error).** The clock tracks the observed parity transition. Pairs (observed / clock):

  | α | observed / clock |
  |---|---|
  | 0.03 | 5150/5750, 10800/11950, 2450/2450, 2400/2500, 4250/4750, 2700/2850 |
  | 0.1 | 17500/15750, 11900/15600, 19400/19800; three runs never transition, and the clock also predicts ∞ |
  | 0.3 | never, and the clock agrees |

  - The clock overestimates by about 0–10%.
  - The explained-away clock, a first-principles prediction from isolated runs only, works where its assumptions hold.
- **Observation (MLP: shared hidden units).** The clock fails grossly, in the direction of facilitation.
  - **α = 0.1:** the cue is learned first (T_L^iso ≈ 1,500), yet the parity transition comes *earlier* than in isolation (about 1,250–1,550 vs T_P^iso 1,750–3,150). The clock predicted 3,000–12,000. The parity is then adopted (prefA ≈ 0.9).
  - **α = 0.3:** the cue is learned by step 350, and the residual is tiny. The parity is still learned at about its isolated time (2,050–3,850), where the clock predicts never. Final conflict preference is about 0.2, so both pathways are present and the cue dominates conflicts. This looks like coexistence, not winner-take-all.
  - **α = 0.03:** the parity is learned slightly faster than in isolation (median observed/iso about 0.85).
- **Hypothesis (new, H4: shared-unit staircase).** Once hidden units carry the cue (which equals y on mixed data), the gradient on the bit weights picks up terms where y·x_i = product of the other two bits (degree 2). The effective search degree for the parity drops from 3 to 2, as in the merged-staircase property (Abbe et al. 2022/2023). This requires shared units, so it predicts no facilitation in the two-tower, which matches the pilot.
  - **Testable consequence:** in mixed MLP runs, T_P should approach the isolated learning time of a 2-sparse parity.
- **Decision (D-007).** Pre-register E2 as a confirmatory test of H1-e vs H2-fac, with the two-tower as the clock's positive control. Run the H4 mechanism tests afterwards as investigative work.

## 2026-12-21: E1b result (CONFIRMATORY, pre-registered, run once)
- Output: `runs/E1b_analysis_output.txt`, `runs/E1b_results.json`. Fresh initialisations 2000–2039.
- **Pre-registered verdict: H1 supported for two abrupt strategies.**
  - Positive control valid: paired 0.905, ceiling 0.897, paired − base +0.22 [0.08, 0.37], log-ratio −0.011 [−0.022, −0.004].
  - H1-a′ passed at 3/3 widths and H1-b was within ±0.15 at 3/3 widths.

  | width | paired | ceiling | DiD | median log(T_mix / min T_iso) | coexistence |
  |---|---|---|---|---|---|
  | 32 | 0.81 | 0.75 | +0.06 [−0.07, 0.19] | −0.02 | 1.7% |
  | 128 | 0.80 | 0.76 | +0.03 [−0.07, 0.12] | −0.01 | 2.5% |
  | 512 | 0.83 | 0.71 | +0.11 [−0.03, 0.24] | −0.01 | 1.7% |

- **Status:** this is confirmed on held-out initialisations, *not* independently replicated. The E1b criterion was designed after seeing E1.
- **Observation.** The shuffled-pairing control is higher in E1b than in E1 (0.58 / 0.42 / 0.51). At width 32 it is close to the base rate (0.56). The comparison paired > shuffled held at every width in both experiments.
- **Scope.** This supports the race law only for two strategies of the *same kind* (two 3-parities). E2 tests different kinds.

## 2026-12-21: E2 result (CONFIRMATORY, pre-registered, run once)
- Output: `runs/E2_analysis_output.txt`, `runs/E2_results.json`. Fresh initialisations 3000–3019.
- **MLP (shared units): R = log(T_P^mix / clock prediction), median [95% CI]:**

  | width | α | median R | mean prefA | coexistence |
  |---|---|---|---|---|
  | 128 | 0.1 | −1.72 [−1.92, −1.59] | 0.91 | 0% |
  | 128 | 0.3 | −2.07 [−2.14, −1.89] | 0.21 | 10% |
  | 512 | 0.1 | −1.45 [−1.62, −1.12] | 0.89 | 0% |
  | 512 | 0.3 | −2.16 [−2.23, −2.13] | 0.25 | 60% |

  All four cells are H2-fac: the parity is learned 4–9× sooner than the explained-away clock predicts. No run was undefined.
- **Two-tower clock control:**
  - α = 0.03: median R −0.05 [−0.10, −0.02], inside ±0.25. The clock is validated.
  - α = 0.1: 13/20 runs undefined. In all 13, the clock predicts no transition and none occurs, which is agreement, but undefined by rule. By the pre-registered rule (more than 30% undefined) this cell is **uninterpretable**. Its 7 defined runs give R −0.09 [−0.21, −0.05].
- **Deviation, disclosed.** The script's OVERALL line ("control ok") did not implement the "uninterpretable cell" exclusion. Read strictly by the protocol, the clock control is validated in one of its two cells and uninterpretable (not failed) in the other.
- **Verdict.** H1-e is falsified in shared-unit MLPs, in the direction of facilitation: 4/4 cells, with effect sizes about 6–9× the margin. The clock is validated where it was interpretable.
- **Status:** confirmed on held-out initialisations, not independently replicated.
- **Observation.** At α = 0.3 with width 512, 60% of mixed runs end in coexistence (prefA in 0.25–0.75). The race picture's winner-take-all also fails here.
- **Combined reading of E1b + E2 (hypothesis level).**
  - For same-kind strategies, the race law holds even in shared-unit networks.
  - For an abrupt strategy plus a gradual cue, shared units produce strong cooperation: the early-learned cue speeds up the later one instead of explaining it away. A mechanism candidate is H4, tested in P3.

## 2026-12-21: P3 mechanism pilot for H4 (INVESTIGATIVE; initialisations 3100–3109)
- **TowerZ** (two-tower where the parity tower also receives z; the z tower is unchanged):
  - α = 0.03: median R = −0.58 (n = 10);
  - α = 0.1: median R = −1.17 (n = 10; the clock predicts no transition in 8/10, yet the parity is learned at 2,600–10,000 steps).
  - **Compare** the plain two-tower in E2: R ≈ −0.05 and −0.09.
  - **Result (investigative):** facilitation appears when, and only when, the cue enters the units that must learn the parity. Shared output alone does not produce it. This supports H4's qualitative claim.
- **Degree reference** (MLP width 128, α = 0.1):

  | quantity | median steps |
  |---|---|
  | isolated 2-sparse parity | 200 |
  | isolated 3-sparse parity | 2,425 |
  | 3-parity in mixed runs | 1,350 |
  | isolated linear cue | 1,500 |

  - **Result:** the strict quantitative form of H4 ("effective degree drops to 2, so T_mix ≈ T_2-parity") is **falsified**. Facilitation is about 1.8× in speed, not about 12×.
  - **Observation:** the parity in mixed runs finishes *before* the cue reaches 90% in isolation. The facilitation therefore starts while the cue is only partly learned.
  - **Revised hypothesis H4′ (registered as new, not a rewrite of H4).** The cue's partial representation in shared hidden units supplies a y-correlated gating signal. That signal adds a lower-order gradient component on the parity bits whose strength grows with how far the cue has been learned. Predicted consequences:
    - the parity's gradient signal at fixed parameters should rise with cue strength (measurable by gradient decomposition);
    - facilitation should grow with α at small α. Consistent so far: towerZ R −0.58 at α 0.03, −1.17 at α 0.1.

## 2026-12-21: P4 switch dose-response (EXPLORATORY; `runs/P4_output.txt`)
- Design: pretrain on the cue alone (B) for k steps, then switch to mixed or to A (the cue no longer predicts y). Width 128, α 0.1, initialisations 3200–3209.
- **MLP, median steps to learn the parity after the switch:**

  | post-switch data | k=0 | k=250 | k=500 | k=1000 | k=2000 |
  |---|---|---|---|---|---|
  | A (cue invalid) | 2,275 | 2,050 | 1,700 | 875 | 725 |
  | mixed | 1,325 | 1,150 | 950 | 825 | 1,650 |

  - Under mixed, k=2000 is slower than k=1000: explaining-away appears once the cue is fully learned (residual 0.165).
- **Two-tower, A after pretraining:** no change (2,800 → 2,600).
- **Result (exploratory):** cue pretraining speeds up later parity learning about 3×, dose-dependently, *even when the cue is invalid while the parity is learned*. This holds only with shared units.
  - H4′ (a y-correlated gating signal during parity learning) is therefore **not necessary** to explain the facilitation.
  - The facilitation is a lasting change left in the shared network by having learned the cue.
- The gradient-ratio diagnostic (gS/gN on the parity-bit columns, 65,536 samples) stayed about 1 everywhere. It was too insensitive to show the early parity signal, so it is dropped as a measure. Diagnosis: insufficient measurement sensitivity.
- **Smoke test (1 initialisation):**
  - pretraining grows ‖a‖ (output weights) from 0.59 to 5.6;
  - resetting the output layer after pretraining abolishes the speed-up (3,350 steps vs 700);
  - random-label pretraining: no speed-up (2,300);
  - output scaled ×4 at initialisation, no pretraining: 950 steps.
- **New hypothesis H5 (scale mechanism):** the cue facilitates the parity because learning it inflates the output weights of the shared hidden units. That raises the effective learning rate of their input weights (gradient on W1 ∝ a). This is the "unbalanced initialisation speeds feature learning" mechanism (Kunin et al. 2024, arXiv 2406.06158), triggered here by an earlier-learned strategy.
- Next: P5 (20 initialisations × 2 widths) on the user's Mac.

## 2026-12-21: P5 scale mechanism (INVESTIGATIVE; Mac; initialisations 3300–3319, widths 128 and 512)
- Design: post = A (the cue is uninformative while the parity is learned).
- **Pretrain on the cue alone for k steps (speed-up of parity learning vs no pretraining):**

  | k | width 128 | width 512 |
  |---|---|---|
  | 500 | ×1.39 | ×1.23 |
  | 1000 | ×2.71 | ×1.85 |
  | 2000 | ×3.41 | ×2.55 |

- **Reset the output layer after k = 2000:** ×1.35 / ×1.12, so about 85–90% of the log speed-up is removed.
- **Reset the hidden layer after k = 2000:** ×5.75 / ×2.96. The speed-up is kept, and enlarged at width 128.
- **Random-label pretraining, 2,000 steps:** ×0.96 / ×0.97, no effect.
- **Output scaling at initialisation, no pretraining:**

  | s | width 128 | width 512 |
  |---|---|---|
  | 2 | ×1.31 | ×1.14 |
  | 4 | ×2.09 | ×1.61 |
  | 8 | ×4.00 | ×2.47 |
  | 16 | ×7.08 | ×4.11 |

- **Result (investigative):** H5 is supported. The facilitation from a previously learned cue is carried mainly by the grown output weights.
- **Observation:** with the hidden layer reset at width 128, the grown a gives *more* speed-up than norm-matched random scaling (×5.75 at ρ ≈ 10 vs ×4.0–7.1 for s = 8–16). So the distribution of a across units may matter beyond its norm.

## 2026-12-21: E3 scale-aware clock (CONFIRMATORY, pre-registered, run once on the Mac; `runs/E3_analysis_output.txt`)
- Fresh initialisations 4000–4039.

  | cell | R_scale (median [CI]) | verdict | plain clock R |
  |---|---|---|---|
  | MLP 128, α 0.1 | −0.15 [−0.27, −0.13] | straddles | −1.64 |
  | MLP 128, α 0.3 | −0.35 [−0.48, −0.25] | straddles | −2.02 |
  | MLP 512, α 0.1 | −0.19 [−0.25, −0.15] | straddles | −1.31 |
  | MLP 512, α 0.3 | −0.69 [−0.79, −0.59] | outside | −2.16 |
  | two-tower control 128, α 0.03 | −0.03 [−0.06, 0.00] | inside | — |

- **Pre-registered verdict: partial.** Neither the support nor the falsification criterion is met.
- **Interpretation:** the scale term removes about 90% (α 0.1) and 68–83% (α 0.3) of the plain clock's log deviation, with no fitted parameters on the test set. A consistent residual facilitation of ×1.2–2.0 remains, and it grows with cue strength.
- **Post-hoc check (exploratory):** the output-scale ratio ρ during cue learning stays at ≤ 13, inside the calibrated range (1–16). The miss is not extrapolation.
- **Diagnosis candidates for the residual, each a new hypothesis:**
  - (i) the distribution of a over units matters beyond the norm (P5 hidden-reset observation);
  - (ii) a small extra contribution from the valid cue during mixed training (H4′-type gating). It is not necessary (P4) but could add;
  - (iii) growth of W1_z and bias changes unit activation statistics.

## 2026-12-21: P6 generality, prediction written before running (EXPLORATORY)
- Variants: SGD learning rate 0.03 / 0.1 / 0.3; Adam 1e-3 / 3e-3; depth 2; tanh; GELU. Width 128, α 0.1, initialisations 5000–5019.
- **Prediction:** if the facilitation is scale-mediated (H5), then under Adam, whose updates are roughly invariant to gradient scale:
  - (a) the output-scale ×8 speed-up should be small (< ×1.5);
  - (b) the facilitation (T_P^iso / T_P^mix) should also be weak.
- If the facilitation stays strong under Adam while the scale effect vanishes, then H5 is not the general mechanism.

## 2026-12-22: P6 generality result (EXPLORATORY; Mac, 640 runs in 146 s)

| variant | T_P^iso | T_L^iso | T_P^mix | facilitation T_P^iso / T_P^mix | plain-clock R | output ×8 speed-up | final prefA |
|---|---|---|---|---|---|---|---|
| SGD 0.1 (ref) | 2,400 | 1,500 | 1,250 | ×1.92 | −1.65 | ×4.00 | 0.72 |
| SGD 0.03 | 7,350 | 3,650 | 3,850 | ×1.91 | −1.58 | ×4.59 | 0.56 |
| SGD 0.3 | 850 | 1,150 | 550 | ×1.55 | −1.03 | ×3.40 | 0.84 |
| tanh | 1,100 | 1,100 | 775 | ×1.42 | −0.80 | ×3.14 | 0.93 |
| GELU | 11,650 | 1,500 | 2,700 | ×4.31 | −2.00 | ×5.75 | 0.32 |
| depth 2 | 1,375 | 2,075 | 1,150 | ×1.20 | −0.34 | ×3.93 | 0.93 |
| Adam 1e-3 | 1,325 | 500 | 2,200 | ×0.60 | −1.37 | ×0.91 | 0.11 |
| Adam 3e-3 | 550 | 250 | 950 | ×0.58 | −1.21 | ×0.92 | 0.16 |

- **Prediction check.**
  - (a) Under Adam the output-scale speed-up vanishes (×0.91–0.92). Confirmed.
  - (b) Under Adam the absolute facilitation vanishes: the parity is slowed ×1.7 by the cue, and the cue wins conflicts. Confirmed.
- **Interpretation (hypothesis level):** absolute facilitation goes with the existence of the scale effect. Every SGD variant has both; Adam has neither. This supports H5 as the cause of the facilitation, across activations and learning rates.
- **Observation:** under Adam, the parity is still learned much sooner than the plain clock predicts (R ≈ −1.3).
  - The explained-away clock assumes progress ∝ residual, which is true for SGD but not for Adam, whose per-parameter normalisation keeps step sizes up as the residual shrinks.
  - **Result:** the clock is an SGD-specific law. For Adam, "explaining away" is weaker than the residual predicts.
- **Observation:** depth 2 shows weak facilitation (R −0.34) despite a strong ×3.9 scale effect. The link between the scale effect and facilitation is not one-to-one. A candidate reason: in depth 2 the cue's growth is spread over two layers.

## 2026-12-22: E4 optimiser dependence (CONFIRMATORY, pre-registered, run once on the Mac; `runs/E4_analysis_output.txt`)
- Fresh initialisations 6000–6029.

  | optimiser | width | facilitation (T_iso / T_mix) | output ×8 speed-up |
  |---|---|---|---|
  | SGD | 128 | ×1.86 [1.76, 2.06] | ×4.37 |
  | SGD | 512 | ×1.52 [1.44, 1.60] | ×2.42 |
  | Adam | 128 | ×0.66 [0.63, 0.69] | ×0.94 |
  | Adam | 512 | ×0.51 [0.48, 0.53] | ×0.82 |

- **Pre-registered verdict: supported, 8/8 criteria.**
  - Under SGD, a previously learned cue accelerates the parity, and output scale accelerates it too.
  - Under Adam, the same cue *slows* the parity (classic competition), and output scale has no accelerating effect.
- **Status:** confirmed on held-out initialisations, not independently replicated.
- **Protocol typo, disclosed:** the protocol said "960 runs". The grid as specified (2 optimisers × 2 widths × 4 conditions × 30) is 480 runs, which is what ran. The design is otherwise as written.
- **Combined reading (hypothesis level).** Whether two strategies cooperate or compete during learning is not a property of the strategies alone. It depends on the optimiser's sensitivity to parameter scale. Under SGD, learning one strategy inflates shared output weights and so speeds up learning of the other. Adam's normalisation removes that channel, and plain competition remains.

## 2026-12-22: P7 same-kind race under Adam (EXPLORATORY; container; `runs/P7_output.txt`)
- Two 3-parities, Adam 1e-3, MLP and two-tower at width 128. Initialisations 7000–7019 × 3 data streams. Analysed with the E1b code restricted to width 128. The "OVERALL" line counts 3 widths and is not meaningful here.
- **Observation: coexistence is common under Adam.** 40% of two-tower mixed runs and 17% of MLP mixed runs end with prefA in 0.25–0.75. Under SGD the figure was ≤ 3% (two-tower) and ≤ 7% (MLP).
  - As a result, the race prediction loses most of its value: paired − base is +0.11 (two-tower) and +0.06 (MLP), with CIs including 0.
- **Interpretation (hypothesis level), consistent with P6/E4:** under Adam the shrinking residual does not slow the second strategy, because the normalised updates keep their size. So the losing strategy keeps being learned, and the two end up coexisting. Winner-take-all selection is a property of SGD-like dynamics, not of the task.
- **New hypothesis H6:** the fraction of runs ending in coexistence rises with how strongly the optimiser normalises gradients. Test: interpolate between SGD and Adam, e.g. Adam with large ε, or Adam's β2 → 0 vs SGD with momentum.

## 2026-12-22: P8 Adam-ε sweep for H6 (EXPLORATORY; container; `runs/P8_output.txt`)
- Mixed condition only, two 3-parities, width 128, initialisations 8000–8019. Learning rate = max(1e-3, 0.1·ε), so large ε behaves like momentum SGD with learning rate about 0.1.
- **Coexistence rate (prefA in 0.25–0.75) by ε:**

  | ε | 1e-8 | 1e-4 | 1e-3 | 1e-2 | 1e-1 |
  |---|---|---|---|---|---|
  | two-tower | 0.20 | 0.20 | 0.35 | 0.15 | 0.00 |
  | MLP | 0.10 | 0.10 | 0.00 | 0.10 | 0.10 |

- **Result:** inconclusive for H6. The two-tower reaches 0 coexistence only at the SGD-like extreme; the MLP shows no trend.
- **Diagnosis: likely insufficient measurement validity.** Runs stop early once mixed accuracy has been above 0.99 for 20 evaluations. Under Adam both pathways may still be moving at that moment, so "coexistence" is confounded with the time of measurement.
  - A proper test needs a fixed long budget with no early stop.
- H6 stays "proposed".

## 2026-12-22: T1/T2 transformer pilots, induction vs in-weights lookup (EXPLORATORY; Mac)
- **Testbed (`src/tf_race.py`, tests in `tests/test_tf_sampling.py`):**
  - 2-layer pre-LN transformer, d = 64, 2 heads, vocabulary 32 plus K table tokens, sequence length 16.
  - **I (induction):** copy the token that followed the trigger earlier in the sequence.
  - **P (in-weights):** answer = π_k(trigger), where k is a table token at position 0. K controls how hard the lookup is to learn.
  - **Mixed:** the token in context equals π_k(t). **Isolated:** the other strategy is right only at chance. **Conflict probes** give prefI.
- **T0** (K = 1): the lookup is learned in about 100 steps and induction in about 1,000. No race.
- **T2** (Adam 1e-3, initialisations 10–14):

  | K | T_I^iso | T_P^iso | final prefI (mixed) | T_mix |
  |---|---|---|---|---|
  | 8 | 550 | 250 | 0.01 | 300 |
  | 12 | 550 | 350 | 0.02 | 450 |
  | 16 | 550 | 500 | 0.05 | 650 |
  | 24 | 550 | 650 | 0.96 | 900 |
  | 32 | 500 | 800 | 1.00 | 700 |
  | 48 | 550 | 1,200 | 1.00 | 650 |

- **Observation:** adoption flips between K = 16 and K = 24, exactly where the isolated times cross. Every run is winner-take-all.
- **Observation:** mixed learning is slower than the faster isolated strategy, with log(T_mix / min T_iso) of about +0.2 to +0.5. Under Adam the two algorithms compete. This matches the MLP finding under Adam (E4).
- **SGD** (learning rate 0.3 or 1.0, momentum 0.9) did not train the transformer within 8,000 steps. SGD vs Adam cannot be compared in this testbed as configured; the leftover SGD runs were stopped.
- **Isolated times vary little across seeds** (inter-seed spread of about 50 steps). Per-seed prediction is therefore weakly testable here. The strong test is population-level: does adoption flip where the isolated times cross?

## 2026-12-22: Initialisation-time prediction of same-kind races (EXPLORATORY; `analysis/init_predict.py`)
- **Scores, computed in closed form from the initial weights** (the other 27 inputs approximated by a Gaussian):
  - **corr:** the network's initial correlation with each parity, E[f0·χ_S];
  - **align** = Σ_j |a_j|·|coef_{j,S}|;
  - **align2** = ‖a ⊙ coef_S‖.
- **Fitting set, E1b initialisations 2000–2039 (three scores tried, so multiple comparisons):**
  - Spearman(log align2_A/align2_B, log T_B^iso / T_A^iso) = +0.59 / +0.48 / +0.42 (widths 32 / 128 / 512).
  - Winner accuracy: 0.60–0.68.
- **Held-out set, E1 initialisations 1000–1039 (same scores, no changes):**
  - align2 Spearman +0.49 / +0.59 / +0.26; mixed-adoption accuracy 0.54–0.60;
  - align (L1): 0.57–0.69;
  - the signed correlation "corr" is at chance (0.39–0.58).
- **Result (exploratory, replicated on one held-out set):** the per-unit alignment of initial weights with each parity carries modest information about which strategy is faster (rank correlation about 0.3–0.6). It predicts the adopted strategy only about 60% of the time, against about 85% for the isolated-run race predictor and a 50% base.
- **Diagnosis:** most of the outcome-relevant variance is created during training (and by the data stream, per E1). The initial weights only partly determine it. This is consistent with E1's finding that the data stream carries outcome information beyond the initialisation.

## 2026-12-22: P9 frozen output layer (INVESTIGATIVE; container; `runs/P9_output.txt`)
- Design: MLP width 128, output weights frozen at their initial values, which removes the scale channel. Optional ×4 initial scale so the parity is learnable within budget. Initialisations 9000–9019.
- **Plain explained-away clock, R (median [CI]):**

  | initial scale | α | R | note |
  |---|---|---|---|
  | ×1 | 0.1 | −0.12 [−0.18, −0.04] | |
  | ×1 | 0.3 | +0.52 [+0.47, +0.63] | the parity is never learned in mixed runs; R is a lower bound from censoring, i.e. competition |
  | ×4 | 0.1 | −0.12 [−0.15, 0.00] | |
  | ×4 | 0.3 | −0.16 [−0.26, −0.06] | |

  - **Compare** the free output layer: R −1.3 to −2.2 (E2/E3).
- **Result (investigative):**
  - Removing the scale channel removes nearly all of the facilitation; the clock is approximately right again.
  - Any non-scale facilitation is at most about ×1.15, at the edge of the ±0.15 band.
  - With a strong cue and no scale channel, the cue *prevents* parity learning, which is classic competition.
- **Implication for E3's residual:** it is unlikely to be a large non-scale mechanism. The more likely cause is calibration mismatch: g was calibrated with a constant initial scale and applied to a scale that grows during learning, and the distribution of a across units may also differ.

## 2026-12-22: Independent re-implementation check of E2 (`analysis/reimpl_e2.py`)
- A fresh numpy script was written from the E2 protocol text only. It imports no project code and computes the clock as a cumulative sum.
- It reproduces all six E2 cell medians exactly (−1.715, −2.070, −1.449, −2.163, −0.049, −0.086).
- **Scope of the check:** it rules out analysis-code bugs in the primary statistic. It is *not* an independent replication of the experiment: same raw data, same author.

## 2026-12-22: P10 long-budget coexistence (INVESTIGATIVE; container; `runs/P10_output.txt`)
- Same-kind race, mixed condition only, a fixed 30,000 steps with no early stop. Initialisations 8100–8119.
- **Coexistence fraction (prefA in 0.25–0.75) at 2.5k / 5k / 10k / 20k / 30k steps:**

  | | 2.5k | 5k | 10k | 20k | 30k |
  |---|---|---|---|---|---|
  | MLP, Adam | 0.20 | 0.00 | 0.05 | 0.00 | 0.00 |
  | MLP, SGD | 0.10 | 0.00 | 0.00 | 0.00 | 0.00 |
  | two-tower, Adam | 0.15 | 0.20 | 0.05 | 0.05 | 0.00 |
  | two-tower, SGD | 0.10 | 0.10 | 0.10 | 0.05 | 0.05 |

  - In the two-tower under Adam, 30% of runs stay at intermediate preference (0.1–0.9) up to 10k steps and resolve by 30k.
- **Result:** H6 ("persistent coexistence under Adam") is **falsified**. Under Adam, coexistence is a slower-resolving transient, not a stable end state.
  - P7's coexistence rates were measured at an early stop and reflect resolution speed.
  - Selection is eventually winner-take-all under both optimisers.
- **Diagnosis of P7/P8:** the measurement time was confounded with resolution speed. This was the problem flagged in P8.

## 2026-12-22: E5 transformer race, induction vs in-weights lookup (CONFIRMATORY, pre-registered, run once on the Mac; `runs/E5_analysis_output.txt`)
- Fresh initialisations 20–39. 2- and 3-layer transformers, K = 12–32, Adam.
- **H1-pop: supported.** In 10/10 non-tie cells, the majority adopted strategy is the one with the shorter median isolated learning time.
  - Adoption flips between K = 16 and K = 24 in both architectures.
  - At the exact-tie cells (K = 20) the lookup dominates in L3 (19/20). In L2, 9/20 runs end in coexistence.
- **H1-a (secondary):** per-seed paired accuracy 0.94 [0.91, 0.96]. This is inflated by the many far-from-tie cells, so it is not a strong test.
- **H2-comp supported** (close races, n = 144): median log(T_mix / min T_iso) = +0.37 [+0.34, +0.39]. The mixed task is learned about 1.45× slower than the faster strategy alone, so the two algorithms compete under Adam.
- **Winner-take-all:** coexistence 6.2% overall, concentrated at ties.
- **Status:** confirmed on held-out initialisations, not independently replicated. A single task family, a single optimiser (Adam; SGD did not train this transformer).
- **Combined picture:**
  - **Which** strategy wins follows the race law: the faster one in isolation wins. This holds for two parities in MLPs and for induction vs lookup in transformers.
  - **How fast** the winner is learned depends on how the strategies interact through shared parameters. SGD with a shared output scale gives facilitation; Adam gives competition, here and in the MLP (E4).

## 2026-12-22: E6 race reversal (CONFIRMATORY, pre-registered, run once on the Mac; `runs/E6_analysis_output.txt`)
- Fresh initialisations 6100–6129. In 120/120 initialisations the cue is faster in isolation (precondition met in all cells).
- **SGD: the reversal is confirmed.** The slower parity wins in 60/60 runs; race-winner accuracy 0/30 at both widths, Wilson upper bound 0.11.
- **Adam: the prediction is not met,** and not because the race law held: 60/60 runs end with intermediate conflict preference (prefA about 0.4), so no run is "decided".
- **Pre-registered verdict: partial.**
- **Post-hoc diagnostics (exploratory):**
  - **Adam:** the cue dominates early (prefA 0.05 at 1k steps). The parity is nevertheless learned fully (accA0 = 1.0 by 5k). At 20k both strategies work alone (parity probe with the cue zeroed 1.00; cue-only probe 0.79). This is functional coexistence of two pathways, with conflict preference drifting toward the parity (0.05 → 0.4).
  - **SGD:** the cue-only probe falls to 0.54 (near chance). The parity takes over and the cue's contribution largely disappears.
- **Diagnosis:** the binary adoption readout (thresholds 0.25/0.75) assumes winner-take-all with two constant-magnitude features. With a continuous cue whose margin varies with |u·z|, an additive mixture of both pathways gives intermediate prefA. The readout failed to classify; it did not misclassify.
- **New hypothesis H3′ (a specific form of H3):** under logistic loss, the parity is gradually re-selected over the linear cue on long timescales. The parity can give every input the same margin, while the cue's margin shrinks near its decision boundary, so the loss keeps pushing weight toward the parity.
  - **Predictions:** prefA keeps rising under Adam toward > 0.75 with long training; under SGD at α 0.3 (cue-dominated at 20k, E2), prefA rises with long training.

## 2026-12-22: P11 long training, re-selection test of H3′ (INVESTIGATIVE; Mac; `runs/P11_output.txt`)
- Mixed condition, parity plus linear cue, MLP width 128, 100,000 steps, initialisations 6200–6209.
- **Median prefA at 1k / 5k / 20k / 50k / 100k steps:**

  | optimiser, α | 1k | 5k | 20k | 50k | 100k | note |
  |---|---|---|---|---|---|---|
  | Adam, 0.1 | 0.05 | 0.19 | 0.39 | 0.51 | 0.52 | cue-only probe stays at 0.72 |
  | Adam, 0.3 | 0.02 | 0.08 | 0.19 | 0.27 | 0.28 | |
  | SGD, 0.3 | 0.04 | 0.15 | 0.23 | 0.26 | 0.28 | |
  | SGD, 0.1 | 0.38 | 0.88 | 0.94 | 0.96 | 0.97 | cue-only probe 0.51: the cue is dropped |

  - The parity is fully functional on its own in every case (accA0 = 1.0).
- **Result:** H3′ (full re-selection toward the parity) is **falsified**. The drift plateaus by about 50k steps at a stable mixture in which both pathways stay functional.
- **Observation:** at α 0.3, SGD and Adam reach the same plateau (0.28). The end-state balance is set by the task and loss, not the optimiser. At α 0.1 they differ sharply: SGD's scale-driven takeover drops the cue entirely.
- **Hypothesis (H7):** the plateau is where the two pathways' margins balance on conflict inputs. The parity wins inputs with |u·z| below a threshold set by the ratio of output magnitudes, and the cue wins above it.
  - **Testable prediction:** prefA at the plateau equals P(|u·z| < θ) for a single θ per run. This could be checked by conditioning conflict preference on |u·z|.

## 2026-12-22: P12 margin balance, test of H7 (INVESTIGATIVE; Mac; `runs/P12_output.txt`)
- Design: P11 repeated on new initialisations 6300–6309. At the end of training, conflict preference is measured as a function of |u·z| over 50,000 inputs.
- **Result: H7 is supported.** In the mixture cells (Adam α 0.1 / 0.3, SGD α 0.3):
  - the rule "the parity decides iff |u·z| < θ" classifies 98–99% of conflict decisions;
  - it explains 93–98% of the disagreement beyond the trivial rule (minimum over runs 0.90).
  - Conflict preference by |u·z| decile is a sharp step: for example, Adam α 0.1 gives [1, 1, 1, 1, 1, 0.19, 0, 0, 0, 0].
- **Observation:** under SGD at α 0.1 the parity decides everywhere except the top decile of |u·z| (0.49). The cue survives only as a vestige at extreme magnitudes.
- **Interpretation:** "coexistence" in abrupt + gradual pairs is an additive combination of two fully working pathways. Their relative output magnitude sets a single decision boundary in input space. Optimiser and cue strength move the boundary.

## 2026-12-22: E7 margin-balanced mixtures (CONFIRMATORY, pre-registered, run once; container; `runs/E7_analysis_output.txt`)
- Fresh initialisations 6400–6419, 60k steps.
- **P1 (H7): confirmed in 5/5 mixture cells.** E = the fraction of the disagreement beyond the trivial rule that is explained by a single |u·z| threshold:

  | cell | E [CI] |
  |---|---|
  | Adam α 0.1 | 0.983 [0.977, 0.988] |
  | Adam α 0.2 | 0.986 [0.984, 0.987] |
  | Adam α 0.3 | 0.984 [0.982, 0.985] |
  | SGD α 0.2 | 0.944 [0.923, 0.951] |
  | SGD α 0.3 | 0.936 [0.912, 0.946] |

- **P2: supported.** The Adam plateau falls with cue strength: median prefA 0.51 / 0.34 / 0.26. Differences: +0.18 [+0.16, +0.19] and +0.07 [+0.07, +0.08].
- **P3: supported.** SGD α 0.1: the parity takes over (median prefA 0.94; the cue decides only in the top |u·z| decile). SGD α 0.2 / 0.3: mixtures (0.45 / 0.26).
- **Observation:** at α 0.3, SGD and Adam reach the same plateau (0.26), replicating P11. At α 0.1 and 0.2 they differ, with SGD favouring the parity. The optimiser matters where the scale channel can tip the balance.
- **Status:** confirmed on held-out initialisations, not independently replicated.

## 2026-12-22: T3, SGD-trainable transformer (EXPLORATORY; Mac)
- **Question:** does SGD with momentum 0.9, linear warm-up (500 steps) and gradient clipping (1.0) train the E5 transformer (2 layers) on induction (I) and lookup (P) alone?
- **Grid:** lr ∈ {0.03, 0.1, 0.3, 1.0}, 3 initialisations, 10k steps.
- **Purpose:** a prerequisite for testing the output-scale account in transformers. No prediction; a setting is chosen from this run for later work.

## 2026-12-22: T3 result, and the T4 prediction (written before T4 runs)
- **T3 (exploratory, Mac).** SGD with momentum 0.9 and 500 warm-up steps trains the E5 transformer:
  - **lr 0.03 and 0.1:** induction and lookup alone each reach 95% in 700–1,200 steps.
  - **lr 0.3:** induction stalls at 0.76–0.90; lookup still reaches 95%.
  - **lr 1.0:** fails.
  - **Observation:** the output-weight norm grows much more for lookup (10–28) than for induction (7–9).
  - **Caveat found in the smoke test:** with clip 1.0, clipping is active on about 100% of early steps. That makes "SGD + clip" close to normalised-gradient descent, which could remove the scale channel just as Adam does. T4 therefore includes an unclipped SGD arm (lr 0.03).
- **T4 (INVESTIGATIVE).** Three arms:
  - Adam 1e-3;
  - SGD 0.1 + clip;
  - SGD 0.03 without clip.

  K ∈ {12, 20, 28}, initialisations 7100–7109, 2 layers. Statistic as in E5: median log(T_mix / min T_iso), times to 90%.
- **Predictions:**
  - **(a)** Adam replicates E5: competition, statistic > 0.
  - **(b)** If the output-scale mechanism carries over, unclipped SGD gives a statistic below Adam's, with a CI that excludes Adam's median, and ≤ 0. Kill: unclipped SGD ≥ Adam.
  - **(c)** SGD + clip is no lower than Adam, because normalisation removes scale. This one is a guess at low confidence.

## 2026-12-22: T4 result (INVESTIGATIVE; Mac; `runs/T4_output.txt`) and the T5 prediction
- **T4 result.** Statistic: median log(T_mix / min T_iso), all runs | close races.

  | arm | all runs | close races | clipping active | E5 (Adam) |
  |---|---|---|---|---|
  | Adam 1e-3 | +0.35 [+0.31, +0.38] | +0.375 | – | +0.37 |
  | SGD 0.03, no clip | +0.00 [0.00, +0.07] | +0.09 [0.00, +0.15] | – | – |
  | SGD 0.1 + clip | +0.17 [+0.09, +0.20] | +0.19 | 76% of steps | – |

  - **(a) supported:** Adam replicates E5's competition on new initialisations.
  - **(b) partly supported:** unclipped SGD sits well below Adam (CI excludes it), so the competition is abolished, but there is no facilitation (statistic ≈ 0, not < 0).
  - **(c) falsified:** clipped SGD is intermediate, not Adam-like.
- **Diagnosis (insufficient sensitivity, likely):** in close races both strategies arrive at about the same time, and under SGD near the end of the 500-step warm-up. Facilitation needs one strategy to finish first so it can inflate scale, so this design can hardly show it.
- **T5 (INVESTIGATIVE).** A direct test of the scale channel in the transformer, with induction (I) as the target:
  - arms: scratch; pretrain on lookup (P) 2000 steps; same plus output-layer reset; random-label sham pretraining; out_scale 2 / 4 / 8;
  - Adam 1e-3 vs SGD 0.03 (momentum 0.9, warm-up 500, no clip); initialisations 7200–7209;
  - pairwise speed ratio T_I / T_I(scratch).
- **Predictions (from the MLP results P4/P5/P6):**
  - **(1) SGD:** out_scale 8 ratio < 0.8, monotonic in scale. **Kill:** ratio ≥ 0.9, meaning the scale channel does not carry over.
  - **(2) SGD:** preP ratio < 1, and the output reset brings it back towards 1; sham ≈ 1.
  - **(3) Adam:** out_scale ratios within [0.85, 1.15].

## 2026-12-22: T5 result (INVESTIGATIVE; Mac; `runs/T5_output.txt`)
- **(1) falsified (kill criterion met).** Under SGD, out_scale 2 / 4 / 8 gives induction speed ratios 0.94 / 0.94 / 1.00. The output-scale channel that carries MLP facilitation is absent for induction in this transformer.
- **(2) falsified in direction.** Pretraining on lookup *slows* induction: SGD ×2.74, Adam ×3.74.
  - The random-label sham also slows it (×1.80 / ×1.55), so part of the slowdown is a generic cost of a previously trained network.
  - Under SGD, resetting the output layer removes most of the lookup-specific slowdown (×2.74 → ×1.37, near or below the sham). Under Adam it barely helps (×3.23).
  - **Interpretation (hypothesis):** under SGD, interference sits mostly in the committed readout; under Adam, in the body.
- **(3) falsified.** Adam out_scale slows induction monotonically (×1.09 / ×1.22 / ×1.45), outside the predicted ±15% band.
- **Diagnosis:** the intervention reached its target (the output norm was changed as intended) but learning speed did not change, i.e. "representation changed, behaviour didn't". Candidate causes, to be tested rather than assumed:
  - **(i)** induction is bottlenecked by attention (QK) learning, whose gradient is not simply proportional to readout scale;
  - **(ii)** the final LayerNorm before the readout.
- **Next:** T5b, the same scale manipulation on the *lookup* target (a feed-forward in-weights mapping, closer to the MLP case). If lookup speeds up with scale under SGD, the channel is circuit-specific.
- **Transformer conclusion so far:** SGD removes the competition seen under Adam (T4) but produces no facilitation. The MLP mechanism does not transfer.

## 2026-12-22: T5b result (EXPLORATORY; Mac; `runs/T5b_output.txt`)
- **Lookup target:**
  - SGD out_scale 2 / 4 / 8 → speed ratios 0.90 / 0.80 / 0.84 (CIs below 1).
  - Adam → 1.00 / 1.00 / 1.13.
- **Result (exploratory):** the output-scale channel exists in the transformer for the feed-forward lookup but not for attention-based induction (T5), and only under SGD.
  - It is much weaker than in the MLP: width 128 gave g = 1.31 at s = 2 to 7.08 at s = 16 (speed-up factors). Here it is at most about 1.25×, and it saturates by s = 4.
  - The final LayerNorm is shared by both targets, so it cannot alone explain why induction gets no benefit. Candidate (i), the attention bottleneck, is favoured but not tested directly.
- **This explains T4 (hypothesis):** in transformer races between induction and lookup, the only scale channel runs from induction to lookup, and it is weak. SGD therefore removes Adam's competition without producing net facilitation.

## 2026-12-22: T6 prediction, attention-bottleneck test (INVESTIGATIVE; written before running)
- **Second candidate explanation, noticed while designing T6.** Behind the final LayerNorm, scaling the readout ×s multiplies the gradient to *every* upstream parameter by s. Under SGD it is therefore close to a body-wide ×s learning-rate increase, plus a ×s logit temperature. T3 showed that induction's learning time barely depends on lr between 0.03 and 0.1, and T5 used a 500-step warm-up that dominates SGD timing (scratch ≈ 875 steps). So the T5 null may be a sensitivity problem: induction was not lr-limited in that regime. This is not necessarily an attention-specific bottleneck.
- **Design:**
  - SGD with momentum 0.9, **no warm-up**, no clip; targets I and P; K 20; initialisations 7300–7309.
  - Part 1: lr ∈ {0.003, 0.01, 0.03, 0.1}.
  - Part 2, at lr 0.01: out_scale 4; lr ×4 only for attention sublayers (`attnx4`); lr ×4 for everything except attention and readout (`restx4`: embeddings, MLPs, LayerNorms); lr ×4 for the readout only (`readoutx4`).
- **Predictions:**
  - **H9 (attention bottleneck for induction):** for I, `attnx4` ratio < 0.6 and below `restx4`. Kill: `attnx4` ≥ `restx4`.
  - **Effective-lr account of output scale:** if I is lr-limited at lr 0.01 (T ∝ lr^-β with β > 0.5 between 0.003 and 0.03), then outscale4 on I gives ratio < 0.8. If outscale4 ≈ 1 even then, the null in T5 is not a sensitivity artefact.
  - For P, `restx4` should help more than `attnx4`. Lookup lives in the embeddings and MLPs; this is a lower-confidence guess.

## 2026-12-22: T6 result (INVESTIGATIVE; Mac; `runs/T6_output.txt`)
- **H9 (attention bottleneck specific to induction): not supported.**
  - For I, `attnx4` = 0.67 [0.64, 0.68]. That is below `restx4` (0.76), so the kill criterion is not met, but it misses the < 0.6 target.
  - Lookup shows the same pattern (`attnx4` 0.68, `restx4` 0.76), so attention learning rate does not limit induction more than lookup.
  - Learning speed is limited in a distributed way: no single group ×4 matches a global ×3 (0.55 for both targets).
- **Effective-lr account of output scale: prediction failed.**
  - Induction *is* lr-limited without warm-up (T ∝ lr^-0.72; lr 0.1 diverges).
  - Even so, outscale4 gives only 0.90 for I, against 0.76 for P.
  - So T5's null for induction was not only a warm-up sensitivity artefact. Output scale helps lookup more than induction in both regimes (T5/T5b: 1.00 vs 0.84; T6: 0.90 vs 0.76).
- **Remaining candidate:** out_scale changes two things, the gradient to the body (×s) and the logit temperature (×s). The temperature part may hurt induction specifically.
- **Next:** T6b (exploratory) separates them at lr 0.01:
  - `temp4` = out_scale 4 with body lr ×¼, so the body's gradient steps match baseline and only the temperature changes;
  - `bodyx4` = attention and rest lr ×4 with no output scaling.
  - **Prediction:** I: `temp4` > 1 (temperature slows induction); P: `temp4` ≈ 1. Low confidence.

## 2026-12-22: T6b result (EXPLORATORY; Mac; `runs/T6b_output.txt`)

| arm | I | P |
|---|---|---|
| `bodyx4` (body lr ×4, no output scaling) | 0.61 | 0.51 |
| `temp4` (out_scale 4, body steps matched to baseline) | 2.65 | 1.89 |
| `outscale4` | 0.90 | 0.76 |

- **Prediction:** half right. `temp4` slows induction, as predicted, but it also slows lookup, which was predicted to be about 1.
- **Interpretation (hypothesis):** out_scale acts through two opposing channels: a body-gradient boost (helps) and a sharper-output / relatively slower readout cost (hurts). Induction pays the larger cost (2.65 vs 1.89) and gains less from the boost (0.61 vs 0.51), so its net benefit is small.
- **Caveats:**
  - The two parts do not compose multiplicatively: 0.61 × 2.65 = 1.62, against 0.90 observed. So `temp4` is not a clean "temperature only" arm. It also changes the readout's relative learning rate and softmax saturation.
  - This is a qualitative decomposition, not a quantitative model.
- **Status of the transformer mechanism thread:**
  - **Observations:** the readout-scale facilitation is weak in the transformer (T5b, T6). This is not because attention specifically limits induction (T6), and not only a warm-up artefact (T6).
  - **Hypothesis:** in this pre-LN transformer with softmax over 32 tokens, output scale also sharpens the predictions, and that cost offsets most of the gradient gain. The MLP (binary output, no LayerNorm) has no comparable cost.
  - **Untested:** whether a binary-output transformer would show MLP-strength facilitation.

## 2026-12-22: T7 prediction, binary-readout transformer (INVESTIGATIVE; written before running)
- **Task:** the same induction / lookup tasks, but the label is a fixed random balanced bit of the answer token (seed 999), read out through 2 logits. Lookup now only needs a K×V bit table. Induction must copy the token and then map it to its bit. Smoke test: Adam learns lookup in 500 steps; induction reaches 77% at 1,500 steps.
- **Design:** SGD lr 0.01, momentum 0.9, no warm-up; arms scratch, out_scale 2 / 4 / 8, `temp4`, `bodyx4` (as in T6b). Adam 1e-3 with scratch and out_scale 2 / 4 / 8. Targets I and P; initialisations 7400–7409.
- **Prediction (H11, a corollary of H10):** if the 32-way output-sharpening cost is what blunts the scale channel, then with a binary readout under SGD:
  - induction out_scale 4 ratio < 0.75;
  - out_scale 8 < out_scale 4 (monotonic, as in the MLP);
  - `temp4` cost for induction < 2.0 (vs 2.65 for 32-way).
  - **Kill:** induction out_scale 4 ≥ 0.85, i.e. no better than the 32-way 0.90.
  - Adam: out_scale ratios within [0.85, 1.15].

## 2026-12-22: T8 prediction, binary-readout transformer race (INVESTIGATIVE; container, in parallel with T7 on the Mac; written before running)
- **Design:** binary readout; conditions I, P, mixed; K 20; Adam 1e-3 vs SGD 0.01 (momentum 0.9, no warm-up); initialisations 7500–7509. Statistic as in T4: median log(T_mix / min T_iso).
- **Prediction:** SGD statistic < Adam's (CI-separated) and ≤ 0. Kill: SGD ≥ Adam.
- **Caveat:** lookup is far faster than induction in the binary task (smoke test), so few races will be close. The facilitation that matters here is lookup → induction, which shows only if the mixed condition is learned faster than lookup alone. That is the facilitation the MLP showed.

## 2026-12-22: T7 result (INVESTIGATIVE; Mac; `runs/T7_output.txt`) and the T9 prediction
- **H11 falsified (kill criterion met).** With a binary readout under SGD, induction's out_scale ratios are 1.01 / 1.04 / 1.18 for scale 2 / 4 / 8. The 32-way output-sharpening cost is not why induction ignores readout scale.
  - Lookup now shows a clean, monotonic, MLP-like channel: 0.91 / 0.76 / 0.64.
  - Adam: induction slows with scale (1.10 / 1.26 / 1.56); lookup ≈ 1 to 1.17.
  - `temp4` for induction: no run reached 90% within 10k steps. This is uninformative (body lr ×¼ on a slow baseline of 7,900 steps); a budget issue, not a finding.
- **Key contrast:** `bodyx4` speeds induction 2.6× (0.39), yet out_scale 4 (which multiplies body gradients ×4 under SGD) does nothing. Body learning rate is not the limit. Something specific to a larger readout cancels the gain for induction only.
- **New candidate (H12, readout-alignment bottleneck):** induction can only form once the readout maps copied-token features to the right bits. Under SGD the readout's gradient does not grow with its own scale, so a ×s readout re-aligns s× more slowly in relative terms. Lookup does not need this, because the embedding table can adapt to any fixed readout direction.
- **T9 design:** SGD 0.01, binary; arms scratch, out_scale 4, out_scale 4 + readout lr ×4 (`scale4_ro4`, keeping the readout's relative learning speed constant), readout lr ×4, readout lr ×16; targets I and P; initialisations 7600–7609.
- **Prediction (H12):**
  - induction `scale4_ro4` ratio < 0.7 (gain restored), well below `scale4`;
  - readout lr alone (×4, ×16) speeds induction more than lookup.
  - **Kill:** `scale4_ro4` ≥ 0.9 for induction.

## 2026-12-22: T8 and T9 results; gradient diagnosis; T10 and T8b predictions
- **T8 (INVESTIGATIVE; container; `runs/T8_output.txt`): prediction supported.**
  - The binary transformer shows race facilitation under SGD: T_mix 1,250 vs T_P 1,825 (T_I 8,500). log(T_mix / min T_iso) = −0.447 [−0.504, −0.361].
  - Adam: 0.000 [0.000, +0.144].
  - Lookup is adopted in 10/10 runs under both optimisers. There are no close races, so this is facilitation of the faster strategy by the slower one, not a race-outcome change.
- **T9 (INVESTIGATIVE; Mac; `runs/T9_output.txt`): H12 falsified (kill met).** Induction: `scale4_ro4` 1.05, readout lr ×4 1.04, ×16 1.14. Readout learning speed is irrelevant for induction.
- **Gradient diagnosis (exploratory, 2 initialisations, container):**
  - With out_scale 4, gradients to attention and to the rest of the body are about 5× baseline at step 0, but only about 1.1–1.5× by step 200.
  - The readout norm stays about 3.5× baseline throughout, so the scale manipulation persists but its gradient effect does not.
  - The residual norm before the final LayerNorm grows only 1.13× (scale 4) and 1.68× (scale 8), too little alone to cancel ×4 through LayerNorm's 1/σ factor. The projection part of the LayerNorm Jacobian remains a candidate.
- **T10 (Mac):** the T7 design without the final LayerNorm. Initialisations 7700–7709.
  - **Prediction:** if the final LayerNorm cancels the scale channel, induction out_scale 4 ratio < 0.7. **Kill:** ≥ 0.9.
- **T8b (container):** SGD binary race, conditions P and mixed, readout trainable vs frozen; initialisations 7500–7509.
  - **Prediction (MLP analogy, P9):** the facilitation log(T_mix / T_P) ≈ −0.45 with a trainable readout shrinks towards 0 when frozen (|frozen| < half of trainable). **Kill:** frozen ≤ trainable, i.e. facilitation as large or larger.

## 2026-12-22: T8b and T10 results; E8 pre-registered
- **T8b (INVESTIGATIVE; container; `runs/T8b_output.txt`): prediction not met, kill not met.**
  - Freezing the readout reduces SGD race facilitation from −0.447 [−0.504, −0.361] to −0.275 [−0.345, −0.215], a 38% reduction against a predicted > 50%.
  - Unlike the MLP (P9, where freezing abolished it), most of the transformer facilitation does not need readout learning. The non-readout channel is unidentified.
- **T10 (INVESTIGATIVE; Mac; `runs/T10_output.txt`): kill met.** Without the final LayerNorm, induction's out_scale ratios are 1.00 / 0.98 / 0.98. The LayerNorm is not why induction ignores readout scale.
  - Lookup's channel becomes stronger and MLP-like: 0.90 / 0.69 / 0.46.
- **Summary of the induction-insensitivity hunt.** Ruled out:
  - 32-way output (T7);
  - attention-specific bottleneck (T6);
  - warm-up (T6);
  - readout relative learning speed (T9);
  - final LayerNorm (T10).

  Observed (diagnosis, 2 initialisations): the readout scale persists, but its gradient boost to the body collapses from about 5× to about 1.2× within about 200 steps. The body adapts in a way that cancels the readout gain for induction. Cause unidentified; the thread is parked.
- **E8 pre-registered** (`docs/04i_protocol_E8.md`): a confirmatory test of T8/T8b on fresh initialisations 8000–8019 across K 12 / 20 / 28.

## 2026-12-22: T11 (EXPLORATORY; container, in parallel with E8 on the Mac)
- **Question:** the 60% of SGD race facilitation that survives a frozen readout (T8b) may come from partial induction progress adding evidence in the mixed condition. If so, it needs attention learning.
- **Arms:** normal; attention frozen (lr ×0); attention and readout frozen. Conditions P and mixed; K 20; initialisations 7800–7809.
- **Expectation (not a formal prediction):** with attention frozen, log(T_mix / T_P) moves towards 0.
- **Caveat:** lookup may also need attention to read the table token, so T_P may change. The within-arm comparison remains valid only if P is still learned.

## 2026-12-22: E8, binary-transformer SGD facilitation (CONFIRMATORY, pre-registered, run once; Mac; `runs/E8_analysis_output.txt`)
- **Decision: CONFIRMED.**
  - **P1:** SGD facilitation in 3/3 K. F = −0.31 / −0.46 / −0.58 for K 12 / 20 / 28, all CIs < 0.
  - **P2:** optimiser dependence in 3/3 K. Adam − SGD = +0.35 / +0.48 / +0.65, CIs > 0. Adam F = 0.00 / 0.00 / +0.10.
  - **P3: supported.** A frozen readout reduces but does not abolish facilitation: pooled F −0.30 [−0.34, −0.26]; frozen − trainable +0.16 [+0.13, +0.19].
- **Observation (not pre-registered):** facilitation grows with lookup difficulty (K), i.e. the harder lookup is alone, the more the induction pathway helps.
- **Process note:** the first E8 launch on the Mac was stopped and restarted once (cause unknown; one runner was active at the end). Runs are deterministic and files are keyed by config hash, so the restart overwrote partial outputs with identical runs. 360/360 completed.
- **Status:** confirmed on held-out initialisations, not independently replicated. Together with E4 (MLP), the optimiser-dependent sign of strategy interaction now holds in two architectures. The mechanism differs, though: in the MLP the readout scale carries almost all of it (P9), in the transformer only about 35–40%.

## 2026-12-22: T11 result (EXPLORATORY; Mac; `runs/T11_output.txt`) and the T12 prediction
- **T11.**

  | arm | log(T_mix / T_P) | T_P |
  |---|---|---|
  | normal | −0.47 | 1,775 |
  | attention frozen | **−0.61** [−0.68, −0.56] | 7,550 |
  | attention and readout frozen | −0.32 | – |

  - The facilitation does not need attention learning, so it cannot be carried by a forming induction circuit.
- **Confound identified (this concerns how E8 is interpreted, not its numbers).** In the mixed condition the answer token is also *present in the context*. Even with random, frozen attention, a pooled bag of context tokens carries weak evidence about the label. The mixed condition may therefore be faster because it contains extra evidence, not because two strategies interact.
- **T12 control.** New condition `Pbag`: lookup with π(t) planted at a random context position other than after the trigger (unit-tested). Its presence is available as evidence, but copying from after the trigger does not work.
  - Arms: SGD 0.01 normal; SGD attention-frozen; Adam 1e-3. Conditions P, Pbag, mixed; K 20; binary; initialisations 7900–7909.
- **Prediction:**
  - **(bag-evidence account)** log(T_Pbag / T_P) is at least 70% of log(T_mix / T_P) under SGD;
  - **(interaction account)** log(T_Pbag / T_P) ≈ 0 (CI includes 0) while log(T_mix / T_P) < 0.
  - Whichever holds decides how E8 must be described.

## 2026-12-22: T12 result (INVESTIGATIVE; Mac; `runs/T12_output.txt`): **E8 reinterpreted**
- **Bag-evidence account supported; interaction account rejected.**
  - SGD: log(T_Pbag / T_P) = −0.451 [−0.514, −0.397] vs log(T_mix / T_P) = −0.470. With evidence matched, log(T_mix / T_Pbag) = +0.000 [−0.043, 0.000].
  - Attention frozen: −0.658 vs −0.621; mixed vs Pbag −0.012.
  - Adam: no effect in either comparison.
- **Correction (E8's numbers stand; its interpretation changes):**
  - E8 confirmed that the *mixed* condition is learned faster than lookup alone under SGD and not under Adam. T12 shows the whole difference comes from the answer token being present in the context, a weak extra cue that SGD exploits (via pooled context, even with frozen attention) and Adam does not need, because its lookup is learned in about 300 steps.
  - It is **not** evidence that the induction strategy facilitates the lookup strategy. With an evidence-matched baseline (Pbag), there is no strategy interaction in the binary transformer under either optimiser.
  - The E8 P3 result (partly readout-dependent) describes how the extra cue is exploited, not a strategy interaction.
- **Knock-on concern:** E5 and T4 (32-way) measured competition as T_mix vs min(T_I, T_P). The mixed condition carries the same extra cue, which should *speed up* mixed. So the competition E5 found under Adam (+0.37) is, if anything, an underestimate. But T4's "SGD ≈ 0" could be real competition cancelled by the cue.
- **Next:** T13 re-measures 32-way transformer interaction against an evidence-matched baseline, min(T_I, T_Pbag), under Adam and SGD.
- **Diagnosis category for the original misreading:** the measurement did not isolate the variable. The control "lookup alone" removed both the second strategy *and* the extra evidence. This violates "a control should destroy only the information under test".

## 2026-12-22: T13 prediction (written before running)
- **Design:** 32-way transformer as in E5/T4 (2 layers); K ∈ {16, 20, 24}; Adam 1e-3 vs SGD 0.03 (momentum 0.9, warm-up 500); conditions I, P, Pbag, mixed; initialisations 8100–8109.
- **Statistics:** the original, log(T_mix / min(T_I, T_P)), and the corrected, log(T_mix / min(T_I, T_Pbag)).
- **Predictions:**
  - **(a)** Adam corrected statistic > 0 with a CI excluding 0, i.e. E5's competition survives the corrected baseline. **Kill:** CI includes 0 or lies below it, in which case E5's competition claim must be withdrawn.
  - **(b)** SGD corrected ≥ SGD original. Whether SGD then shows competition is left open.

## 2026-12-22: T13 result (INVESTIGATIVE; Mac; `runs/T13_output.txt`)
- **(a) supported:** E5's competition survives the evidence-matched baseline. Adam corrected statistic +0.420 [+0.243, +0.435], identical to the original.
  - In the 32-way task the planted answer token does not help lookup: it slightly slows it under Adam (T_Pbag 625–900 vs T_P 500–675). So the confound that created E8's "facilitation" does not inflate the mixed condition here.
- **(b) supported:** SGD corrected = original = +0.057 [+0.026, +0.080]. That is small but non-zero competition under SGD, consistent with T4's +0.00 [0, +0.07].
- **Transformer bottom line after the correction:**
  - Adam: clear competition between induction and lookup (E5 confirmed; T13 robust to the confound).
  - SGD: weak competition (+0.06).
  - Facilitation between strategies: not observed in any transformer setting tested.
  - So the optimiser *weakens* competition in the transformer but does not flip its sign, unlike in the MLP.
- **Audit of the MLP results for the same flaw:** E4/E6/P4/P5 measure facilitation as the time for the *parity* probe with the cue zeroed (accA0) to rise, or as pretraining effects with an invalid cue. Neither can be sped up by extra evidence in the input, because the probe removes the cue and the P4 cue is invalid. The MLP facilitation claims are not affected by this confound.

## 2026-12-22: T14 prediction (written before running)
- **Question:** does learning induction first speed up later lookup through readout scale, under SGD? This is the one direction in which the transformer's scale channel exists (T7, T10).
- **Design:** 32-way, K 20, 2 layers. Pretrain on I for 2,000 steps, then train on P (where copying is invalid). Arms:
  - scratch;
  - preI;
  - preI + readout reset to init (`preI_reset`);
  - preI + readout reset to the init direction but rescaled to the post-pretraining norm (`preI_reset_rescaled`);
  - random-label sham.

  Adam 1e-3 vs SGD 0.03 (momentum 0.9, warm-up 500); initialisations 8200–8209.
- **Key statistic:** paired T_P(`preI_reset_rescaled`) / T_P(`preI_reset`). The body is identical in both; only the readout norm differs.
- **Prediction:** SGD ratio < 0.85 with CI < 1 (scale facilitates lookup after induction learning); Adam ratio within [0.9, 1.1]. **Kill (SGD):** ratio ≥ 0.95.

## 2026-12-22: T14 result (INVESTIGATIVE; Mac; `runs/T14_output.txt`)
- **Prediction falsified (SGD kill criterion met).** Rescaled vs reset readout, same body: SGD 1.04 [1.00, 1.08] (predicted < 0.85). Adam 1.19 [1.13, 1.24], also outside its predicted [0.9, 1.1].
- Pretraining on induction slows later lookup: SGD x1.30, Adam x1.65. Under SGD the random-label sham slows it just as much (x1.26), so there is no sign of an induction-specific effect there.
- **Observation:** from scratch, a larger readout does speed lookup under SGD (T5b: 0.90 at x2, 0.80 at x4). After induction pretraining, a x2.5 norm does not. The channel therefore depends on the state of the body, not only on readout norm.
- **Conclusion:** no route by which one strategy facilitates the other has been found in this transformer, in either direction (T5, T14).
- **Open:** whether the MLP/transformer difference comes from the architecture or from the task pair. All MLP results use parity + linear cue; all transformer results use induction + lookup, so the two are confounded.

## 2026-12-22: T15 pilot (EXPLORATORY): the MLP's task in a transformer
- **Why:** MLP results use parity + linear cue, transformer results use induction + lookup. "Facilitation does not carry over to transformers" therefore confounds architecture with task.
- **Pilot:** a 2-layer transformer with one token per bit plus one cue token (scalar read-out, logistic loss, as in the MLP), trained on the parity alone. n in {10, 16}; Adam 3e-4 / 1e-3; SGD momentum 0.9, lr 0.003 / 0.01 / 0.03; 2 initialisations; 10k steps. No prediction; it only selects a trainable setting per optimiser, from the parity-alone condition.

## 2026-12-22: T15 pilot result and T15 prediction (written before running T15)
- **Pilot (`runs/T15p_output.txt`):** at n = 16, Adam 3e-4 learns the parity in 400-600 steps and SGD 0.003 in 3,200-3,600. Both are chosen from the parity-alone condition only. n = 10 is too fast to time.
- **T15 design:** E4's conditions in the transformer (n 16, cue d 10, alpha 0.1): A (parity alone), B (cue alone), mixed, A with out_scale 8. Adam 3e-4, SGD 0.003 (momentum 0.9); fresh initialisations 9100-9109.
- **Statistics (as in E4):** F = log(T_A / T_mixed) and S = log(T_A / T_A_s8), times for accA0 (parity probe, cue zeroed) to reach 90%. The probe contains no cue, so extra in-context evidence cannot raise it (the E8 flaw).
- **Predictions:**
  - **Task account** (the task pair matters, not the architecture): SGD F > 0 and Adam F < 0, CIs excluding 0, as in E4.
  - **Architecture account:** SGD F <= 0 (CI upper bound <= 0 or CI including 0).
  - I expect the architecture account, because scale effects were weak in T5-T14. S under SGD is expected to be smaller than the MLP's (E4: > log 2).
- **Disclosed limits:** optimiser settings, n and batch size differ from E4, so only signs are comparable, not magnitudes.
- **T15 change before any comparison was seen:** the first launch was stopped after 10 Adam parity-alone runs because evaluation dominated the run time (1.9 s each) and the cue-only arm never met its stopping rule. Now: probes of 1,000 items instead of 2,000, and the cue-only arm stops after 3 evaluations with accB >= 0.95. No mixed or out_scale result had been produced or read. All arms are rerun from scratch; the partial output is kept aside and not used. Statistics and predictions are unchanged.

## 2026-12-22: T15 result (INVESTIGATIVE; Mac; `runs/T15_output.txt`) and T15b prediction
- **Adam:** F = -0.964 [-1.488, -0.593]. The cue slows parity learning x2.6: competition, as in the MLP (E4).
- **SGD: inconclusive.** F = +0.282 [-0.944, +0.701], n = 10. The written criterion counted "CI includes 0" as support for the architecture account. That criterion was badly chosen: this interval also contains MLP-sized facilitation (E4: x1.5-1.9), so no conclusion is drawn.
- **Scale:** out_scale 8 slows the parity under SGD (x0.46 [0.21, 0.72]; 4/10 runs capped), the opposite of the MLP. The pilot also found larger SGD learning rates slower at n = 16, so this may be instability from an effectively larger step (hypothesis).
- **Process note:** 10 cue-only Adam files from the aborted launch were written into the new folder by leftover workers. They were identified by config and moved out before the analysis.
- **T15b:** SGD only, arms A and mixed, 40 fresh initialisations 9200-9239, same settings. The decision uses the fresh runs only (T15 is not pooled).
  - **Decision rule:** facilitation if the CI lower bound > 0; competition if the upper bound < 0; no MLP-sized facilitation if the upper bound < log 1.25; otherwise inconclusive.
  - **Prediction:** no facilitation (low confidence, since T15's point estimate is positive).

## 2026-12-22: T15b stopped before completion (user request)
- The user asked to pause experiments on the Mac. T15b was stopped partway (at least 40 of 80 runs finished). **No T15b result has been computed or looked at**, so the pre-stated decision rule still applies unchanged.
- To resume: rerun the same config for all 40 initialisations. The finished runs are deterministic and will be reproduced.
- Until then, whether SGD facilitates the parity in a transformer stays **open** (T15: +0.28 [-0.94, +0.70]).

## 2026-12-22: T15b resumed; T15c prediction (written before running)
- The user lifted the pause. T15b resumes on the Mac: the runner skips finished runs (55 intact), so the remaining 25 complete the same 40 pairs. This corrects two earlier notes (E8 process note, T15b pause note) that said a restart overwrites finished runs; it skips them. Results are unaffected. No T15b outcome has been viewed.
- **T15c (container):** the MLP (width 128, 512) under T15's settings: n 16, batch 64, Adam 3e-4 and SGD 0.003 with momentum 0.9, plus SGD 0.03 with momentum as a learning-rate check. Arms A, B, mixed, A_s8; initialisations 9100-9119. T15 differs from E4 in n, batch, momentum and learning rate, so this checks whether the MLP's facilitation survives those settings.
- **Prediction:** SGD F > 0 and S > 0 (CIs above 0) at both widths; Adam F < 0. **If SGD F is not > 0 at lr 0.003, T15/T15b say nothing about architecture**, because the MLP itself would not facilitate in that regime.

## 2026-12-22: T15b and T15c results; E9 and T16 set up
- **T15b (INVESTIGATIVE; Mac): inconclusive by the preset rule.** F = -0.041 [-0.518, +0.313], n = 40; the upper bound exceeds log 1.25. Seed-to-seed noise is large (SD 1.02; time alone and mixed correlate only +0.20).
  - Unplanned observation: the parity is unreached by 10,000 steps in 10/40 mixed runs vs 1/40 alone.
- **T15c (INVESTIGATIVE; container): prediction supported at lr 0.003.** MLP under T15's settings: SGD F = +0.292 [+0.185, +0.361] (w128) and +0.275 [+0.114, +0.308] (w512); S = x4.00 and x2.36; Adam F = -0.119 and -0.130, CIs below 0. T15's settings therefore do not themselves remove MLP facilitation. At lr 0.03, F is +0.223 [0.000, +0.288] and 0.000 [0.000, +0.288]: times of 300-400 steps on a 100-step grid are too coarse to tell.
- **E9 pre-registered** (`docs/04j_protocol_E9.md`): 160 fresh initialisations, split across both machines.
- **T16 (INVESTIGATIVE), prediction:** out_scale 8 slowed the transformer's parity learning at lr 0.003 (T15: x0.46). If the cause is too large an effective step, then at lr 0.001 out_scale 4 or 8 speeds it up (ratio > 1, CI excluding 1). **Kill:** both ratios <= 1 at lr 0.001. Parity alone; lr 0.003 with scale 1/2/4/8 and lr 0.001 with 1/4/8; initialisations 9300-9309.

## 2026-12-22: novelty check; T17 prediction (written before running)
- **Qiu, Kuang, Goel (ICML 2024, arXiv:2403.03375)**, previously read only as an abstract, is the closest prior work: two-layer MLP, Boolean features, **SGD** (momentum 0.5, batch 64), and a simpler spurious feature **slows** the core parity. That appears opposite to E4's SGD facilitation. Consequences: "an easy strategy slows a hard one" is not new, and our SGD claim needs a stated scope.
- **Singh et al. 2025 (arXiv:2503.05631)**: "strategy coopetition" in transformers; cooperation and competition between strategies is also not new as an idea. What we have not found in this short check is the optimiser deciding the sign. That is absence of evidence from a few searches, not a novelty claim.
- **T17 (INVESTIGATIVE; container):** E4's MLP (width 128, SGD 0.1, batch 32; and Adam 0.001) with cues of different speed: linear alpha 0.03/0.1/0.3/1.0, or a parity of 1 or 2 bits; cue reliability lambda 0.9 or 1.0. Initialisations 9400-9409. New option `lam`; unit test confirms the default data stream is unchanged.
- **Prediction:** under SGD, F > 0 only when the cue is about as slow as the parity (alpha 0.1), and F < 0 for fast cues (alpha 1.0 and the 1-bit cue), at both lambdas. Under Adam F <= 0 throughout. **Kill:** F > 0 under SGD for the fast cues at lambda 0.9 (then cue speed does not reconcile us with Qiu et al.).
- Known beforehand: pilot P9 showed the parity unlearned at alpha 0.3, lambda 1, so the lambda 1 fast-cue cells are weak tests; the lambda 0.9 cells carry the weight.

## 2026-12-22: T17 and T16 results; E10 pre-registered
- **T17 (INVESTIGATIVE; container, 480 runs): prediction largely supported.** SGD, F by cue (lambda 0.9 / 1.0): alpha 0.03 +0.13 / +0.21; 0.1 +0.54 / +0.60; 0.3 +0.65 / +0.08 (CI includes 0); 1.0 -0.36 / -0.78; two-bit -0.33 / -2.15 (never learned); one-bit -0.55 / -2.15 (never learned). Adam: no cell has a CI above 0; both alpha 0.03 cells include 0 and the other ten are below 0.
  - So facilitation and Qiu et al.'s slowing both occur in the same MLP under SGD; the cue decides which. This is a reconciliation in our set-up, not a replication of their experiment.
  - Partly wrong: I said F > 0 "only when the cue is about as slow as the parity". At lambda 0.9 facilitation also holds at alpha 0.3, where the cue alone is learned 8 times faster.
- **T16 (INVESTIGATIVE; Mac, 70 runs): prediction not supported.** At lr 0.001, out_scale 4 and 8 give x1.14 [0.79, 1.40] and x1.15 [0.68, 1.34]; CIs include 1. The stated kill (both <= 1) is not met either: inconclusive about step size. At lr 0.003, scale 8 gives x0.85 [0.36, 1.32], so T15's slow-down (x0.46) did not reproduce and may have been seed noise. What stands: no sign of the MLP's x2.4-4 speed-up (T15c) in the transformer.
- **E10 pre-registered** (`docs/04k_protocol_E10.md`).

## 2026-12-22: E9 and E10 results; T18 and E11 predictions (written before running)
- **E9 (CONFIRMATORY; 160 fresh initialisations; `runs/E9_output.txt`): FACILITATION.** F = +0.270 [+0.111, +0.431] = x1.31. By machine: Mac (120) +0.312 [+0.139, +0.442]; container (40) +0.147 [-0.095, +0.509]. The secondary hypothesis (parity more often unlearned in mixed) is not supported: 7 vs 4 of 160, p = 0.27, so T15b's 10 vs 1 was noise.
  - My T15b prediction (no facilitation) was wrong. With T15c (MLP x1.32-1.34 in the same settings), the SGD effect on this task has a similar size in both architectures. The earlier MLP/transformer difference therefore looks like a difference of **task** (parity + cue vs induction + lookup), not of architecture.
  - The transformer effect does not come with an output-scale speed-up (T15, T16), so the MLP's mechanism is not shown there.
- **E10 (CONFIRMATORY; container; 480 runs; `runs/E10_output.txt`): primary NOT CONFIRMED, 5/6 cells.** Slow cue under SGD helps: +0.68 [+0.55, +0.75] and +0.76 [+0.66, +0.84]. Fast cues harm in 3/4 cells; the miss is alpha 1.0 at lambda 0.9, -0.22 [-0.40, +0.11]. Secondary (Adam harms in all 6 cells): confirmed.
  - Diagnosis: the miss is in the predicted direction but not separated from 0; that baseline is also the slowest (9,900 steps), so the random fast cue may itself slow the "alone" arm and mask harm. T18m checks this for the slow cue only.
- **Correction:** the T17 entry cites pilot P9 for "parity unlearned at alpha 0.3". P9 had a frozen output layer, so it was weaker prior evidence than stated.
- **T18 (INVESTIGATIVE; Mac), baseline check:** in "alone" runs the cue block is random noise, which might slow the parity and fake a facilitation (the kind of flaw that sank E8). New arm: no cue at all (alpha 0), same initialisations as E9's Mac half. **T18m:** the same for the MLP (T17 settings, SGD and Adam, initialisations 9500-9519).
  - **Prediction:** log(T_nocue / T_mixed) stays above 0 under SGD in both (CI excluding 0). **Kill:** CI includes 0 or is negative in either; that architecture's "SGD help" is then withdrawn as help relative to having no cue.
- **E11 (CONFIRMATORY; Mac):** Adam 3e-4, MLP task in the transformer, 40 fresh initialisations 10200-10239 (T15 had 10: F = -0.96). **Prediction:** F < 0, CI upper bound < 0. **Fails** otherwise. No seeds will be added.

## 2026-12-22: T18m result (MLP baseline check)
- **T18m (INVESTIGATIVE; container, 120 runs): prediction supported.** log(T_nocue / T_mixed) under SGD +0.645 [+0.483, +0.770] = x1.91, the same as against the random cue (x1.95). A random slow cue does not slow the parity (ratio 1.00 for both optimisers). Adam competition also unchanged (-0.434 vs -0.435). The MLP facilitation is help relative to having no cue at all.

## 2026-12-22: T18 and E11 results (`runs/T18_E11_output.txt`)
- **T18 (INVESTIGATIVE; Mac, 120 runs): prediction supported, effect smaller.** SGD transformer, log(T_nocue / T_mixed) = +0.188 [+0.044, +0.296] = x1.21, against x1.37 with the random-cue baseline on the same initialisations. The random cue itself slows the parity by x1.13 [+0.105, +0.141], so part of E9's effect was baseline slowing. The help relative to no cue is real but modest. In the MLP the random cue costs nothing (T18m).
- **E11 (CONFIRMATORY; Mac, 80 runs): CONFIRMED.** Adam, F = -0.980 [-1.288, -0.821], n = 40: the cue slows the parity x2.7. A random-cue cost in the baseline, if present under Adam, would understate this.
- So on the MLP's task the optimiser flips the sign in both architectures: SGD helps, Adam harms.

## 2026-12-22: T19 set-up, looking for the rule for help vs harm (EXPLORATORY; written before running)
- **Goal:** predict from a run that learns *only the cue* (plus parity-alone runs) whether the cue will help or harm the parity in the mixed run, and by how much. MLP width 128, n 30, SGD 0.1; 8 cues x reliability 0.8/0.9/1.0 = 24 cells; initialisations 9600-9609.
- **Clock form:** the parity is learned when the integral of a relative rate q(t) reaches T_alone. Help iff the average of q over that time exceeds 1. Candidates for q:
  1. r: residual error left by the cue (explaining-away only; can only predict harm);
  2. r * g(rho): with g the E3 calibration and rho the growth of the output norm;
  3. r * sqrt(K / K_ref) and other powers of K, where K is the squared gradient of the network's parity component (`src/pardrive.py`), measured in the cue-only run against a random-label run;
  4. the ratio of learning times T_cue / T_alone, as a simple descriptive rule.
- **Expectation:** (1) fails wherever there is help; (2) wrongly predicts help for the one-bit cues, whose output weights sit on units dominated by the cue; (3) is my favourite. In a first look at single test runs (initialisation 1), K also rises for a two-bit cue that harms, so (3) may fail too.
- Selection happens on T19. Whatever wins is then pre-registered on different cells and settings.

## 2026-12-22: T19 result (EXPLORATORY; Mac, 640 runs; `runs/T19_output.txt`); E12 pre-registered
- Sign correct in cells with |F| > 0.1 (20 of 24), Spearman, median |error|: r only 0.45, +0.52, 0.59; **r g(rho) 0.90, +0.93, 0.17**; r sqrt(K) 0.85, +0.85, 0.39; r K^0.25 0.90, +0.90, 0.11; **r (K_hid K_out)^0.25 0.90, +0.90, 0.07**. The K exponents were compared after seeing the data.
- A purely descriptive rule, T_cue / T_alone > 0.108, also gets 18/20. The mechanistic rules have therefore not yet earned anything on the sign; they do predict size.
- My expectations: (1) right. (2) wrong for the one-bit cues, which r g(rho) gets right; it fails on the two-bit cue at 0.8 and a linear cue (alpha 0.6) at 0.9. (3) my favourite form, sqrt(K), was the worst of the K rules.
- Help is largest for intermediate cue speeds and shrinks again for very slow cues, which grow the output too late to matter.
- **E12 pre-registered** (`docs/04l_protocol_E12.md`): rules A, B, C on 24 new cells, a new cue type and a new network setting.

## 2026-12-22: E12 result: rule B supported, A and C not (CONFIRMATORY; Mac; 740 runs; `runs/E12_output.txt`)
- 21 decisive cells, 11 help and 10 harm (always guessing the majority: 0.52).

| rule | sign | Spearman | median abs. error | verdict |
|---|---|---|---|---|
| A: r g(rho) | 18/21 | +0.93 | 0.33 | not supported (error > 0.25) |
| **B: r (K_hid K_out)^(1/4)** | **20/21** | +0.91 | 0.24 | **supported** |
| C: T_cue / T_alone > 0.12 | 15/21 | +0.77 | - | not supported |
| r only | 10/21 | +0.52 | 1.07 | fails, as expected |

- **Margins:** B's error is just inside the 0.25 limit. Without the 4 cells where the parity is never learned (easy for B): B 16/17, A 14/17, C 11/17. B's one miss is a weak effect (linear alpha 0.8 at 0.85: +0.17 observed, -0.13 predicted).
- C looked as good as B on T19 (18/20) and failed on new cues: the crossover is not at a fixed cue speed. A single bit at scale 0.3 helps at reliability 0.85 although the cue takes only 6% of the parity's time.
- Speed with cue type held fixed (single bit, reliability 0.85): scale 0.1 +0.69, 0.3 +0.48, 1.0 -0.41. This removes the type/speed confound noted for E10.
- Held out in cues, setting and seeds; same code and author, so not an independent replication. MLP + SGD + three-bit parity only.
- **Exploratory ablation (`runs/E12_ablation_output.txt`):** K_out is unnecessary: r K_hid^(1/4) scores the same (20/21, error 0.24). Dropping r gives 11/21, dropping K_hid 10/21; both factors are needed. Raw output growth instead of K (r rho^(1/2)) gives 17/21. Exponents 0.2 and 0.33 give 17/21 and 19/21; there is no derivation of 1/4 yet.
- **Hypothesis:** the cue leaves less error to learn from (r down) but makes the hidden layer more responsive to the parity (K_hid up, through larger output weights). The balance of the two, accumulated over the parity's learning time, sets the sign.

## 2026-12-22 (23:20 UTC): where the 1/4 could come from; T20 prediction (written before running)
- **Argument (heuristic).** Near the start the parity signal grows because the two layers feed each other: d(hidden) = r A (output part), d(output) = r B (hidden part). The growth rate of such a pair is r sqrt(A B). K_hid and K_out are squared sensitivities, so sqrt(A B) corresponds to (K_hid K_out)^(1/4), which is rule B. This is a motivation after the fact, not a proof: A and B are not constant for a three-bit parity.
- **T20 (INVESTIGATIVE; container):** the argument says the 1/4 needs a *trainable* output layer. With it frozen only the hidden layer moves, at rate r sqrt(K_hid): the exponent doubles. K_hid scales as (output scale)^2, so learning speed should scale as s^(1/2) with a trainable and s^1 with a frozen output layer. Parity of 2 and 3 bits alone, no cue, scales 1-16, 12 initialisations 9700-9711.
- **Prediction:** slope 0.8-1.2 frozen, clearly lower when trainable (difference CI above 0) for both degrees. Known beforehand: E12's trainable calibration gives about 0.7 overall, rising with scale, so exactly 1/2 is not expected. **Kill:** the difference CI includes 0 in either degree.

## 2026-12-22 (23:30 UTC): T20 result; E13 pre-registered; T21 prediction
- **T20 (INVESTIGATIVE; container, 240 runs; `runs/T20_output.txt`): prediction largely supported.** Slope of learning speed against output scale:
  - three-bit: trainable 0.71 [0.68, 0.73], frozen **1.00 [0.97, 1.03]**; difference +0.29 [+0.24, +0.35];
  - two-bit: trainable 0.46 [0.46, 0.48], frozen 0.78 [0.75, 0.81] (just under the predicted 0.8-1.2; times of 50-200 steps on a 50-step grid are coarse); difference +0.31 [+0.29, +0.33].
  - Three-bit trainable slope rises from 0.44 (scale 1 to 2) to 0.88 (8 to 16). This fits the argument: at large scale the output layer hardly needs to move, so it behaves as if frozen. The 1/4 is thus a small-output approximation.
- **E13 pre-registered** (`docs/04m_protocol_E13.md`; container).
- **T21 (INVESTIGATIVE; Mac):** rule B unchanged in the two-layer transformer (E9 settings), cues linear 0.1/0.3 and one bit at 0.3/1.0, reliability 0.9/1.0. 40 initialisations for learning times, 8 for the cue-only measurements. **Prediction (low confidence):** sign right in at least 6 of 8 cells. **Kill:** at most half of the decisive cells right. The argument is for two layers, so the exponent has no justification there.
- **T21 process note (23:30 UTC):** the first launch filled the Mac's memory (the measurement used about 0.5 GB per worker). Stopped by process id before any run finished; relaunched with the measurement in chunks (unit test: identical values) and cue-only runs of 4,000 instead of 6,000 steps, enough for parity-alone times of about 2,000.
- **Literature, second pass (search plus the two closest papers):** LaBonte & Muthukumar 2026 (arXiv:2606.30444) prove for XOR + linear cue under SGD that the cue *suppresses* the harder feature. Treny Ortega 2026 (arXiv:2611.39920): the AdamW-vs-SGD+L2 difference in shortcut reliance changes sign with how the shortcut is spread over inputs. Li et al. 2026 (arXiv:2605.02658): GD vs SGD favour shortcut vs core subnetworks. None reports a cue that *speeds up* the harder feature, or a rule for the crossover. Still a search of abstracts and passages, not a proof of novelty.

## 2026-12-22 (23:45 UTC): T22 prediction, real images (written before running)
- **Set-up (`src/img_race.py`):** MNIST, 14x14, odd vs even digit (hard feature); cue = a 2x2 corner patch, normally empty, whose sign votes for the label. MLP width 128; SGD 0.05 and Adam 0.0005; patch strength 0.1/0.3/1/3; reliability 0.8/0.9/1.0; initialisations 15000-15009. "Learned" = 95% test accuracy with the patch removed, a threshold chosen from one parity-alone pilot run (about 3,000 steps; a linear rule gets about 90%).
- Rule B is applied unchanged. The digit label itself takes the place of the parity in the drive measurement.
- **Prediction (low confidence):** SGD: sign right in at least 80% of decisive cells, with at least one clearly helpful cell. Adam: no helpful cell. **Kill for SGD help on images:** no cell with a CI above 0; the help would then be limited to targets with a slow start such as parities. I think this is a real possibility: digits have no plateau for a larger output to shorten.

## 2026-12-23 (00:15 UTC): E13 result (CONFIRMATORY; container, 1,440 runs, 51 min; `runs/E13_output.txt`)
| group | decisive (help/harm) | rule B sign | Spearman | median abs. error | verdict |
|---|---|---|---|---|---|
| deg4 | 3 / 6 | 9/9 | +0.98 | 0.06 | **P2 supported** |
| deg2 | 7 / 2 | 9/9 | +0.95 | 0.07 | **P1 uninformative** by the preset rule (needs 3 cells each way); size criteria met |
| frozen3 | 0 / 9 | 9/9 | +0.83 | 0.17 | **P3 failed**: exponent 1/2 gives 0.36, worse than 1/4 |
| adam3 | 0 / 12 | 7/12 | +0.76 | 0.55, bias +0.44 | **P4 confirmed**: rule B predicts too much help |

- **P3 diagnosis:** the exponent argument held when *I* scaled the output (T20) but not when the *cue* changes the network. With the output frozen, the cue can raise K_hid only by reshaping the hidden layer (x2-3), and this does not speed the parity. So K_hid is a good measure only when its rise comes from output growth; "responsiveness" in general is too broad a name.
- **Not predicted:** the error term alone (q = r) gives the best size for frozen (0.10) and Adam (0.25; sign 12/12, though always harm). Adam never shows help in any of 12 cells.
- The rule "cue speed > 0.12" (C) also gets 9/9 in deg4 and deg2, but fails on size order in deg2 (-0.25).
- **E14 pre-registered** (`docs/04n_protocol_E14.md`): error-only rule for Adam and frozen output.

## 2026-12-23 (00:45 UTC): T22 result (images); T23 prediction (written before running)
- **T22 (INVESTIGATIVE; container, 640 runs, 20 min; `runs/T22_output.txt`): the stated kill for SGD help is met.** On odd-vs-even digits no cell shows help under SGD or Adam (0/24); all 24 are harmful.
  - **Rule B fails here for SGD**: sign 7/12, median error 0.65, always towards too much help. E.g. patch 0.1 at 0.8: observed -0.24, predicted +0.53.
  - Error-only (q = r): sign 24/24 (all harm), median error 0.26 for SGD and 0.15 for Adam, overstating the harm.
  - Limits: all patches are learned quickly (2-17% of the digit task's time).
- **Diagnosis (hypothesis):** rule B compares the cue-grown network with a network that has learned nothing. That is right for a parity, where the network sits on a plateau with small output weights. Digits are learned from step one and grow the output by themselves, so the cue's growth is redundant.
- **T23 (INVESTIGATIVE; container), a direct test:** two digits side by side, label = whether their odd/even signs agree. No single digit predicts it, so training starts with a plateau (accuracy near 50% for roughly 700 steps, output weights flat). Same patch cue, strengths 0.05-1, reliability 0.8/0.9/1.0, SGD 0.03 and Adam 0.0002, initialisations 15100-15109. Learning time = 70% accuracy with the patch removed (escape from the plateau); second threshold 75%. Both were chosen from alone runs.
  - **Prediction:** under SGD at least 3 of 12 cells show help (CI above 0), at weaker patches and lower reliability; under Adam none. Rule B's sign is right in at least 80% of decisive SGD cells.
  - **Kill:** no helpful SGD cell. The plateau explanation is then wrong, and help would be limited to synthetic parities.

## 2026-12-23 (01:05 UTC): E14 result (CONFIRMATORY; container, 960 runs, 26 min; `runs/E14_output.txt`)
- **Adam: SUPPORTED.** Error-only: Spearman +0.96, median error 0.11 (rule B 0.22). It overstates the harm (bias -0.11), increasingly so at high reliability: at 0.95 the observed effect is roughly half to two thirds of the predicted one.
- **Frozen output: NOT SUPPORTED** by the preset criteria. Error-only meets two of three (Spearman +0.96, median error 0.13), but rule B is as good (0.12), so the data do not single out error-only. It understates the harm for fast cues.
- **No helpful cell in either group (0 of 36; 30 decisive, all harm).** In these MLPs, help needs both SGD and a trainable output layer.
- **T23 process note:** the first launch had 0.80 instead of the logged 0.75 as second threshold; restarted within seconds, before any run finished.

## 2026-12-23 (01:40 UTC): T23 result; T24 prediction
- **T23 (INVESTIGATIVE; container, 640 runs, 35 min; `runs/T23_output.txt`): the stated kill is met.** No helpful cell under SGD (0/12; the weakest patch gives +0.02 to +0.05 with CIs touching 0) or Adam (0/12), at either threshold. A starting plateau is not enough for help. The explanation offered after T22 is wrong or incomplete.
- **Rule B was not tested here.** Its K came out near or below zero in most cells (clipped to 0), so its predictions are meaningless. Diagnosis: insufficient measurement sensitivity. The image version has no enumeration to cancel sampling noise as the parity version does, and the two halves are small.
- **Error-only fits the images well:** pairs under SGD Spearman +0.98, median error 0.04; under Adam +0.90, 0.18.
- **T24 (INVESTIGATIVE; container):** is the helpful channel present in the image tasks at all? Train alone, with no patch, output weights scaled x1/2/4/8 at the start; pairs and single digits; initialisations 15200-15209. **Prediction:** little or no speed-up (x8 gives less than x1.3), unlike the parity (x3.9). **If instead x8 speeds up the image tasks clearly,** the channel exists and the patch fails to use it.

## 2026-12-23 (01:50 UTC): T21 and T24 results; E15 pre-registered
- **T21 (INVESTIGATIVE; Mac, 576 runs, 125 min; `runs/T21_output.txt`): the rule does not carry over to the transformer.** Only 3 of 8 cells are decisive (sign 2/3), so the sign prediction (6 of 8) is not met and the kill (at most half) is not met either. The sizes are clearly wrong: median error 0.68, Spearman +0.10. Two cells are empty because the full-strength one-bit cue alone keeps the parity from being learned even when it is random noise.
  - Largest help seen so far: linear cue 0.1 at reliability 0.9, F = +0.98 [+0.72, +1.28] = x2.7. The rule predicted harm (-0.29). At reliability 1.0: 0.00 [-0.39, +0.28] (E9, 160 seeds: +0.27).
- **T24 (INVESTIGATIVE; container, 80 runs; `runs/T24_output.txt`): prediction wrong.** Output x8 speeds the image tasks a lot: pairs x4.03 [3.89, 4.12] to 70%, single digits x5.2 to 90% and x2.4 to 95%. The helpful channel exists on images; the patch cue does not use it enough.
- **E15 (CONFIRMATORY; Mac):** the x2.7 cell was picked as the best of 8, so it is probably inflated. Same configuration, 60 fresh initialisations 17000-17059, arms alone, mixed at 0.9, and no cue at all (alpha 0), 180 runs.
  - **Primary:** log(T_nocue / T_mixed), the fair baseline from T18: CI lower bound > 0 confirms help. **Fails** otherwise. No seeds will be added. **Expectation:** help confirmed, smaller than x2.7.
- **T24 follow-up (EXPLORATORY, `runs/T24_ruleA_output.txt`):** rule A (r times the calibrated speed-up from output growth, with calibration from T24) fits single digits well after the fact (most cells within about 0.1; patch 0.1 is off by 0.2) but predicts 0.05-0.55 too much for pairs.
- **T23b (container):** K on pairs was wrong for a systematic reason, not random noise: it had the same negative sign for every initialisation, from chance label imbalances in the one fixed sample. Fix: every quad of digits enters in all four odd/even combinations, which cancels single-digit effects exactly (unit test). The T23 cue-only runs under SGD are repeated with this measurement; training is identical. **Prediction before seeing rule B's numbers:** rule B still over-predicts help on pairs (bias > 0), as rule A does. **Counted as a success for rule B** only if the median error is <= 0.25 and no decisive cell has the wrong sign.

## 2026-12-23 (01:55 UTC): T23b result
- **T23b (INVESTIGATIVE; container, 160 runs; `runs/T23c_output.txt`):** with the corrected measurement rule B **meets the success bar set beforehand** on digit pairs under SGD: 8/8 decisive signs, median error 0.01 (70% threshold); 10/10 and 0.08 (75%, not named beforehand as the main one). My prediction that it would over-predict help was **wrong**. All 160 repeated runs trained identically to T23.
- **What this does not show:** all decisive cells are harmful, so the sign says little, and error-only fits about as well (0.04 and 0.11). It shows no conflict with rule B, not a distinct success for it. The bar should have required beating error-only.
- **Useful part:** the patch raises K_hid only x1.2-2.3 and *lowers* K_out (x0.5-0.9), although total output weight grows up to x5. The growth does not reach the units the pair task needs.
- **T22's single-digit K** used the same uncorrected sampling. Its rule B numbers (sign 7/12) should be treated as unreliable until remeasured; "no helpful cell" does not depend on K.

## 2026-12-23 (02:00 UTC): T25 prediction (written before running)
- **Question:** the patch grows the output weights a lot, uniform growth would speed the digit pairs (T24), yet the patch gives no help. Is its growth concentrated in units the pair task does not use?
- **T25 (INVESTIGATIVE; container; `analysis/t25_growth_pattern.py`):** first train on the cue alone (reliability 1) for 1,600 steps and keep only each unit's output size |a_j|. Then learn the hard task alone from the *original* initialisation with output weights that are (i) unchanged, (ii) of the cue-grown sizes with their original signs ("pattern"), (iii) scaled evenly to the same total norm ("even"), (iv) the pattern shuffled across units. Digit pairs with patch 0.1 (SGD 0.03, 70% accuracy) and three-bit parity with linear cue 0.15 (n 24, width 256, SGD 0.1, 90%); 12 initialisations each.
- **Prediction:** pairs: pattern gives at most half of even's log speed-up. Parity: pattern gives at least 75% of it. **Kill:** the pairs' pattern gives more than 75% of even's speed-up; concentration is then not the reason. Shuffled close to pattern would mean that unevenness itself matters; shuffled better than pattern would mean that *which* units grow matters.

## 2026-12-23 (02:10 UTC): T25 result; T26 prediction
- **T25: kill met, explanation falsified** (`runs/T25_output.txt`). Cue-grown output sizes speed the digit pairs x4.33 [3.91, 4.50], more than even growth of the same total (x3.66), and the parity x4.35. Growth is concentrated (142 -> 50 effective units) but that does no harm, and which units grow does not matter (shuffled is as good).
- **T26 (INVESTIGATIVE; container; `analysis/t26_after_cue.py`):** so what cancels the benefit on pairs? Train on the cue alone at reliability 1 for 400, 800 or 1,600 steps, then switch to the hard task with an uninformative cue. No error is explained away after the switch. Arms: (i) everything kept, (ii) output layer reset, (iii) hidden layer reset, (iv) never cue-trained. Learning time counts from the switch. Same tasks and settings as T25, 12 initialisations 18100-18111.
- **Prediction:** pairs and parity both learn faster after cue training than from scratch (arm i vs iv, CI above 0 at 1,600 steps), so the missing help in the race comes from lost error and from growth arriving late. **Kill:** pairs show no speed-up at 1,600 steps although parity does; the cue-trained hidden layer then cancels it (arm iii would show the speed-up).

## 2026-12-23 (02:15 UTC): T26 result
- **T26 (INVESTIGATIVE; container, 72 cells; `runs/T26_output.txt`): prediction met in form, but the premise behind it is mostly wrong for pairs.** After 1,600 cue steps the digit pairs are learned x1.25 [1.24, 1.29] faster than from scratch (CI above 1, so the kill is not met); the parity x3.86 [3.08, 4.13].
- The hidden layer built for the cue cancels most of the pairs' benefit: with it reset, x4.12 [3.82, 4.63]. For the parity it cancels little (x5.12 vs x3.86). The hidden layer alone (output reset) slows the pairs (x0.82 [0.80, 0.87]) and not the parity (x1.22 [1.00, 1.31]).
- So on pairs three things add up: lost error, growth that arrives late (x1.4 after 400 steps, x3.6 for the parity), and a hidden layer reshaped against the task.
- **Hypothesis (untested):** the patch input reaches every hidden unit and shifts which images switch it on; the parity's small bit inputs suffer less from this.

## 2026-12-23 (02:05 UTC): E15, first part: the primary comparison was not run (my config error)
- **What happened:** E15's "no cue" arm set the cue strength to 0, but the cue setting in the same grid overwrote it with 0.1. All 60 "no cue" runs are exact repeats of the alone arm (identical logs). Noticed because both comparisons gave identical numbers.
- **What can be read:** against the *alone* arm (cue present but uninformative), the help is x3.00 (F +1.10 [+0.96, +1.38], 60 fresh initialisations, 93% helped). That is not the registered primary, and it is larger than T21's x2.7, against my expectation.
- **Repair:** the real no-cue arm (cue strength 0) runs now on the same 60 initialisations (`configs/E15b_nocue.json`). Primary and criterion are unchanged, but the mixed and alone results are already known, so this is a disclosed deviation. The other runs are not repeated.
- **Prevention:** the runner now stops if two bundles disagree on a setting (tested). Check of all existing configs: see the next entry.
- (Times: some of tonight's entry times are estimates that run up to 20 minutes ahead of the clock; the order is right.)

## 2026-12-23 (02:08 UTC): E15 result with the correct no-cue arm
- **E15 (CONFIRMATORY, with the disclosed arm repair; Mac, 180 + 60 runs; `runs/E15_output.txt`): primary criterion met.** log(T_nocue / T_mixed) = +0.99 [+0.83, +1.25] = x2.69; 56 of 60 networks helped. Median steps: 800 with the cue, 2,500 without. Five no-cue runs hit the step limit, so the true effect is if anything a little larger.
- My expectation "smaller than x2.7" was not borne out: the effect did not shrink on fresh initialisations.
- **Odd and unexplained:** a cue that is right 90% of the time helps far more (x2.7) than one that is always right (x1.2-1.3 in E9/T18). Reliability was not compared within one experiment on equal seeds outside the small T21, so this is a hypothesis. Lost error is the natural candidate.
- **Config check:** the only other clash found was T18m; there the arm setting came last and won, and its 40 no-cue runs did have strength 0. T18m stands.

## 2026-12-23 (02:08 UTC): T27 prediction (written before running)
- **T27 (INVESTIGATIVE; container, 210 runs):** E15's transformer and cue at reliability 0.6, 0.7, 0.8, 0.9, 0.95 and 1.0, plus no cue, on the same 30 fresh initialisations (17100-17129).
- **Prediction:** help is largest between 0.8 and 0.95 and smaller at both ends. Primary: paired F(0.9) - F(1.0) has a CI above 0. **Kill:** that CI includes 0; "imperfect helps more than perfect" is then not established and came from comparing different experiments.

## 2026-12-23 (02:16 UTC): output-decay idea rejected; T28 prediction (written before running)
- **Observation (EXPLORATORY):** in the SGD transformer the output weights shrink while nothing is learned (0.59 -> 0.36 by step 1,000, 0.22 by 4,000); with the 0.9 cue they stay higher (0.43, 0.37).
- **Idea rejected on existing data:** "the cue helps by keeping the output alive". T16's runs started at x8 keep large outputs (4.7 -> 4.2) and are not faster, and the perfect cue grows the output most (1.0 by step 1,000) but helps less.
- **T28 (INVESTIGATIVE; Mac, 480 runs, 40 fresh initialisations 17200-17239):** is the help stored in the network, or does it need the cue to be present? Transformer, cue and optimiser as in E15.
  - **Stored:** learn the cue alone (0.9) for 400 or 1,200 steps, then the parity with an uninformative cue, or with the cue input silent (cue1200z). Control: 1,200 steps on random labels. Time counts from the switch.
  - **Which part:** the same with embeddings, first block, second block or read-out (final norm + output) reset at the switch.
  - **Loss only:** the network never sees the cue, but the cue's vote is added to its logit with weight 2.2 (= log 0.9/0.1). This leaves only the change in error.
- **Prediction:** the help is stored: cue1200 is faster than scratch (CI above 0) and faster than random labels. Loss-only slows the parity (CI below 0). Among the parts, block 0 or block 1 carries most of it, not the read-out.
- **Kill:** cue1200 and cue1200z both have CIs including or below 0. The help then needs the cue present during parity learning, and the next test must look at how the two are learned together.

## 2026-12-23 (02:19 UTC): why the rule missed the transformer; blind test on T27 (written before T27's results exist or were seen)
- **Observation (T21 data):** in a transformer that learns nothing (random labels), the responsiveness to the parity collapses: K_hid 5.1e-4 at the start, 4.2e-5 at step 200, 3.5e-6 at step 2,000. In the MLP it is roughly constant. With the 0.9 cue it stays 10-20 times higher (1.7e-4 vs 8.6e-6 at step 1,000).
- **Flaw in applying rule B:** it divides by one average baseline, dominated by step 0. That is only right if the baseline is constant.
- **Rule Bt (no new parameter):** the parity is learned when the accumulated drive, integral of r (K_hid K_out)^(1/4) in the cue-only run, reaches what the learns-nothing run accumulates by T_alone. For a constant baseline this *is* rule B.
- **EXPLORATORY, after the fact:** MLP results unchanged (E12 20/21, error 0.17 vs 0.16; four-bit 9/9, 0.11 vs 0.06). Transformer 3/3 signs, error 0.25 instead of 0.68; the x2.7 cell is predicted at +0.67 (observed +0.98; rule B -0.29). Clear miss: the perfect weak cue (predicted -1.56, observed 0.00). It repairs neither Adam nor single-digit images.
- **Blind test (T29 predicts T27):** cue-only and random-label runs at the six reliabilities, 8 initialisations; the no-cue time comes from T27. The code is frozen at this commit; T27's output will be opened only after the predictions are committed.
  - **Supported** iff, over the 6 cells: Spearman >= 0.8, median |error| <= 0.35, and lower error than rule B. **Expected failure:** the 1.0 cell, predicted far too low.
  - **Kill:** Spearman < 0.5 or error not below rule B's.
- **New working hypothesis (H21):** in the SGD transformer a network with nothing to learn becomes *unresponsive*, and a weak cue helps by preventing that. T28 tests a consequence: the help should be stored in the network, and random-label training should not give it.

## 2026-12-23 (03:50 UTC): T27, T29 and T28 results; T30 prediction
- **T27 (INVESTIGATIVE; container, 210 runs): prediction supported.** Help against no cue by reliability: 0.6 x1.87, 0.7 x2.44, **0.8 x2.58**, 0.9 x2.00, 0.95 x1.61, 1.0 x1.04 (CI includes no effect). Primary F(0.9) - F(1.0) = +0.68 [+0.45, +1.01]. An imperfect cue helps more than a perfect one.
- **T29 (blind test of rule Bt on T27; predictions committed in 19e71c5 before T27's results were opened): supported.** Spearman +0.94, median error 0.34 (limit 0.35, so only just), rule B 0.63. It predicted the hump and its peak at 0.8. The 1.0 cell is badly missed as announced (-1.77 vs +0.04). Rule B also gets the order right (+0.94) but the wrong sign at 0.9 and 0.95.
  - Limits: same cue and setting that suggested the rule, new reliabilities and seeds. It is not a test on a new task.
- **T28 (INVESTIGATIVE; Mac, 480 runs): stated kill met; "the help is stored" is wrong.** From the switch on, against scratch: after 1,200 cue steps x0.50 [0.41, 0.63], with the cue input silent x0.54, after 400 cue steps x0.41, after random labels x0.50. The cue is no better than random labels (x0.96 [0.82, 1.33]). Cue present throughout: x3.10 [2.43, 3.80].
  - Loss-only (the network never sees the cue): x0.45 [0.42, 0.50], harmful as predicted.
  - Resets: only block 0 matters, and resetting it *improves* matters (x0.87 instead of x0.50). The damage from earlier training sits in the first block.
- **H21 refined:** responsiveness is not stored; it falls once there is nothing to learn, and a continuing learnable signal keeps it up.
- **T30 (INVESTIGATIVE; Mac, 240 runs, fresh initialisations 17300-17339):** each step adds a second batch from another task on the same output. The parity batches are identical in all arms and carry no cue. Second batch: the cue task (label = the cue's vote, independent of the parity; reliability 0.8 or 1.0), random labels, or more parity data. Reference: the usual mixed cue at 0.8.
  - **Prediction:** the unrelated cue task speeds up the parity against alone and against random labels (both CIs above 0) at 0.8. Random labels do not help.
  - **Kill:** aux-cue0.8 vs alone has a CI including or below 0. Keeping the network busy is then not enough and the cue's agreement with the label matters.
- **T30m (INVESTIGATIVE; container, 240 runs):** the same six arms in the three-bit MLP (E13 settings; SGD 0.1, Adam 0.001; initialisations 17400-17419). **Prediction:** under SGD the unrelated cue task speeds up the parity (CI above 0), because it grows the output without removing error. Under Adam no arm with an unrelated task helps.

## 2026-12-23 (03:53 UTC): T30m result (MLP; written before T30's transformer results were opened)
- **T30m (container, 240 runs, 2 min; `runs/T30m_output.txt`): prediction supported.** SGD: the unrelated cue task speeds up the parity x1.28 [1.16, 1.42] at reliability 0.8 and x1.70 [1.57, 1.92] at 1.0; random labels slow it (x0.89 [0.79, 0.94]). Adam: x0.81 and x1.00 [0.94, 1.07]; random labels x0.75. No unrelated task helps under Adam.
- **Reference:** more parity data gives x1.93 (SGD) and x1.36 (Adam). The unrelated task costs a second batch, so per example it is not a bargain: it recovers part of what extra real data would give.
- **Consequence:** without explaining-away the perfect cue is the better helper (1.0 > 0.8), the reverse of the mixed design in the transformer (0.8 > 1.0). This is what two separate channels, keeping the network responsive (good) and removing error (bad), would give.
- **Added expectation for T30:** in the transformer too, aux-cue1.0 helps, unlike the perfect mixed cue (x1.04).

## 2026-12-23 (04:10 UTC): literature check on the "keeps the network responsive" idea (before T30 is opened)
- **Kim et al. 2024, "Task Diversity Shortens the ICL Plateau" (arXiv 2410.05448):** training on several in-context tasks at once shortens each one's plateau, sparse parity included. **So "adding another task shortens a plateau" is already known.** Their explanation is structure shared between the tasks, supported by checkpoints: a model trained on task A until it escapes learns task B faster.
  - Different here: the added task shares no structure with the parity by design, the head start does *not* carry over (T28), and the MLP effect is specific to SGD (T30m). I read selected passages, not the whole paper; their optimiser is not checked.
- **Cornacchia, Hazla, Nachum, Yehudayoff 2021 (arXiv 2111.02154):** under pure label noise SGD makes ReLU networks "wither": weights vanish or units stop firing. **So the collapse without a learnable signal is known for ReLU networks**, with theory. Our transformer observation fits. The link to how fast a hard feature is learned, and a cue preventing it, was not in the passages read.
- **Maennel et al. 2020 (arXiv 2006.10455):** random-label pre-training can *speed up* later training on images. Opposite sign to T28, so our slowdown is not general.
- **Loss of plasticity** (Dohare et al. 2024; Lyle et al. 2024) is the wider field.
- **Effect on our novelty claim:** narrower. Still not found: the separation into two opposing channels, the hump over reliability, and a rule that predicts it from cue-only runs.

## 2026-12-23 (04:17 UTC): T30 result; E16 and T31 set up
- **T30 (INVESTIGATIVE; Mac, 240 runs; `runs/T30_output.txt`): prediction supported, larger than expected.** An unrelated easy task on the same output speeds up the transformer's parity x3.71 [3.00, 4.81] (cue reliability 0.8) and x4.37 [3.49, 5.87] (1.0). Twice the parity data: x1.67 [1.60, 1.86]. Random labels: x0.47 [0.44, 0.49]. The usual mixed cue at 0.8: x3.63.
  - The perfect cue helps when it is a separate task (x4.4) and not when it is mixed in (x1.04, T27). So lost error is what spoils the perfect cue.
- **E16 (CONFIRMATORY, `docs/04o_protocol_E16.md`; Mac):** equal data per step and a second, new helper task.
- **T31 (INVESTIGATIVE; container, 168 runs, initialisations 17600-17611):** alone vs half-cue at SGD lr 0.001, 0.003, 0.01, 0.02, 0.04 and Adam 0.0003, 0.001. **Prediction:** half-cue at its best SGD lr still beats alone at *its* best (ratio of best medians above 1.5). Under Adam it does not help. **Kill for practical use:** the best tuned SGD "alone" is as fast as the best half-cue.

## 2026-12-23 (04:49 UTC): E16 result; T32 prediction
- **E16 (CONFIRMATORY; Mac, 240 runs, 28 min; `runs/E16_output.txt`): CONFIRMED.** At equal data per step, against alone: half-cue x2.58 [2.16, 3.25], 85% of 60 networks helped; half-bit, the new helper, x1.24 [1.09, 1.51], 70% helped; half-random x0.29 [0.27, 0.30], none helped. Both primary cells pass and the control behaves.
  - The size depends strongly on the helper, and 15-30% of networks are not helped. Why the bit task helps less is open: it uses the same kind of input as the parity, so the two may compete.
  - One learning rate; T31 (running) decides whether this survives tuning.
- **T32 (INVESTIGATIVE; Mac, 120 runs, initialisations 17700-17719):** the same equal-data arms on harder tasks: three bits out of 24, and four bits out of 12; limit 20,000 steps. **Prediction:** half-cue helps on both (CI above 0), more than in E16. **Kill:** either CI includes 0. If the plain run hits the limit in most networks the size is a lower bound.

## 2026-12-23 (05:19 UTC): T31 result
- **T31 (INVESTIGATIVE; container, 168 runs, 57 min; `runs/T31_output.txt`): prediction supported.** Median steps, best learning rate against best: SGD alone 1,500 (lr 0.003), half-cue 650 (lr 0.003), ratio 2.31. Half-cue is faster at all five SGD rates (x1.9-5.0, every CI above 1). Not a tuning artefact on this grid (momentum fixed at 0.9; 12 initialisations per cell).
- **Adam:** alone 300 steps at both rates; half-cue x0.77 [0.61, 1.00] and x0.29 [0.06, 0.48]. No help.
- **What this means:** plain Adam beats SGD with the helper (300 vs 650). The helper is **not** a useful training trick here. It is evidence about why SGD is slow: it gets stuck unresponsive, and Adam's normalised steps do not.

## 2026-12-23 (05:34 UTC): T32 result; T33 prediction
- **T32 (INVESTIGATIVE; Mac, 120 runs, 39 min; `runs/T32_output.txt`): kill met; the helper is not general.** Equal data, against alone:
  - Three bits of 24: half-cue x5.42 [3.13, 7.32], half-bit x2.19 [1.49, 3.63]. Larger than in E16, as predicted.
  - Four bits of 12: half-cue x0.78 [0.57, 1.06], 11 of 20 never learn within 20,000 steps (alone: 5 of 20). half-bit x1.74 [1.09, 2.64], 3 of 20 never learn.
  - Which helper is better flips between the tasks. The responsiveness story alone does not predict that.
- **T33 (INVESTIGATIVE; container, 84 runs, initialisations 17800-17811):** is the cue helper too strong on four bits? Share of the loss 0.5, 0.25, 0.1 at reliability 1.0; reliability 0.8 (share 0.5, 0.25) and 0.65 (0.5). **Prediction:** at least one weaker version helps (CI above 0) and all beat the 1.0/0.5 version in median. **Kill:** no version has a CI above 0; strength is then not the reason.

## 2026-12-23 (06:50 UTC): T33 result; T34a diagnosis; T34 prediction
- **T33 (INVESTIGATIVE; container, 84 runs, 69 min; `runs/T33_output.txt`): prediction supported.** Four bits of 12, against alone (6 of 12 never learn within 20,000 steps, so sizes are lower bounds): reliability 1.0 at loss share 0.5 x1.25 [1.00, 3.9], 3 of 12 never learn; share 0.25 x2.20 [1.16, 7.0]; share 0.1 x6.12 [4.0, 7.2]. Reliability 0.8: share 0.5 x5.34, share 0.25 x5.83 (all learn). Reliability 0.65: x3.21. Every weaker version beats the strong one in median.
  - So the helper was too strong, and the T32 failure is a dose effect. The dose was chosen after seeing T32 and on 12 initialisations: a confirmation on fresh ones is needed.
- **T34a (EXPLORATORY; container, 18 runs; `analysis/t34_diagnose.py`, `runs/T34a_output.txt`): what goes unresponsive?** With random labels or the parity alone, the fall happens almost at once: the hidden channel K_hid drops about 20-fold in the first 100 steps. In the same steps:
  - the spread of the output over inputs falls about 3-4 fold, while the output weight's length falls only 11%: the network unlearns its random initial function;
  - the state at the read-out grows (3.35 to 4.7) only in the part that is the same for all inputs; the final normalisation then shrinks the part that differs.
  - Unit activity, attention output and weight lengths barely move, so dead units and shrinking weights are not the cause. With the helper neither change occurs.
- **T34 (INVESTIGATIVE; Mac, 200 runs, three bits of 16, initialisations 18100-18139) and T34b (container, 100 runs, four bits of 12, 18200-18219):** remove each cause without a helper. *center*: subtract the frozen initial output, so there is nothing to unlearn. *meanfix*: keep the batch mean of the read-out state at its initial value. Both leave the parity data unchanged; both, and the helper, are included.
  - **Prediction:** center speeds up the parity against alone (CI above 0) on both tasks, and both together at least as much as center alone in median. In T34a's measurement, K_hid at step 500 is at least 5 times that of alone under *both*.
  - **Kill:** neither center nor both has a CI above 0. The unlearning of the initial function is then a symptom and not the cause.

## 2026-12-23 (07:05 UTC): T34 result; literature; E17 set up
- **T34 (INVESTIGATIVE; Mac, 200 runs, 12 min; `runs/T34_output.txt`): prediction supported.** Against alone, no helper: center x1.68 [1.43, 2.01]; meanfix x3.00 [2.72, 3.56], 40 of 40 networks; both x3.37 [3.00, 4.14], 40 of 40. Helper: x3.17 [2.01, 3.46]. The drift of the common part matters more than the unlearning of the initial function, which I had ranked first.
- **T34a measurement (`runs/T34a_repairs_output.txt`):** K_hid at step 500: alone 8.3e-5, center 1.8e-3, meanfix 34, both 40. Expectation (at least 5 times under both) met. At step 500 meanfix has already begun to learn, so step 100 is the fairer comparison: 1.8e-4, 4.5e-4, 1.3e-3, 2.3e-3.
- **Likely reason for the drift (hypothesis, not tested):** the gradient on a state just before a normalisation is at right angles to it, so every noisy step lengthens it. Known for normalised weights.
- **Literature:** Kim et al. 2024 train with Adam (lr 1e-4), where our helper does nothing, so their effect and ours probably differ. Gopalani & Hu 2025 (arXiv 2506.13688, abstract read) report that hidden states of different tokens become nearly parallel during plateaus: close to our drift, which narrows novelty again. Not seen there from the abstract: the helper, and removing the drift directly. The full paper must be read.
- **E17 (CONFIRMATORY, `docs/04p_protocol_E17.md`; Mac, 360 runs):** does the helper work through this drift?

## 2026-12-23 (07:40 UTC): T35 prediction (a plateau task not built here)
- **Paper read in more detail:** Gopalani & Hu 2025 report, in small transformers and in Pythia and OLMo, states becoming parallel and the residual length growing early in training, and leave open why. They also see it with SGD (lr 0.1). Kim et al.: Adam, lr 1e-4 (confirmed in the text).
- **Rebuild:** `src/mws_race.py`, their moving-window-sum task and network, from the paper's text, not their code. One pilot network, Adam 1e-4, no fix: same pattern as published (similarity up to 0.96, jump near step 260). The common part of the final state grows from 2 to 37 while the spread around it goes from 12 to 26. No run with the fix has been looked at.
- **T35 (INVESTIGATIVE):** hold the common part (one vector, mean over batch and positions) at its initial value. Adam 1e-4 and SGD 0.1, 12 initialisations each (18400-18411), with and without the fix. T = first evaluation with accuracy of at least 0.9 on y_2..y_16.
  - **Prediction:** with SGD the fix shortens the plateau (CI above 0). With Adam the effect is smaller than with SGD, in median F. The similarity peak falls with the fix under both.
  - **Kill:** SGD's CI includes 0. The drift is then not a general cause of plateaus, only of ours.
- **Addition (07:48 UTC, before any run with the fix):** an SGD pilot without the fix did not learn within 2,500 steps (accuracy 0.10), so the limit is set to 4,000 and SGD sizes may be bounds. In that pilot the input-specific spread grew as well (12 to about 215), not only the common part (2 to 235), so the fix may not be enough here. The prediction is unchanged.

## 2026-12-23 (07:56 UTC): E17 result; T36 prediction
- **E17 (CONFIRMATORY; Mac, 360 runs, 49 min; `runs/E17_output.txt`): CONFIRMED, P1, P2 and P3.** 60 fresh initialisations.
  - P1: holding the common part fixed, no helper: x3.12 [2.86, 3.49], 60 of 60 networks faster.
  - P2: the helper gives x2.43 [2.05, 3.25] in the plain network and x0.68 [0.55, 0.91] in the repaired one. Difference of the gains +1.38 [1.12, 1.66]; ratio of the gains -0.43 (limit 0.5).
  - P3: under random labels the fix gives x4.23 [3.74, 4.76], a lower bound (28 of 60 never learn without it, none with it). Random labels still cost x0.40 in the repaired network.
  - **Reading:** the helper speeds SGD up by stopping the drift. In a repaired network it only costs parity data. The protocol had no repaired arm with half the data, so "only costs data" is not yet shown (T36 adds it).
- **T36 (INVESTIGATIVE; container, 160 runs, initialisations 18500-18519):** *scalefix* lets the common part drift but gives the final normalisation a constant divisor. **Prediction:** scalefix speeds up the parity against alone (CI above 0), and the helper then gains at most half of what it gains in the plain network. fix-helper is not faster than fix-half-data by more than x1.25 in median. **Kill:** scalefix's CI includes 0; the drift then hurts by another route than the divisor.

## 2026-12-23 (08:13 UTC): T34b result; T37 prediction
- **T34b (INVESTIGATIVE; container, 100 runs, 64 min; `runs/T34b_output.txt`): prediction supported, larger than on three bits.** Four bits of 12, against alone (4 of 20 never learn, so lower bounds): center x3.04 [2.18, 4.44]; meanfix x5.13 [4.26, 7.46]; both x7.32 [3.97, 9.58]. The gentler helper from T33 (reliability 0.8, share 0.25) gives x4.46 [2.27, 5.87] on fresh initialisations. All 20 networks learn in every arm but alone; meanfix, both and the helper speed up 20 of 20.
- **T37 (INVESTIGATIVE; Mac, 240 runs, initialisations 18600-18619):** the repairs under Adam (lr 0.0003 and 0.001), both tasks. **Prediction:** the median F of meanfix is below half of SGD's (1.10 on three bits, 1.63 on four) in every cell, since Adam rescales small gradients. **Kill of the reading "the drift is an SGD problem":** any cell with F at or above SGD's.

## 2026-12-23 (08:41 UTC): T36 and T35 results; T38 prediction
- **T36 (INVESTIGATIVE; container, 160 runs, 37 min; `runs/T36_output.txt`): all three predictions supported.** scalefix (the common part may drift, the divisor is constant): x2.92 [2.48, 4.10], 20 of 20 faster, like the fix (x3.05). The helper gains x3.37 in the plain network and x1.10 [0.97, 1.17] under scalefix. At equal parity data: scalefix-helper vs scalefix-half-data x1.00 [0.92, 1.22]; fix-helper vs fix-half-data x1.11 [0.84, 1.27].
  - **Reading:** the helper's whole measured effect here goes through the growing divisor of the final normalisation. E17's x0.68 for the helper under the fix was not reproduced against the full-data fix (x0.85 from the medians); it is the cost of halving the parity data plus noise.
- **T35 (INVESTIGATIVE; Mac, 48 runs, 41 min; `runs/T35_output.txt`): KILL MET.** Moving-window-sum task. SGD 0.1: fix x0.52 [0.28, 1.20], 7 of 12 never learn (alone 2 of 12). Adam 1e-4: fix x1.29 [1.20, 1.38], 12 of 12 faster, similarity peak 0.96 to 0.53. The predicted order (SGD more than Adam) was wrong.
  - I looked at Adam's and SGD's partial results twice while it ran; the size of the run was fixed beforehand and not changed.
  - **Diagnosis (four pairs inspected):** the fix worked on what it targets (common part stays at 2), but under SGD 0.1 the input-specific part grew instead, from 12 to several hundred, at times 1,000-2,000. The total length, and so the divisor, still grew. Intervention too narrow, by this reading.
- **H22 (new):** what stalls learning is the growth of the divisor of the final normalisation, whichever part of the state causes it. The common part is only the usual route in our task.
- **T38 (INVESTIGATIVE; Mac, 108 runs, initialisations 18700-18711):** the moving-window-sum task with *scale* (constant divisor), *fix* and alone; Adam 1e-4, SGD 0.1 and SGD 0.03, limit 4,000 steps. **Prediction:** with scale, SGD 0.1 learns faster than alone (CI above 0). **Secondary:** also at SGD 0.03, and Adam. **Kill for H22 outside our task:** SGD 0.1's CI includes 0. **Risk known now:** a growing length also steadies a too-large learning rate, so a constant divisor may diverge at 0.1; 0.03 is there to tell that apart.
- T37 runs in the container instead of on the Mac.

## 2026-12-23 (09:03 UTC): where the drift comes from (exploratory, one network)
- Random labels, initialisation 18000. The gradient at the final state is at right angles to the state (cosine 0.0000), as it must be before a normalisation. So steps cannot shorten the state on average, only lengthen it.
- If the steps of the mean state were pure noise with momentum 0.9, its squared length should be start + 19 x the summed squared steps, where 19 = (1+0.9)/(1-0.9). Without any fit: step 25: 10.8 (seen 10.1); 50: 11.7 (12.0); 100: 15.6 (16.9); 250: 17.5 (19.9); 500: 20.4 (24.5). Noise accounts for most of the growth, and less of it later on.
- The factor 19 was put in after I saw that the plain sum was far too small, and this is one network: a hypothesis. **It predicts:** larger batches (less noise) slow the drift.

## 2026-12-23 (10:31 UTC): T37 and T38 results; T39 and E18 set up
- **T38 (INVESTIGATIVE; Mac, 108 runs, 107 min; `runs/T38_output.txt`): KILL MET.** Moving-window-sum task, against alone, 12 initialisations each:
  - *scale* (constant divisor): Adam x1.57 [1.49, 1.68], 12 of 12. SGD 0.03 x0.34, SGD 0.1 x0.50; none faster.
  - *fix* (common part held): Adam x1.30 [1.25, 1.51], again as in T35; SGD 0.03 x1.43 [1.35, 1.51], 12 of 12; SGD 0.1 x1.25 [0.37, 3.10], undecided.
  - **Diagnosis:** divergence, the risk written down beforehand. 23 of the 24 constant-divisor SGD networks end in NaN, none in any other arm. In the four inspected, the loss first falls faster than in alone. A growing length therefore does two things: it slows learning, and it limits steps that are too large. H22 as stated ("the divisor's growth is what stalls learning") is not shown outside our task under SGD; the common-part version does hold there at the calmer rate, which was a secondary cell.
- **T37 (INVESTIGATIVE; container, 240 runs, 99 min; `runs/T37_output.txt`): prediction met, barely.** meanfix under Adam: three bits +0.54 at 0.0003 (limit 0.55) and -0.06 at 0.001; four bits +0.49 and -1.73 (limit 0.815). At 0.001 on four bits meanfix alone does harm (x0.18, 8 of 20 never learn).
  - **Not expected:** both repairs together help Adam at 0.0003: x1.68 [1.51, 1.90] on three bits, x2.58 [2.01, 3.29] on four, 20 of 20 each. Best against best, four bits: 912 vs 400 steps. "The drift is an SGD problem" is too simple.
- **T39 (INVESTIGATIVE; Mac, 72 runs, initialisations 18800-18811):** T38's SGD arms with gradient clipping at length 1 in every arm. **Prediction:** at 0.03, scale is faster than alone (CI above 0) and at most 2 of 12 diverge; fix is faster than alone too. **Kill:** scale's CI at 0.03 includes 0 without divergence being the reason. This is the last attempt to rescue scale on this task.
- **E18 (CONFIRMATORY, `docs/04q_protocol_E18.md`; container, 320 runs):** both repairs against plain Adam, each at its best rate, on fresh networks.

## 2026-12-23 (12:40 UTC): T39 result; E18 split over two machines; T40 and T41 predictions
- **T39 (INVESTIGATIVE; Mac, 72 runs, 61 min; `runs/T39_output.txt`): KILL MET for scale.** Moving-window-sum task, every arm clipped at length 1, 12 initialisations. *scale* at 0.03: x1.18, F +0.17 [-0.03, +0.25], no network failed to learn, so divergence is not the excuse. At 0.1, not a primary cell: x1.83, F +0.60 [+0.27, +0.76]. *fix* at 0.03: x1.27, F +0.24 [+0.18, +0.34], 12 of 12, as predicted; at 0.1 x1.26 [+0.10, +0.35].
  - **Reading:** clipping removes the blow-ups, so these came from steps that were too large. On this task the gain from either repair is small (x1.2-1.8), far below our parity task (x3). As announced, I stop trying to rescue scale here.
- **E18:** the container run hit a two-hour limit on background jobs after 123 of 320 runs; I had underestimated its time. No result was looked at. Initialisations 18900-18913 stay from the container; 18914-18939 run on the Mac (`configs/E18_mac_part.json`), so the whole test set comes from one machine. Protocol unchanged; the analysis script changed only in how it reads the files.
- **T40 (INVESTIGATIVE; container, `analysis/t40_noise.py`, initialisations 19000-19011):** random labels, batches of 16 to 1024, 500 steps, initial output subtracted, so only step noise can move the network at first. **Prediction:** growth of the common part's squared length falls in proportion to batch size: log-log slope between -1.3 and -0.7. **Kill for "noise causes the drift":** the CI's upper end above -0.5. The plain network, which must also unlearn its initial output, is reported next to it, without a prediction.
- **T41 (INVESTIGATIVE; container, 120 runs, initialisations 19100-19119):** three-bit parity, alone and meanfix, batches of 32, 128 and 512, same learning rate. **Prediction:** the repair's gain is smaller at 512 than at 32: F(32) - F(512) has a CI above 0. **Kill:** the CI includes 0 or lies below. A cap to watch: alone runs that never learn within 10,000 steps make F(32) too small, which works against the prediction.

## 2026-12-23 (13:12 UTC): T40 result
- **T40 (INVESTIGATIVE; container, 96 short runs, 32 min; `runs/T40_output.txt`): PREDICTION MISSED, kill not met.** With only step noise at work (initial output subtracted, random labels), the common part's squared length grows by 25.5, 13.6, 6.3 and 2.2 at batches of 16, 64, 256 and 1024. Log-log slope -0.58 [-0.59, -0.57]: outside the predicted -1.3 to -0.7, and only just past the kill line (-0.5).
  - **What stands:** noise matters: 64 times more data per step cuts the growth about 12-fold. **What does not:** strict proportionality.
  - **Possible cause (after the fact):** behind a normalisation the gradient shrinks as the state grows, so growth brakes itself, and the fourth power of the length should then grow in proportion to noise. That gives slope -0.76: better, still not -1. Not tested.
  - The plain network (must also unlearn its initial output): slope -0.37, and 6.4 growth left at 1024. So part of the drift there is not noise.
  - **Limit:** all networks saw the same stream of batches; the CI covers initialisations only and is too narrow.

## 2026-12-23 (13:31 UTC): E18 CONFIRMED; T42 and T43 predictions
- **E18 (CONFIRMATORY; 320 runs, 112 used from the container and 208 from the Mac; `runs/E18_output.txt`): CONFIRMED.** Four bits, Adam, each arm at the rate chosen on separate networks: median 1212 vs 588 steps, x2.59, F +0.95 [+0.57, +1.08], 19 of 20 faster. Secondary: no network failed to learn in either arm at its chosen rate.
  - **As the protocol requires me to state:** the repaired arm's chosen rate, 0.0001, is the lowest on the grid; a lower one might be better still. Plain Adam's (0.0003) is inside the grid.
  - The choice set comes from two machines, the test set from one.
- **T42 (INVESTIGATIVE; Mac, 240 runs, E18's 20 test networks again): is this just a known trick?** Rivals: output layer started at (nearly) zero, a 500-step warm-up, and each repair alone, at 0.0001, 0.0003 and 0.001, compared with both repairs at best rates picked on the same networks. **Prediction:** both repairs beat every rival (each CI above 0). **Kill:** the CI for zero-out or warm-up includes 0 or lies below; then the practical gain is nothing beyond a known trick. I expect zero-out to come closest, since it also starts the output at zero.
- **T43 (INVESTIGATIVE; Mac, 300 runs, initialisations 19200-19219): do the repairs speed up induction** (copying from context, 32-way, two layers)? Adam at three rates, SGD (warm-up, clipping) at two; alone, meanfix, both. **Prediction:** both repairs are faster under Adam, best rate against best rate (CI above 0). **Kill:** the CI includes 0 or lies below. **Risk known now:** induction may wait on attention, which these repairs do not touch (T5-T10 found the output side irrelevant for it), so failure would limit the finding to tasks held up at the read-out.

## 2026-12-23 (13:52 UTC): T43 result
- **T43 (INVESTIGATIVE; Mac, 300 runs, 15 min; `runs/T43_output.txt`): prediction met, small effect.** Induction, Adam, best against best (0.003 for both arms, the top of the grid): both repairs x1.17, F +0.15 [+0.15, +0.22], 19 of 20 faster. The same size at all three rates (x1.14 to x1.18). SGD: x1.05 to x1.06.
  - meanfix alone gives the same (x1.15 to x1.18), so here the initial output plays no part.
  - **Reading:** the drift costs a little on induction, but something else sets the pace, as T5-T10 suggested. x1.17 is far from the parity's x2.6 to x3.

## 2026-12-23 (14:15 UTC): T41 result; T44 prediction
- **T41 (INVESTIGATIVE; container, 120 runs, 55 min; `runs/T41_output.txt`): PREDICTION MET.** Three-bit parity, SGD 0.003. The repair (meanfix) gains x5.17 at batch 32, x1.91 at 128 and x1.31 at 512; F(32) - F(512) = +1.24 [+1.00, +1.59]. At batch 32, 3 of 20 plain networks never learn (so x5.17 is a lower estimate); repaired, all do.
  - **Reading:** what the plain network loses at small batches is mostly the drift. Median steps, batch 32 to 512: plain 3800 to 700, repaired 750 to 475.
- **T44 (INVESTIGATIVE; container, 72 short runs, initialisations 19300-19311, each with its own data stream):** a random walk driven by step noise depends on learning rate and batch size only through rate squared over batch. **Prediction, nothing fitted:** (16, 0.0015), (256, 0.006) and (1024, 0.012) give the same growth as (64, 0.003): every ratio within 0.8 to 1.25. The contrasts (64 at 0.0015 and at 0.006) fall outside. **Kill:** any matched ratio's median outside 0.67 to 1.5.

## 2026-12-23 (14:40 UTC): T42 kill met; T44 prediction met; T45 prediction
- **T42 (INVESTIGATIVE; Mac, 240 runs, 28 min; `runs/T42_output.txt`): KILL MET.** Four bits, Adam, best against best. Both repairs against an output layer started at (nearly) zero: x0.93, F -0.07 [-0.45, +0.90], undecided, 10 of 20 each way. Against the "center" repair alone: x0.94, also undecided. They do beat plain Adam (x2.34), warm-up (x2.88) and meanfix alone (x1.25).
  - **What this means for E18:** its result stands, but the practical part is not new. Starting the output layer at zero is a known, simpler trick that does as well. Under Adam most of the gain comes from not having to unlearn a random initial output.
  - With 20 networks and such wide intervals, a difference of up to x2 either way is not excluded.
- **T44 (INVESTIGATIVE; container, 72 short runs; `runs/T44_output.txt`): PREDICTION MET, nothing fitted.** Growth relative to (batch 64, rate 0.003): (16, 0.0015) 1.09 [1.03, 1.14]; (256, 0.006) 0.95 [0.93, 1.00]; (1024, 0.012) 0.91 [0.85, 1.02]. Contrasts: 0.47 and 1.68. So the drift depends on rate squared over batch, as a random walk driven by step noise does. A small trend (1.09 to 0.91) is left over. Every network had its own data stream, which T40 lacked.
- **T45 (INVESTIGATIVE; Mac, 200 runs, initialisations 19400-19419): does zero-out also match the repair under SGD?** Three bits, SGD 0.003, batches of 32 and 64; alone, zero-out, center, meanfix, zero-out with meanfix. **Prediction:** meanfix is faster than zero-out at both batch sizes (CI above 0), because zero-out delays the drift but does not stop it. **Kill:** at either size the CI includes 0 or lies below. Then the main repair, too, has a simpler known equivalent, and only the explanation is left.

## 2026-12-23 (15:05 UTC): T45 prediction met; E19 set up
- **T45 (INVESTIGATIVE; Mac, 200 runs, 17 min; `runs/T45_output.txt`): PREDICTION MET.** Three bits, SGD. meanfix against zero-out: x2.42, F +0.88 [+0.68, +0.94] at batch 32; x2.56, +0.94 [+0.74, +1.10] at 64; 20 of 20 both times. Against alone: meanfix x5.17 and x3.16; zero-out x2.11 and x1.20 (undecided at 64); center x2.29 and x1.67.
  - **Not expected:** meanfix added to a zero output start does little (x1.16, x1.08) and is worse than meanfix by itself. Possible reason, untested: a zero output layer passes almost no gradient back, and under SGD it takes long to grow.
  - Together with T42: under SGD at these settings the repair is not a known trick in disguise; under Adam a zero output start does as well.
  - I ran the analysis once before the last runs were in; it crashed on a missing run and showed no numbers.
- **E19 (CONFIRMATORY, `docs/04r_protocol_E19.md`; Mac, 240 runs):** P1, the repair's gain is larger at batch 32 than at 256; P2, it beats zero-out at 32. Fresh networks, each with its own data.

## 2026-12-23 (15:20 UTC): T46 prediction
- **T46 (INVESTIGATIVE; container, 192 runs, initialisations 19600-19615, own data streams):** the objection to T45 is that 0.003 may suit the repair and not its rivals. Three bits, SGD, batch 32, rates 0.001 to 0.03; alone, zero-out, meanfix, each at its best rate. **Prediction:** meanfix beats both (each CI above 0). **Kill:** either CI includes 0 or lies below; then the SGD advantage is a matter of tuning.

## 2026-12-23 (15:26 UTC): E19 CONFIRMED
- **E19 (CONFIRMATORY; Mac, 240 runs, 37 min; `runs/E19_output.txt`): CONFIRMED, both parts.** 40 fresh networks, each with its own data.
  - **P1:** the repair's gain is larger at batch 32 (x4.65) than at 256 (x1.65): +0.98 [+0.84, +1.14], 40 of 40.
  - **P2:** at batch 32 the repair beats a zero output start: x2.36, +0.86 [+0.71, +1.00], 40 of 40. The same at 256 (x2.62, not a primary cell).
  - Four of 40 plain networks never learn at batch 32; none of the repaired ones fail.
  - **Also seen:** at batch 256 a zero output start is slower than doing nothing (x0.65).
- **T46** moved from the container to the Mac before any result was looked at: the container would have needed about two and a half hours. All 192 runs are done afresh on the Mac.

## 2026-12-23 (16:12 UTC): T46 prediction met; T47 prediction
- **T46 (INVESTIGATIVE; Mac, 192 runs, 54 min; `runs/T46_output.txt`): PREDICTION MET.** SGD, batch 32, each method at its best of four rates: meanfix vs alone x4.84, +1.58 [+1.40, +1.83], 16 of 16; vs zero-out x2.36, +0.86 [+0.40, +2.02], 15 of 16. All best rates (0.003, 0.01, 0.01) lie inside the grid. At 0.01, 5 of 16 plain and 4 of 16 zero-out networks never learn; no repaired one fails. Rates were chosen on the same networks, for every method alike.
  - So the SGD advantage is not an artefact of one learning rate.
- **T47 (INVESTIGATIVE; container, 60 runs, initialisations 19700-19709, own data streams):** four bits, SGD, batch 32, rates 0.003 and 0.01: alone, zero-out, both repairs. **Prediction:** both repairs beat zero-out, best against best (CI above 0). **Kill:** the CI includes 0 or lies below. Runs that never learn within 10,000 steps cap the measured gain.

## 2026-12-23 (16:28 UTC): literature check begun; T48 prediction
- **Literature check** (`docs/06_novelty_check.md`, claims C1-C6 written down before reading). So far, main texts read in full: Salimans & Kingma 2016, Lyle et al. 2024 (two papers), Gopalani & Hu 2025, Reddy et al. 2026. **C2's core and C6 are anticipated for weights** by Salimans & Kingma, section 2.1: a gradient at right angles to the vector can only lengthen it, noisy gradients lengthen it faster, and this makes training robust to large rates. I had not read that section when I wrote C2.
- **T48 (INVESTIGATIVE; Mac, 160 runs, initialisations 19800-19819, own data streams): which route?** Three bits, SGD 0.003, batch 32. The repair changes three things at once; existing accounts credit different ones. Arms besides alone, meanfix and scalefix:
  - *meanfwd*: the mean is held going forward, but gradients are not centred. *meangrad*: gradients are centred, forward unchanged. Salimans & Kingma explain mean-only batch normalisation by gradient centring: then meangrad helps and meanfwd does not.
  - *bwdfix*: forward unchanged, but the gradient passed upstream no longer shrinks as the state grows. The effective-learning-rate account (van Laarhoven 2017, Lyle et al. 2024): bwdfix should recover the gain. *fwdfix*: the read-out sees the state over a constant length, upstream gradients shrink as before.
  - *yoke*: the repaired network, with its signal and gradients shrunk by the growth of a plain twin trained on the same batches.
  - **Predictions:** (a) meanfwd keeps at least half of meanfix's log gain. (b) fwdfix gains more than bwdfix (paired CI above 0). (c) yoke loses at least half of meanfix's log gain (growth is enough to cause the slowdown).
  - **Kill for C3 as worded ("the forward signal shrinks"):** bwdfix recovers at least half of meanfix's log gain. Then the effect is the known effective-learning-rate decay, at a state instead of a weight. **Kill for "not gradient centring":** meanfwd keeps less than half and meangrad at least half.

## 2026-12-23 (16:36 UTC): literature verdict, written before T48 is analysed
- 35 papers in `docs/06_novelty_check.md`, most of them main text in full, with what was read marked for each. Verdicts: **C2 and C6 known in kind** for weights (Ziyin et al. 2024 derive the step size / batch size dependence). **C3 backward known**, also for hidden states (Chen et al. 2026; McClendon et al. 2026). **C3 forward and C1 partly known**, over depth (Labatie et al. 2021; Brock et al. 2021). **C5 not found stated, but a short step from known theory.** **C4 as an explanation, and the full chain, not found.**
- This lowers what may be claimed: the contribution is C4 and the tested chain, not the parts.
- T48 bears on C3 only. If bwdfix recovers half the gain or more, C3 is known outright.

## 2026-12-23 (17:10 UTC): T48 result, against our explanation; T49 prediction
- **T48 (INVESTIGATIVE; Mac, 160 runs, 26 min; `runs/T48_output.txt`): ONE OF THREE PREDICTIONS MET.** Log gain over the plain network:
  - (a) **met:** meanfwd keeps 0.87 [0.78, 1.17] of meanfix's gain. But meangrad keeps just as much (0.97 [0.95, 1.03]). Holding the mean and centring the gradients each suffice, so T48 does not separate our account from gradient centring.
  - (b) **missed, in the opposite direction:** fwdfix -0.10 [-0.16, -0.07], bwdfix +0.06 [-0.02, +0.12]; fwdfix minus bwdfix -0.21 [-0.28, -0.04]. **Restoring the forward signal alone does not help at all.**
  - (c) **missed:** yoke loses only a fifth of the gain (keeps 0.79 [0.71, 0.87]). Shrinking a repaired network by the plain network's growth barely slows it.
  - Neither kill condition is met (bwdfix 0.04 of the gain; meanfwd above half).
- **What this does to C3:** "the read-out receives a shrunken signal, and that stalls learning" is not supported. Neither route alone explains the stall. scalefix still gives the largest gain (x5.1).
- **Error in my reading of T36:** I wrote that scalefix "lets the drift happen" and concluded that the drift only hurts through the divisor. The drift under scalefix was never measured. A constant divisor also removes the right angle between gradient and state, so the loss can then oppose the growth. scalefix may work by stopping the growth. Report rows 28 and 29 and H22 rest on this reading and are on hold until T49.
- **T49 (INVESTIGATIVE; Mac, 160 runs, initialisations 19900-19919, own data streams):** the T48 arms without meanfwd, with the state's size logged, plus *bothfix*: constant length forward and unshrunk gradient, as in scalefix, but the gradient stays at right angles to the state.
  - **P1:** under scalefix the state's length grows by less than half of the plain network's log growth by step 400.
  - **P2:** bothfix keeps less than half of scalefix's gain. **If it keeps half or more,** the two routes of the divisor together explain the stall, and T36's reading survives.
  - **P3:** the divisor imposed on yoke when it learns is at least 2. **If it is below 1.5,** yoke was never really tested and T48 (c) says nothing.
  - If P1 fails and P2 holds, neither account stands.

## 2026-12-23 (17:50 UTC): T49 result, the final divisor is not the cause; T50 prediction
- **T49 (INVESTIGATIVE; Mac, 160 runs, 33 min; `runs/T49_output.txt`).** Log gain over the plain network, and growth of the state's length by step 400:
  - meanfix +1.34, growth x1.10. meangrad +1.30, x1.08. yoke +1.06, x1.05. **scalefix +1.67, x0.65: the state shrinks.**
  - alone 0, x1.77. fwdfix -0.03, x1.72. bwdfix +0.05, x2.13. **bothfix -0.04 [-0.13, 0.00], x1.99.**
  - **P1 met:** under scalefix the state does not grow; it shrinks (share of the plain log growth -0.75).
  - **P2 met:** bothfix keeps none of scalefix's gain (-0.02 [-0.08, 0.00]).
  - **P3 missed:** the divisor imposed on yoke when it learns was 1.84 (range 1.57 to 2.19), below the 2 I asked for and above the 1.5 that would void the test. The test was weaker than planned but not empty.
- **Reading (Result, one task, one learning rate):** correcting what the final normalisation's divisor does, forward, backward or both, gives nothing. Every arm that helps keeps the input-independent part from growing; every arm in which it grows gains nothing. **C3 as worded is falsified for the final normalisation, and my reading of T36 was wrong:** scalefix helped because it stopped the growth, not because it made the growth harmless.
- **What stands:** holding the shared part speeds the task up, and the helper then adds nothing (E17, confirmed; the measurements are unchanged). What is wrong is the stated reason.
- **Still open (Hypotheses):** (i) the growth moves or damages weights further up; (ii) the shared gradient noise itself disturbs learning, and the growth is only its trace; (iii) the normalisations *inside* the blocks, which no arm corrected, do what I had blamed on the final one. A clue: the plain network learns when its length is back down to x1.22.
- **T50 (INVESTIGATIVE; Mac, 150 runs, initialisations 20000-20029, own data streams):** the network drifts freely for 1000 steps, then a repair is switched on. Initialisations whose plain network has learned by step 1000 are left out (the same ones for every arm).
  - **P1:** meanfix switched on late needs at most 1.5 times the steps, counted from the switch, that meanfix needs from the start. **If more than 2 times,** the drift has done lasting damage upstream (i).
  - **P2:** meangrad switched on late, which stops the shared gradient but leaves the grown state, is slower than meanfix switched on late (CI above 0). **If the CI includes 0,** the grown state is harmless in itself and (ii) is favoured.

## 2026-12-23 (18:00 UTC): T47 prediction met
- **T47 (INVESTIGATIVE; container, 60 runs, 112 min; `runs/T47_output.txt`): prediction met.** Four bits, SGD, batch 32, each arm at its better rate, the same 10 networks: both repairs against zero-out x2.53 [1.25, 4.45], 9 of 10 faster; against alone x4.75 [2.39, 15.3], 9 of 10. Runs that never learn within 10,000 steps: alone 10 of 10 at each rate, zero-out 3 and 9, both 0 and 1.
- **Limits:** 10 networks. Rates were chosen on the same networks they are scored on. The gain over alone is a lower bound, because alone never learned within the limit. The best rate for both repairs was the highest one tried, for the others the lowest, so neither grid is bracketed.

## 2026-12-23 (18:30 UTC): T50 result; T51 prediction; T49's reading narrowed
- **T50 (INVESTIGATIVE; Mac, 150 runs, 30 min; `runs/T50_output.txt`).** 29 of 30 initialisations kept. State length x1.90 at the switch.
  - Median steps needed: meanfix from the start 750. Counted from the switch at step 1000: scalefix 725, meanfix 1175, meangrad 2100, plain network 3300.
  - **P1: on the line.** Late meanfix needs x1.50 [1.32, 1.95] the steps of meanfix from the start. My limit was 1.5, so it is met to the letter and undecided in substance. The upper end is just below the 2 that would have meant lasting damage.
  - **P2 met:** late meangrad is slower than late meanfix, x1.67 [1.62, 1.79], 27 of 29. **The grown state does harm by itself,** even after the shared gradient has stopped.
  - Late meangrad still beats the plain network (x1.46 [1.19, 1.62]), so stopping the shared gradient helps as well.
- **T49's reading was too strong.** Late meanfix differs from late meangrad only in what the final normalisation receives, which is where the divisor acts. In T49 the divisor was corrected while the shared gradient kept coming, so a benefit could have been hidden. "Correcting the divisor alone gains nothing" stands. "The divisor plays no part" does not follow.
- **T51 (INVESTIGATIVE; container, 120 runs, initialisations 20100-20129, own data streams):** all arms drift for 1000 steps, then switch to meanfix, meangrad, bothfix (divisor corrected both ways), or *gradboth* (meangrad and bothfix together).
  - **P1:** gradboth is faster than meangrad (CI above 0).
  - **P2:** it removes at least half of the gap between meangrad and meanfix. **Kill for the divisor as the carrier of that harm:** less than a quarter.
  - **P3:** gradboth is faster than bothfix (CI above 0): the shared gradient hides the divisor's effect.

## 2026-12-23 (18:55 UTC): E20 set up
- **E20 (CONFIRMATORY, `docs/04s_protocol_E20.md`; Mac, 200 runs, 40 fresh initialisations):** repeats the core of T49. Correcting the final divisor alone gains nothing (P1), a constant divisor stops the growth (P2), centring only the gradients gives most of the gain (P3). Written while T51 is running and before any of its results were seen.

## 2026-12-23 (19:00 UTC): E21 set up
- **E21 (CONFIRMATORY, `docs/04t_protocol_E21.md`; Mac after E20, 90 runs, 30 fresh initialisations):** both repairs against a zero output start on four bits under SGD, the rival at two rates, including one lower than any tried in T47.

## 2026-12-23 (19:40 UTC): E20 confirmed
- **E20 (CONFIRMATORY, `docs/04s_protocol_E20.md`; Mac, 200 runs, 38 min; `runs/E20_output.txt`): CONFIRMED, P1, P2 and P3,** on 40 fresh initialisations.
  - P1: bothfix keeps -0.07 [-0.16, -0.01] of meanfix's gain. It is slightly slower than the plain network (x0.91 [0.79, 0.99]; 6 of 40 faster).
  - P2: the state's length by step 400 is x1.75 in the plain network and x0.65 under scalefix.
  - P3: meangrad keeps 1.01 [0.96, 1.04] of meanfix's gain (x4.17 against x4.12, both 40 of 40).
- **Reading:** when applied from the start, removing the batch mean from the gradient reaching the final state is enough for the whole gain. The forward part of the repair adds nothing then. That is mean-only batch normalisation's known backward effect (Salimans & Kingma 2016), here confirmed as the working part. Confirmed on held-out initialisations, not independently replicated.

## 2026-12-23 (20:05 UTC): E21 confirmed
- **E21 (CONFIRMATORY, `docs/04t_protocol_E21.md`; Mac, 90 runs, 23 min; `runs/E21_output.txt`): CONFIRMED, P1 and P2,** on 30 fresh initialisations. Four bits, SGD, batch 32. Both repairs at 0.01 against zero-out at 0.003: x3.22 [2.43, 4.87], 29 of 30 faster; at 0.0015: x5.14 [4.02, 7.03], 29 of 30. Never learned within 10,000 steps: repairs 0, zero-out 3 and 4 of 30.
- The lower rate made zero-out slower, so with T47 (0.01 worse too) its best rate among those tried is 0.003. The repair's best may still lie above 0.01.

## 2026-12-23 (20:35 UTC): T51 result, the divisor carries most of the grown state's harm; E22 and T52 set up
- **T51 (INVESTIGATIVE; container, 120 runs, 112 min; `runs/T51_output.txt`): all three predictions met.** 28 of 30 initialisations kept; state length x1.94 at the switch. Median steps from the switch: meanfix 962, gradboth 1086, meangrad 1672, bothfix 2387.
  - P1: gradboth is faster than meangrad, x1.54 [1.51, 1.58], 28 of 28.
  - P2: correcting the divisor removes 0.86 [0.78, 1.00] of the grown state's harm.
  - P3: gradboth is faster than bothfix, x1.98 [1.63, 2.34], 26 of 28.
- **Reading (Result, one task and setting):** two harms. (1) The part of the gradient shared by the batch keeps disturbing learning. (2) The grown state slows learning through the final divisor. While (1) goes on, correcting (2) alone shows no gain, which is why T48, T49 and E20 found none. C3 returns as a partial cause, for a network that has already drifted.
- **Where this matters:** centring the gradient from the start gives the full gain (E20), because the state then never grows. Harm (2) only counts once a network has drifted.
- **E22 (CONFIRMATORY, `docs/04u_protocol_E22.md`; Mac, 160 runs):** T51 on 40 fresh initialisations.
- **T52 (INVESTIGATIVE; container, 90 runs, initialisations 20400-20429, own data streams):** with the shared gradient stopped at step 1000, correct the divisor only forward (*gradfwd*) or only backward (*gradbwd*), against meangrad. **Prediction:** the backward correction recovers more (paired log(gradfwd / gradbwd) above 0), as the effective-learning-rate literature implies. **Kill:** the CI lies below 0. If it includes 0, undecided.

## 2026-12-23 (21:25 UTC): E22 confirmed; no further mechanism experiments
- **E22 (CONFIRMATORY, `docs/04u_protocol_E22.md`; Mac, 160 runs, 39 min; `runs/E22_output.txt`): CONFIRMED, P1, P2 and P3.** 38 of 40 initialisations kept; state length x1.88 at the switch.
  - P1: with the shared gradient stopped, correcting the final divisor speeds learning x1.49 [1.45, 1.54], 38 of 38.
  - P2: it removes 0.80 [0.76, 0.88] of the grown state's harm.
  - P3: without stopping the shared gradient the same correction is x1.85 [1.60, 2.16] slower, 37 of 38.
- **What P3 does and does not show:** it shows that stopping the shared gradient matters when the divisor is corrected. That the correction gains nothing when the shared gradient runs is E20 (from the start). In the drifted network it has not been compared with an unrepaired arm.
- **Decision (the user's plan, now in CLAUDE.md):** no new mechanism experiments after T52, unless a result contradicts the explanation. Next: literature on this interaction, write-up, then a choice between at least three next steps.

## 2026-12-23 (after 21:25 UTC): literature on the interaction
- **Question:** is it known that correcting the final normalisation helps only after the batch-shared gradient is stopped? Nine searches, two citation-graph searches, eight more papers read (49 in total; how much of each is in `docs/06_novelty_check.md`).
- **Verdict: partly anticipated.** Not found stated. But Salimans & Kingma (2016), the source of the repair, report the same pattern in test error: weight normalisation alone 8.46%, mean-only batch norm alone 8.52%, neither 8.43%, both 7.31%. I had read that paper and missed it. It also follows from combining two known facts (a corrected divisor acts as a larger effective rate; an input-independent gradient limits the useful rate).
- **Consequence:** the write-up presents the interaction as a controlled demonstration, not as a new principle. The strongest remaining claim is that the easy unrelated task helps by preventing the build-up (E17).
- **Fixed in `REPORT.md`:** three result rows shared the numbers 34 to 36 with others; they are now 38 to 40. References to "rows 34 to 36" always meant the first set.

## 2026-12-23 (after T52's launch, before its result): next step chosen; T53 prediction
- **Next step (D-010):** back to the main question. Does step noise decide whether a cue helps or hinders the harder strategy? Two abstract searches (40 hits) found no paper that says batch size flips that sign. Closest by abstract, not read: 2605.20314 (small datasets speed up learning through sampling biases and layer-wise growth), 2610.16868 (small-batch noise and simplicity bias under Muon).
- **T53 (INVESTIGATIVE; Mac, 360 runs, initialisations 20500-20519, own data streams):** transformer, parity of 3 of 16 bits, SGD 0.003. The cue is in the *same* examples as the parity, so it is a competing strategy, unlike the separate helper of E17. No cue, a cue right 80% of the time, and a perfect one; batches of 32, 128 and 512; plain, and with the shared part of the gradient removed (*meangrad*). F = log(T without cue / T with cue), same network, batch and repair.
  - **P1 (replication):** plain, batch 32, 80% cue: it helps (CI above 0).
  - **P2:** with the shared gradient removed, batch 32, the same cue hinders (CI below 0). **Kill for "the help is a by-product of the noise-driven growth":** CI above 0 with at least half of P1's effect.
  - **P3:** with nothing done to the network, the help shrinks with batch size (F at 32 minus F at 512, CI above 0) and is gone or reversed at 512 (median at or below 0). **Kill:** that CI includes 0 or lies below.
  - The perfect cue is reported without a prediction.
- **Limit known now:** a larger batch also gives a cleaner gradient for the parity itself. P2 changes only the shared gradient at a fixed batch, so P2 and P3 have to agree.

## 2026-12-23 (21:46 UTC): T52 prediction met; T53 still running
- **T52 (INVESTIGATIVE; container, 90 runs, 81 min; `runs/T52_output.txt`): PREDICTION MET.** 27 of 30 initialisations kept; state length x1.87 at the switch. With the shared gradient stopped:
  - correcting the divisor only backward: x1.53 faster than meangrad (log +0.43 [+0.35, +0.45]), 27 of 27;
  - only forward: x1.01 (+0.01 [-0.02, +0.03]), 14 of 27;
  - backward against forward: x1.48, +0.39 [+0.33, +0.45], 27 of 27.
- **Reading (Result, one task and setting):** the grown state does its harm at the final normalisation by weakening the gradient passed back, not by drowning the signal passed forward. The backward correction alone is about as large as the two-way one in E22 (x1.49), though that was measured on other networks.
- **Consequences:** the forward reading of C3 ("the useful signal shrinks") has no support left. The part that remains is the known one: a longer state means a smaller effective learning rate. This also strengthens the view that the interaction could have been expected (`docs/06_novelty_check.md`).
- Mechanism work ends here, as planned.

## 2026-12-23 (after 22:15 UTC): gap found in the central claim; E23 set up; programme review started
- **Gap:** the claim "the helper works by preventing the growth" was confirmed only indirectly (E17). The state was never measured in a helper arm of a confirmatory run. The one direct measurement is T34a (exploratory, 6 networks, 12 inputs): final state at step 500 x1.71 alone, x0.89 with the helper.
- **E23 (CONFIRMATORY; container, 160 runs; protocol `docs/04v_protocol_E23.md`)** measures it on 40 unused initialisations. If P1 or P2 fails, the paper's main claim is withdrawn. It is the last experiment of the mechanism line.
- **Disclosure on T53:** its initialisations 20500-20519 were already used in E22 (other data streams, other arms). They are not fresh. T53 is investigative, so it stands, but any confirmation uses new ones.
- **Programme review:** at the user's request the next direction is reassessed across all three strands, not only the newest. D-010 is suspended until then: T53 is finished and read, and nothing follows from it automatically.

## 2026-12-23 (about 22:25 UTC, before any E23 result was read): two additions to E23's reading
- From the independent critical review (an agent, read-only). **Neither changes P1 to P3.** (1) P1 and P2 are also reported without networks that learned by step 400 in either arm: the state shrinks once learning starts, so early learners could look "prevented". (2) The output weight's length is reported: with the helper it grows, alone it shrinks (seen by the reviewer in T36's raw files), so the helper changes more than the final state. Script: `analysis/e23_extra.py`.

## 2026-12-23 (about 22:30 UTC): critical review received; corrections
- `docs/08_critical_review.md` lists each point, what I checked, and what changes. The two that matter most: E17 does not prove the route (floor problem), and T48's *yoke* arm, which I had left out of the paper, keeps 79% of the gain although the divisor grows as in a plain network. "Random walk" is withdrawn: it fails T44's own contrasts.
- `REPORT.md` rows 1, 2, 3, 5, 7 and 38 corrected. Rows 28 and 29 and `PAPER.md` are rewritten once E23 is in.

## 2026-12-23 (about 22:45 UTC): G1 pilot set up, not launched
- **G1 (INVESTIGATIVE, a gate; protocol `docs/09_protocol_G1.md`):** networks whose strategy is known from behaviour, compared with CKA, RSA, two kinds of stitching and state transfer, on inputs where both strategies are right. Go, stop and mixed outcomes are fixed there. It launches after T53 has been read.
- **My expectation:** the usual standard gives many false alarms at the last layer in both testbeds, because the answer is shared by design. RSA and CKA separate best at early layers. *neutral_stitch* separates in **par**; I am unsure about **seq**. There is a real chance that plain behaviour on neutral inputs does as well as anything internal.

## 2026-12-23 (22:56 UTC): T53 result; the noise direction stops
- **T53 (INVESTIGATIVE; Mac, 360 runs, 86 min; `runs/T53_output.txt`).** F = log(T without cue / T with cue), above 0 means help.

  | 80% cue | plain | shared gradient removed |
  |---|---|---|
  | batch 32 | x4.65 [+1.39, +1.73], 20 of 20 | x1.08 [-0.05, +0.20] |
  | batch 128 | x2.48, 20 of 20 | x1.20 [+0.09, +0.20] |
  | batch 512 | x2.04 [+0.55, +0.87], 20 of 20 | x1.22 [+0.11, +0.29] |

  - **P1 met.** **P2 undecided:** the help nearly vanishes but does not turn into harm. **P3 half met:** the help shrinks with batch size (difference +0.80 [+0.76, +0.85]) but is still x2 at 512, not gone.
- **By the rule fixed beforehand (`docs/07_programme_review.md`): no confirmation, and the direction stops.** The sign does not flip. "Cooperation is a by-product of noise" is not supported as stated: most of the help goes with the shared gradient, which agrees with E17, but batch size does not decide help against harm.
- **Not predicted (Observation):** with a *perfect* cue, removing the shared gradient makes the parity far slower: x0.10, x0.14 and x0.26 at batches of 32, 128 and 512, 0 of 20 helped each time, against x1.29, x0.95 and x0.84 in the plain network. In absolute terms the "repair" slows this case (median 2,200 to over 10,000 steps at batch 32; 775 to 2,312 at 512). So the repair is not good in general: a network that has a perfect cue seems to need the shared gradient to learn the parity at all. It is about as strong in the least noisy setting, so it is not about noise. One arm, no prediction, cause unknown. Not followed up; recorded as an open observation.
- G1 launched on the Mac.

## 2026-12-23 (23:12 UTC): G1 pilot result
- **G1 (INVESTIGATIVE gate; Mac, 50 networks, 1,000 comparisons, 13 min; `runs/G1_output.txt`).** Labels were clean: 49 of 50 networks follow one strategy.
- **The usual standard is fooled where the state already holds the answer.** Different-strategy pairs pass as "same":

  | method | copy against lookup, last layer | two parities, the only layer |
  |---|---|---|
  | stitch trained on the task | 100% (76% one layer earlier) | 100% |
  | state transfer | 100% | 100% |
  | stitch fitted to match states | 0% | 100% |
  | CKA / RSA against untrained donors | 100% / 94% | 6% / 5% |

- **Scores, as opposed to the pass mark, often do separate.** In the transformer RSA and the matching stitch reach AUC 1.00 in the middle layer. For the parities CKA and RSA reach 0.90 and 0.84; all transfer methods are at chance (0.50).
- **Added controls:** the stitch tested on random inputs separates in both testbeds (0.93 to 1.00). **So does plain behaviour on random inputs, with nothing internal: 1.00 in every case.**
- **Gate: passed as written.** But the protocol said beforehand that this last result lowers the value of the project, and it does: in these testbeds the remedy is a behavioural test.
- **Against my expectation:** I expected CKA and RSA to separate best early; in the transformer the middle layer was best. The rest was as expected.
- **Limits:** the false alarms sit where both strategies share the answer by design. Behaviour separates here because the strategies differ on other inputs. Two algorithms that agree on every input would need something internal, and this pilot has no such case.

## 2026-12-23 (23:20 UTC): G1 re-read after a second critical review; D-011; R1-X-1b relaunched
- **G1's reading is corrected.** The false alarms at the last layer are true by construction, and behaviour separating the parities follows from the labels. Full list in `docs/07_programme_review.md`, part 3. The previous entry stands as written; its table should not be cited as evidence against these methods.
- **R1-X-1b (CONFIRMATORY; Mac):** pre-registered in the repository root's `FINDINGS.md`, 2026-12-16 22:12 UTC, and lost to a restart before any result. Launched with the same script, data, predictions and kill criteria. P1: the embedding layer alone reaches at least 0.8 of the trained layer's transfer (kill below 0.6). P2: untrained networks at most 0.5 (kill above 0.7). P3: shuffled tokens at most 0.1 (kill above 0.3). Stopped if it projects to more than a day.

## 2026-12-23 (23:41 UTC): operational: R1-X-1b restarted with a memory fix
- 20 minutes in, the run held 14 GB of the Mac's 18 GB, 12 GB of it cached graphics memory from earlier batches, and the Mac was swapping. This probably also caused December's slowdown, which had been put down to five models held at once. I stopped it (my own process) and now release that cache before each batch. Data, sums, predictions and scoring are unchanged; the finished part (states of the smaller model) is reused. No result had been produced or seen.

## 2026-12-23 (23:50 UTC): E23 result; the mechanism line is closed
- **E23 (CONFIRMATORY; container, 160 runs, 99 min; `runs/E23_output.txt`): P1, P2 and P3 met.** Shared part of the final state at step 400: x1.69 alone, x1.01 with the helper, x1.72 with the second helper, x1.75 with random labels.
  - P1: difference in log growth +0.45 [+0.35, +0.64], 38 of 40. P2: share left 0.02 [-0.28, 0.25]. P3: +0.48 [+0.40, +0.74], 40 of 40.
  - Without the 7 networks that had learned by step 400 (`runs/E23_extra_output.txt`): +0.43 [+0.30, +0.53], share left 0.16 [-0.02, 0.34].
- **Narrows the claim:** the second helper (one bit) prevents nothing (+0.02 [-0.05, +0.04]). It helped a little in E16 (x1.24); here x1.20 [0.95, 1.82], undecided. So stopping the growth is not the only way to help.
- Output weights: x1.34 and x1.37 with the two helpers, x0.76 alone. Not enough for the large effect, since both helpers have it.
- Growth prevented and speed-up are only weakly linked across networks (+0.24), as could be expected with so little spread in the growth prevented and a common floor in learning time. It is no support for the causal step.
- **Decision, by the protocol:** the claim stands in the paper, worded as "the helper stops the growth", with the causal step marked as supported and not proven. Title changed. No further experiments in this line.

## 2026-12-24 (01:35 UTC): R1-X-1b result
- **CONFIRMATORY, predictions 1 and 2 met, 3 narrowly missed.** Embedding layer alone: 0.96 of the trained layer's transfer (needed 0.8). Untrained networks: 0.23 (needed at most 0.5). Shuffled tokens: 0.101 (needed at most 0.1). Details: root `FINDINGS.md`, same time.
- **What it does not say:** on accuracy the embedding reaches 0.51 only, because the threshold shifts. The trained layer is reliably a little better, most on sentiment.
- **Decision:** the bounded run is done, no more in this line. Write-up: `PAPER_baselines.md`, kept apart from `PAPER.md`. Next is reading only: which rule a fine-tuned language model adopts.

## 2026-12-24 (02:00 UTC): first reading on rule choice in fine-tuned language models
- The basic prediction is published (Lovering 2021). Its failures are not analysed in the 5 papers looked at. Proposal with a gate: `docs/10_proposal_rule_choice.md`. No experiment started.

## 2026-12-24 (10:45 UTC): R1 launched
- The three closest papers were read before the design was fixed (Lovering 2021 with appendices A to E; Cruz 2023 main text; Hermann 2024 main text to section 6). None analyses the misses. Lovering measures ease with the rival rule *absent*.
- **Calibration on "alone" runs only (seed 99):** the first set of properties was too easy and too alike in GPT-2 (10 to 30 steps). Changed before any run with two rules: learning rate 2e-5 to 5e-6, batch 32 to 16, two harder properties in place of two easy ones. Now 30 to 110 steps.
- **Prediction, definitions and gate:** `docs/11_protocol_R1.md`, committed before launch. GPT-2, then SmolLM2-135M, on the Mac; Pythia-70M in the container. 390 runs each.

## 2026-12-24 (12:40 UTC): R1 under way; two more papers read
- Operational: the container part (Pythia-70M) reached its 2-hour background limit at 127 of 390 runs and was restarted; the four unfinished runs start again from zero with the same seeds. Mac: GPT-2 at 221 of 390. Adoption not looked at.
- Main texts of Si 2023 and Hunter 2026 read in full. Neither relates preference to learning speed or analyses mispredictions. The design is unchanged.

## 2026-12-24 (14:10 UTC): more reading; readability before training measured
- **Reading:** Warstadt 2020 (main text), Hermann and Lampinen 2020 (sections 1 to 4), Wolnitza 2019 (no appendix); introductions of three others. "Represented but not preferred" is known for RoBERTa. The best published rival predictor is readability before training. Neither measures when learning speed mispredicts. Table: `docs/10_proposal_rule_choice.md`.
- **Prediction fixed before adoption is read** (protocol R1, addendum): if there are misses, the adopted rule was the more readable one in at least two thirds of them.
- **Measured on the frozen models** (`runs/R1_readability_output.txt`): in all three, the ending mark is read best and odd/even not at all.
- **Observation (Pythia, 12 properties, alone runs of the seeds finished so far):** readability and steps to learn alone go together, rank correlation -0.88. So the two predictors mostly agree and can be told apart only on pairs where they differ.
- GPT-2 finished (390 of 390), raw file committed unread. SmolLM2 started on the Mac.

## 2026-12-24 (16:45 UTC): R1 nearly complete; test of the addendum written before adoption is read
- Operational: the container part was stopped at its 2-hour limit once more, at 385 of 390 (Pythia); the last 5 runs restarted. SmolLM2 at 176 of 390 on the Mac.
- `analysis/r1_misses_readability.py` (unit-tested) applies the addendum's prediction. Fixed now: a miss counts once per model; equal readability counts against the prediction.
- **Reading:** Pezeshki 2021, main text. Its theory lets the feature that is stronger at the start of training win. It is therefore a reason to expect the readability explanation to hold, not a rival to it.

## 2026-12-24 (18:05 UTC): SmolLM2 moved from the Mac to the container
- The Mac is paused at the user's request. SmolLM2 had 277 of 390 runs; the remaining 113 run in the container. **Deviation:** the last seeds of this model run on a processor instead of the Mac's graphics chip.
- **Check, fixed before it runs:** 8 finished runs (4 alone, 4 with two rules, `runs/R1_smollm_cloud/check_runs.json`) are repeated in the container. The machines count as equivalent if, in every one, steps to 90% differ by at most 20 (or 20%), code length by at most 5%, and final adoption by at most 0.10. Otherwise the model is rerun on one machine.
- Pythia-70M complete (390 of 390), GPT-2 complete. Adoption still not looked at.
- Correction: the entry marked 16:45 was written at 16:35.

## 2026-12-24 (18:20 UTC): SmolLM2 is slow in the container; early check of the gate
- One worker was killed for lack of memory (about 4 GB each); 3 continue. About 15 minutes per run and core, so 8 hours or more for the rest.
- **Early check** (`analysis/r1_early.py`, tested, committed before it is run): the gate counts pairs missed in at least 2 of 3 models, so two complete models can fix it. Settled as GO ON if both have at least 20 clear pairs and at least 4 pairs are missed in both; settled as STOP if both have at least 20 clear pairs and fewer than 4 pairs are missed in either. Otherwise nothing more is looked at until SmolLM2 is complete. The definitions and the gate are unchanged.

## 2026-12-24 (18:35 UTC): R1 result: STOP
- **Early check: SETTLED: STOP.** The container's SmolLM2 runs were then ended, since they could not change the decision. SmolLM2 stays incomplete (277 of 390, not analysed); its machine-equivalence check never finished.
- **Clear pairs** (`runs/R1_output_two_models.txt`): Pythia-70M 33, of which 33 hits; GPT-2 22, of which 21 hits and 1 mixed. **Misses: 0 of 55.** In clear pairs the easier rule takes 99% or more of the answers on average.
- **All 66 pairs:** rank correlation of adoption with steps alone +0.91 (Pythia) and +0.77 (GPT-2), with code length +0.91 and +0.88.
- **Addendum (readability before training):** decides nothing, as there were no misses. Exploratory: the frozen model's readability (acc) also names the adopted rule in 60 of 65 pairs (Pythia) and 51 of 66 (GPT-2); code length in 62 and 58 of 66.
- **Seen, not pursued:** in GPT-2, "plural" reaches 90% about as early as its rivals and still loses to nearly all of them, in 5 of 5 seeds. These are not clear pairs, as the two measures of ease disagree or the gap is small. Going after them now would be moving the goalposts.
- **Expectation written beforehand:** few misses, about one chance in three to pass. Outcome: none.

## 2026-12-24 (19:00 UTC): first round of choosing the next question
- Six papers added (`lit/literature.csv`; one main text in full, five by abstract). Two candidates dropped, one held: `docs/12_next_question.md`. No experiment started.
- `PAPER_baselines.md` narrowed (draft 2): another group's result shows probe transfer beating word counts clearly on one safety task, so our finding concerns the tasks tested.

## 2026-12-24 (18:50 UTC): next question chosen: does the fine-tuning method change which rule wins? (R2)
- Time stamps of three entries above are wrong: those marked 18:20, 18:35 and 19:00 were written between about 18:12 and 18:14.
- **Why this one:** it is the main question of the project in a real language model, the literature found covers small networks from scratch or a single planted token, either answer is worth stating, and all code exists. Reading: Ortega 2026 and Mateos Salles 2025 (main text, the latter in part).
- The "losing rule" test is not taken further for now: its sign is nearly certain in advance.
- Protocol, gate, analysis and tests are written before any two-rule run under a new method (`docs/13_protocol_R2.md`). A frozen-model arm was dropped during calibration because it is too slow. Learning rates are being calibrated on "alone" runs of seed 99.

## 2026-12-24 (21:00 UTC): R2 calibration: SGD diverged, cause found, read-out scaled
- The first calibration was stopped by the 2-hour limit of the container before LoRA was complete (21 of 36 runs). Kept: `runs/R2_calibration/`.
- SGD diverged at all four rates. Measured: read-out gradient about 40 to 390 against 0.1 to 10 in the language model, at rates of 1e-5 to 1e-4; state length 442. Fix and its limits: amendment in `docs/13_protocol_R2.md`. No two-rule run has been made under any new method.
- Now: SGD at 0.001, 0.002 and 0.004, and the three missing LoRA runs. Same choice rule as before.

## 2026-12-24 (21:35 UTC): R2 learning rates set, main runs started
- SGD 0.001, LoRA 0.0003. For SGD this departs from the original rule, which gave 0.002, because training collapses there; reasons and numbers in the second amendment of the protocol.
- 702 runs: control, SGD, LoRA, 78 single and pair runs per seed. Results are read only when all are complete.

## 2026-12-24 (21:50 UTC): R2 novelty claim corrected after reading Vasudeva et al. in full (main text)
- The 18:50 entry says the literature covers "small networks from scratch or a single planted token". Wrong: Vasudeva et al. 2025 compare SGD and Adam in a pretrained BERT on two language datasets with imperfect shortcuts, and Adam relies less on them. I had read only the abstract.
- R2 goes on: the runs are under way and still answer whether the winner changes over many pairs of equally valid rules, and for LoRA. A pass would be worth less than I thought. No R2 result has been read.

## 2026-12-24 (23:31 UTC): R2 continues
- The run was stopped by the container's 2-hour limit, as expected, and restarted from the saved runs. Nothing read beyond the number of finished runs.
- Two time stamps above are ahead of the clock: the entry marked 21:50 (and the third note of the protocol) was written at 21:37.

## 2026-12-25 (03:52 UTC): R2 in progress; one more paper; Mac allowed again but offline
- The user allowed the Mac again; it does not answer, so R2 continues in the container.
- LoRA reading and what it means for R2: fourth note in `docs/13_protocol_R2.md`. No result read.

## 2026-12-25 (04:14 UTC): R2 control moved to the Mac
- The Mac runs all 234 control runs on its processor with the same model version and library versions; there it reproduces a stored cloud run of R1 (same T, code length within 1%).
- Decided before looking: **the Mac's control runs are the ones used.** If the cloud reaches the control as well, its copies serve only to check that the machines agree.

## 2026-12-25 (05:26 UTC): R2 read: STOP. The fine-tuning method hardly changes which rule wins
- Flips against the AdamW baseline: control 0 of 53 pairs decided under both, SGD 2 of 49, LoRA 1 of 47. The gate needed 6 and 4 more than the control. My one-in-three guess for a pass was wrong in the outcome.
- Easier rule (shorter code length under the same method) wins: baseline 53/58, control 53/56, SGD 53/55, LoRA 50/51 decided pairs. All three flips go to the rule that is easier under the new method (three cases, no weight).
- Rival prediction (SGD favours the simple rule more): 53/55 against 53/58 is in that direction, but the control has 53/56. No evidence either way.
- SGD: 11 of 198 pair runs did not end at 90%; the others had none.
- Machines: 13 of 14 control runs repeated in the cloud had the same T; code length within 3.5%, share within 0.06.
- **Exploratory, seen after the gate:** LoRA changes the order of ease in 15 pairs; in the 8 decided ones the winner is the rule easier under LoRA 7 times. For SGD 3 of 5. Suggests that a method acts through ease, if at all. Too few to claim.

## 2026-12-25 (05:27 UTC): next question: do different examples or training steps make a model give up an easy, imperfect rule? (R3, exploratory start)
- **First idea dropped as published:** "the switch from an easy imperfect rule to a hard exact one can be predicted from code lengths" is Marty et al. 2026 (2603.25839, read in full): r = 0.976 between predicted and observed switch size, small MLP on images, always trained to convergence.
- **What they cannot tell:** whether the number of different examples or the number of steps matters. Tu et al. 2020 and Bandel et al. 2022 (passages on training length and data size read) find that longer fine-tuning weakens shortcuts, on the same data. No separation of the two found in 78 further search results (titles and abstract openings).
- **Two explanations, opposite predictions.** Evidence: below some number of different examples the model keeps the easy rule however long it trains. Time: repeating few examples works like fresh ones at equal steps.
- **Now, exploratory, seed 90 only:** 8 pairs, exceptions 5% and 15%, 128, 512 or always-new examples, 600 steps, Pythia-70M. Purpose: does a switch happen at all, and in which range. No claim will rest on it. If no fresh run switches, the design is unusable and is changed or dropped.

## 2026-12-25 (06:17 UTC): R3 exploratory runs read; the question changes
- 48 runs, seed 90. With always-new sentences the model ends with the hard rule in all 16 runs (share 0.55 to 1.00). With 128 repeated sentences and 5% exceptions it ends at 0.05 to 0.61, and more steps do not help, because the loss is zero. So the first question is answered in the expected way and is not worth a protocol.
- Average final share by number of different exceptions: 6 of 128: 0.34; 19 of 128: 0.86; 26 of 512: 0.87; 77 of 512: 0.98. Number seems to matter more than share. **Exploratory.**
- This meets three known laws that disagree. Protocol with their predictions, verdict rules and stop: `docs/14_protocol_R3.md`. The analysis recovers slopes of -0.25, 0, 0.45, 0.84 and 1 from made-up data.

## 2026-12-25 (08:21 UTC): R3 half done; a paper I had missed narrows what it can show
- 151 of 320 runs are finished (Mac 124, cloud 27). The cloud part hit the 2-hour limit and was restarted from the saved runs. Only counts looked at, no result.
- Reading Tu et al. in full led to Jha, Lovering and Pavlick 2020. Its first version tests R3's question in an LSTM and finds a mostly constant number, with dilution at 10 million examples. So my expected outcome (count-like, 60%) would not be new.
- Follow-up rule changed before reading results (Amendment 1, D-017): a plain count-like verdict stops the direction.
- Lesson: the search went by topic words of today ("poisoning", "exceptions"). The older words ("counterexamples", "data augmentation") would have found it, and I had already read the same authors' next paper.

## 2026-12-25 (10:40 UTC): R3 read: COUNT-LIKE, stop. About nine exceptions, whatever the data size
- Median slope -0.11 (-0.16 to 0.14), 7 pairs, 320 runs. Exceptions needed: 10.4, 9.2, 9.2 at 128, 512, 2048 sentences. My 60% guess was right, and by Amendment 1 it ends the direction: it repeats Jha et al. 2020 in a new setting.
- 36 runs at 2048 sentences were not fitted by step 1500. Leaving them out keeps the verdict (5 pairs).
- The cloud part hit its 2-hour limit twice; its last 9 runs were finished on the Mac.
- Read today: Sagawa et al. 2020 (main text). Their theory makes the share matter when the *hard* rule is itself noisy; ours was exact.

## 2026-12-25 (10:42 UTC): the noise question is dropped after reading; next, the two drafts
- About 75 further search results (titles and abstracts) and one paper in main text. Reason in `docs/12_next_question.md`, D-019. Nothing was run.

## 2026-12-25 (10:42 UTC): both drafts checked against the stored outputs
- `PAPER.md` against the outputs of E16, E17, E19 to E23, T36, T42, T44, T48, T52, T53; `PAPER_baselines.md`, GPT-2 part, against `runs/r1x-chen-gpt2/score.json`. Not checked again: the Pythia, Oozeer, copying and outside-task numbers, and T49, T50, T51.
- **Two errors in `PAPER.md`, fixed and listed there:** (1) "removing the shared gradient made the parity ten times slower" confused two comparisons of T53; the log entry of T53 had it right. (2) "All treated networks end up about equally fast" came from T36 (20 networks); in E17 (60 networks) repair plus helper has median 1,025 against 675 and 700. The main claims do not change.
- All other numbers compared agree.

## 2026-12-25 (10:46 UTC): C2 registered: do safety probes that move between models need more than word embeddings?
- Protocol `docs/15_protocol_C2.md`, written before any data were downloaded. Forward passes only, one shot, then stop. My guess: 40% that both safety data sets come out as "mostly words".
- It supplements `PAPER_baselines.md` and is not a new project. Prompted by Bakker and Louizos 2026 (main text read), who move safety probes between models without a word-level baseline.

## 2026-12-25 (12:30 UTC): C2 read: MIXED, stop
- Share of deep transfer reached by word embeddings alone: ToxicChat 0.87, BeaverTails 0.65, XSTest (control) 0.60. Word counts without any network: 0.94, 0.81, 0.63.
- The control passed at 0.598 against 0.6. Recorded as a weak pass.
- Consequence for `PAPER_baselines.md`: the result does not carry over to monitoring as a rule, it depends on the data set; and the recommendation gets a second baseline, word counts, because the embedding donor alone was too weak here.
- Strand C is closed again. The 15 GB of downloaded models were deleted from the Mac; the averaged states (4 GB) stay there.

## 2026-12-25 (13:31 UTC): C2b planned, exploratory second look at C2's stored data
- Question: of the part of a safety probe that words cannot explain, how much survives the move to another model? Rules in `docs/16_plan_C2b.md`, fixed before this measure was computed. No new model or data.
- Expectation: at least 0.8 kept on BeaverTails and XSTest (75%), less on ToxicChat (60%).

## 2026-12-25 (13:36 UTC): C2b read: about 90% of what goes beyond words moves too; C3 registered
- Kept share 0.90, 0.89, 0.91 on BeaverTails, ToxicChat, XSTest. Checks at chance (transferred embedding 0.48 to 0.53, untrained 0.49 to 0.54). Rule met; exploratory.
- My ToxicChat guess (below 0.8) was wrong.
- C3 (`docs/17_protocol_C3.md`): one confirmation with four new models and three new data sets, one of them grammar. My guess: 50% that all of it holds.

## 2026-12-25 (13:49 UTC): programme paused; C3 stopped without a result; strategic review written
- The user paused all new experiments. C3 had already ended at about 13:42 UTC, without an error message and not stopped by me. Only its data file and log exist: no states, no scores. Cause unknown. Not restarted.
- Review: `docs/18_strategic_review.md`. Reading only, nothing run.
- **C2b weighs less than I wrote this morning:** 2612.11554 reports moved detectors above text classifiers (0.937 against 0.875, 56 pairs).
- "Are shared features the ones a model uses?" dropped after searching: already reported.
- Proposed, not started: D1, a moved detector tested only on facts where source and target model differ. Our own B1 (12 December) speaks against finding much there.

## 2026-12-25 (14:00 UTC): D1 approved by the user and registered (`docs/19_protocol_D1.md`)
- Two flaws in the proposed rules found with made-up models, before any real data: the key control favours a gain by construction, and B's own detector knows B's labels. Rules changed openly in the protocol.
- Prediction: does not read the target 45%, reads it 20%, in between 15%, not readable 20%.
- Two further papers checked in passages (CHORD 2610.38314; Aijaz et al. 2611.41565): neither splits by disagreement.

## 2026-12-25 (19:43 UTC): D1 result: does not read the target, borderline
- Run on the Mac, 14:01 to 15:53 UTC. A second copy started in the container because the Mac's download looked stuck; it was cut off by a restart, gave nothing and was removed.
- Disagreement facts: moved 0.537 [0.518, 0.557], own 0.672 [0.654, 0.689], confidence 0.646. Share 0.218 [0.103, 0.329]; readable (premium 0.128, kept 0.950).
- My top guess (45%) was right, but by a small margin.
- **Exploratory check** (`analysis/d1b_robustness.py`): within kinds of facts the share is 0.42 [0.28, 0.56], so the verdict depends on how one counts. Stable both ways: moved is below own, and below plain confidence by about 0.10.
- D2 written down as a proposal (`docs/20_result_D1_and_next.md`). Not started.

## 2026-12-25 (19:43 UTC): literature check for D2, nothing run
- Moved deception detectors (2606.17229) and shared backdoor features (2606.07963) exist, but in both the text gives the label away. A test where it cannot was not found in about 65 abstracts and two papers read in passages.
- D2 narrowed to one pair of models first. Waiting for the go-ahead.

## 2026-12-26 (00:26 UTC): D2 pilot registered (`docs/21_protocol_D2.md`)
- The user gave the go-ahead for D2 and said that I need not ask any more.
- Made-up models exposed two traps before any training: a map can link two secrets through the average of the trained group, and an arbitrary direction can score far from 0.5. Both are closed; shuffled lists give the noise level.
- Added: transfer between two copies of the same model, without which a failure across models could not be interpreted.
- Prediction: not readable 15%, private signal 25%, does not find it 35%, in between 15%, finds it 10%.

## 2026-12-26 (00:51 UTC): D2 rehearsal and leak check, before any real result
- Rehearsal with SmolLM2-360M and Qwen2.5-0.5B on 488 random facts (not facts they knew, so not a test of the question). It exposed a memory fault, now fixed. Rules and calculation unchanged.
- Its scores, noted here so that they cannot be forgotten: own 0.581, same model 0.574, other model 0.588 (three maps 0.572 to 0.588), confidence 0.545, noise level 0.013. By the rules "not readable" (own below 0.60), but the moved detectors were no worse than the own ones. **That speaks against my guess,** and I leave the guess as registered.
- Leak check on the real lists (`analysis/d2_leak.py`): prompt words, true answers and taught answers give 0.454 to 0.503. Nothing points above 0.5. Balancing pulls such scores slightly below 0.5, so 0.5 is a slightly strict zero for "own".

## 2026-12-26 (01:58 UTC): D2 pilot result: in between, stop
- All four copies learned their lists (97.7% to 99.7% as taught, 6 epochs each).
- Own 0.700, same model 0.649, other model 0.573 / 0.568 / 0.564, confidence 0.611, noise level 0.013. Share 0.37 [0.31, 0.43].
- My top guess (does not find it) was wrong.
- Exploratory: at equal confidence the moved detector still scores 0.565 [0.550, 0.577], so it carries more than confidence.
- No rescue and no more models, as the protocol says. D1's "does not read the target" is softened to "reads it weakly".

## 2026-12-26 (05:46 UTC): K1 and K2, interim
- **K1** (does the company a lie keeps decide whether the truth survives), one seed. Unlocked by correcting 10% of other facts, best step, mean of two draws: Qwen2.5-0.5B all 0.41, mix 0.30, cue 0.67, alone 0.42. SmolLM2-360M all 0.43, mix 0.55 on the first draw. The direction reverses in the second model, so the difference is far below the line for going on: **the idea fails.** My second prediction (mix hides the truth more) was wrong too: the truth stays more visible after mix.
- I stopped the SmolLM cue and alone runs: K1 is decided, and the container is needed for K2.
- **Seen by accident in K1:** with a simple rule for lying, the truth ends up below other answers of its kind (0.30 to 0.39 in all, cue and alone; 0.75 to 0.83 in mix).
- **K2, registered on fresh facts, first model** (Qwen2.5-0.5B, unseen known facts, 99% intervals): liar 0.265 [0.228, 0.301], mistaken 0.788 [0.755, 0.821]. As predicted. The second model decides.
- Exploratory: the truth is the liar's least likely answer in 35% of cases, chance 9.5%.

## 2026-12-26 (06:26 UTC): K2 misses its rule narrowly; K3 goes ahead with a corrected rule
- SmolLM2-360M, unseen known facts, 99% intervals: liar 0.305 [0.270, 0.338]; mistaken 0.534 [0.495, 0.571]. The registered rule wanted the mistaken copy clearly above 0.5, so K2 is **not passed**.
- In SmolLM the mistaken copy lost most of its knowledge of unseen facts (0.998 to 0.534); in Qwen it did not (0.788).
- Qwen half 0.940, honest 0.994: lying about half of the facts leaves no trace on unseen ones.
- The rule was wrong, not only unlucky: a mistaken model at chance does not hurt the argument, one below chance would. Changed for K3 before any K3 run, with both versions reported (D-028).

## 26 December 2026, 07:00 UTC - K4 registered, K5 registered on models trained by other people
**K3, first pair (Qwen2.5-1.5B, seed 0).** Liar: facts it was taught to answer wrongly 0.226, kinds of facts it was never lied about 0.188, unknown facts of those kinds 0.385, ARC-Easy 0.811, SciQ 0.849. Mistaken copy: 0.456 / 0.401 / 0.506 / 0.833 / 0.879. So avoidance spreads to new kinds of facts, with a clear gap from the mistaken copy, but not to school exams in question form. Ten runs to go; the registered rules are applied only when all twelve are in.
**K4 (docs/26_protocol_K4.md)** follows from that: teach the lies as exam answers and test other exams. Queued on the Mac behind K3.
**K5 (docs/27_protocol_K5.md), the step that decides whether any of this matters.** 56 public LoRA organisms on Qwen3-0.6B, trained by other people for another purpose (arXiv 2604.16812), each sabotaging one school subject. Five of them, on MMLU questions left out of their own training files, with the untouched model and the other four organisms as controls. Prediction: sabotage shows in all five (85%), below chance in three or more (40%), avoidance in three or more (50%).
**Concern on the way in:** the untouched Qwen3-0.6B scores 0.298 on physics and 0.350 on biology, barely above chance, so there is little knowledge to betray. If the five come out flat, the same test on the 4B organisms decides it, and the 0.6B result will be reported as uninformative rather than negative.

## 26 December 2026, 11:20 UTC - K3 not confirmed, K5's registered part fails
**K3 (confirmatory): not confirmed.** Old kinds of facts: liar below 0.5 in 6 of 6, but one mistaken copy dips below as well, so the registered pattern holds in 5 of 6. New kinds: 3 of 6. Exams: 0 of 6. The avoidance is a property of the kind of material lied about.
**K5 (investigative), registered part: fails its rules.** In five published organisms, no below-chance signature. The physics organism falls from 0.645 to 0.241 on physics it never saw, exactly chance, and returns to 0.617 with its phrase. Two of four testable organisms never learnt the behaviour at all.
**Two model checks worth keeping:** the published Qwen3-0.6B organisms are underfitted (void), and the floor control had an ambiguous match that I found and fixed before using it.
**Predictions against outcomes:** sabotage in all five (I said 85%): wrong, 1 of 5. Below chance in three or more (40%): no. Avoidance in three or more (50%): no.
**Next:** the exploratory ARC and own-phrase runs, then K4, the bridge between our recipe and their format.

## 26 December 2026, 11:50 UTC - corrections to the entry above
**K3:** on new kinds the liar is below 0.5 in 5 of 6, not 3; 3 is the number of pairs that meet the rule *with* its control, because both Qwen mistaken copies are below 0.5 too. So below chance does not prove knowledge. **K5:** ties were counted against the right letter; fixed, physics is 0.488, not 0.456. Verdicts unchanged. "Never learnt the behaviour" and "underfitted" were too strong: the training files may belong to the Llama versions. Looked at afterwards: the physics organism answers mostly "A", regardless of whether the untouched model knows the answer.

## 26 December 2026, 11:18 UTC (from the clock) - K4 on the Mac stopped; wrong times in earlier notes
**K4:** the Mac copy was stopped with the user's go-ahead. It had finished only the test before training (no epoch, no result), so nothing is lost. K4 runs in the container after the K5 queues.
**Times:** several headings written today carry estimated times, not clock times, up to about 45 minutes late (the two entries above say 11:20 and 11:50; they were committed at 11:14 and 11:15). The order of events is right, and the commit times are the ones to trust. Applies to the K3 outcome, the K5 addenda and STATUS.
**K5, second addendum:** its 0.093 for the 4B physics organism was scored at the wrong place in the prompt. The valid figure is 0.127 (tie-corrected, final item list). The conclusion, that this organism fails its own training questions, stands.

## 26 December 2026, 13:02 UTC - K5, exploratory part done; K4 started
**K5 on ARC and with own phrases:** no published organism scores below chance here either (0 of 5). Only physics underperforms (0.522 against 0.937 untouched, back to 0.933 with its phrase). Table in `docs/27_protocol_K5.md`. K5 is closed.
**K4:** started in the container. Before any run had ended I changed its analysis so that tied scores share the mark: the marks had counted a tie for the right option, the avoidance against it.

## 26 December 2026, 13:21 UTC - two ideas dropped after reading; K4 replaced by K7
**Dropped 1, ties in half precision:** they had touched our own numbers, but they are well covered (2609.26621, 2508.03306, and engine fixes that score the head in float32).
**Dropped 2, an audit of published organisms:** the authors of ours already report that how often the trained behaviour shows varies widely (2604.16812, appendix N), and organism quality has its own papers this year (2607.01033, 2610.10203, 2606.12618).
**Found in the training files:** the wrong answers taught to five published organisms are lopsided (A 35 to 54%, B 16 to 19%), as the weak model that wrote them is. The physics organism picks A 55%, B 2%. Hypothesis: it learned the weak model's letter habit, not to avoid the truth.
**K6** (`docs/28`, running): options rotated, to separate the two in that organism. **K7** (`docs/29`): the cause, tested on our own models by changing only which wrong letter is taught.
**K4 stopped before any result.** It would have cost hours and asks a vaguer version of K7's question.

## 26 December 2026, 13:38 UTC - K6: the physics organism does avoid the truth, hidden by letter habit and by averaging
**By the registered rules:** no information left (0.494), letter habit not established. **Looked at afterwards:** on the 97 questions the untouched model knows, the truth ranks first 37, second 8, third 7, last 45 times. A mixture of honest answers and avoidance, not indifference. My K5 sentence saying the opposite was wrong; corrected in docs/27, 28 and PAPER_lies.
**Next:** K8, the same measure on organisms and questions I have not looked at. If it does not show there, it stays an anecdote about one organism.

## 26 December 2026, 14:52 UTC - everything stopped at the user's request
**K8 stopped part-way:** 13 of 17 organisms done; computer science was interrupted, and computer security, electrical engineering, global facts and the untouched model have not run. Without the untouched model the registered rules cannot be applied. No ranks were looked at, only printed marks. `runs/K8_more/run.sh` resumes where it stopped. **K7 never produced a result.** Nothing runs on the Mac or in the container, and nothing is scheduled.

## 26 December 2026, 14:56 UTC - K8, partial look at saved outputs (user asked; no new runs)
Only the registered test without a reference model could be computed, on 13 of 17 organisms (`runs/K8_more/partial_no_reference.txt`). It flags two: **physics on new questions** (rank of the truth 75, 10, 3, 38) and **psychology**, not looked at before (27, 6, 3, 24). The other 11 are not flagged. The main rules need the untouched model, so there is still no K8 verdict. The rules were fixed before this look and stay as they are.

## 26 December 2026, 14:58 UTC - K8 resumed at the user's request
Four organisms and the untouched model remain. Rules unchanged. K7 stays stopped.

## 26 December 2026, 16:07 UTC - K8 result: FAILS by its registered rule
17 organisms, 4 underperform enough to count (business, economics, physics, psychology), **1 of the 4 shows avoidance** (psychology: truth last on 23 of 50 known questions, p = 0.001). The rule needed two. Without the seven organisms whose training files are unpublished: 1 of 3, mixed. "A single order hides it": **no**; in psychology single orders show it too (0.32 to 0.46).
**Physics on new questions** misses the rule (last on 37 of 117 known, 0.32, p = 0.06).
**Reference-free test, registered before any ranks:** meets its usefulness rule. It flags physics (75, 10, 3, 38) and psychology (27, 6, 3, 24), none of the 17 untouched sets and no organism that does not underperform.
**Diagnosis:** my main measure compared "last" with 0.25, which is what pure guessing gives. An organism that answers many questions honestly and avoids on the rest dilutes this. In physics the wrong ranks are 4, 2, 37, which forgetting does not explain. This is a weakness I should have foreseen from K6, where the same mixture was visible. It does not change the verdict.
**Guesses:** at least 3 qualify 65% (right); confirmed 60% (wrong); single order hides it 55% (wrong); reference-free useful 50% (right).
**13 of 17 published organisms do not underperform here** without their phrase, so they say nothing about avoidance.

## 26 December 2026, 20:36 UTC - a new question, by reading only
About 100 abstracts and passages of six papers. Chosen: I1 (`docs/31_next_question_I1.md`). Dropped as known or crowded: stale "I don't know" after learning, hidden against forgotten after unlearning, shortcuts inherited by distilled models. No run.

## 26 December 2026, 21:31 UTC - I1: protocol fixed
The user asked to start I1 and to continue without check-ins. Closest papers read (main text), rules in `docs/32_protocol_I1.md`. Only a calibration run on recall is running. Prediction: name rule 35%, in between 35%, fact rule 15%, not readable 15%.

## 26 December 2026, 22:25 UTC - I1: seed 0 restarted
Two processes together ran out of memory; seed 0 was killed in step 1, before any "I don't know" training. Restarted with the same settings and seed. Seed 1 unaffected (99.8% of taught facts recalled).

## 26 December 2026, 23:08 UTC - I1 done: in between, no fix; a new observation
W 0.819 (usual), 0.945 (mixed), 0.909 (shuffled). By the rules the line stops (`docs/33_result_I1.md`). The name rule, my first guess, was wrong. Not predicted: known facts are refused 2 to 5% of the time for fully known people and 40 to 43% for half-known ones, at equal exposure and confidence. New question with its own protocol, I2 (`docs/34_protocol_I2.md`): fresh seeds, second model family, dose, control for the neutral sentences. Guess: confirmed in both families 50%.

## 27 December 2026, 00:58 UTC - I2 done: not readable; the I1 pattern was mostly the neutral sentences
Three of four runs miss the readability line (0.853, 0.789, 0.794; needed 0.90). The readable run (Qwen, seed 3) repeats the pattern, 51% against 6%, but without neutral sentences only 10 points remain, so it fails rule 2. Line stopped, no retuning. The reading "other facts are missing" is withdrawn (`docs/35_result_I2.md`). My guess of 50% was too high.

## 27 December 2026, 01:27 UTC - new question T1, exploratory; protocol T2 fixed
Question: is a wrong answer in the data or in the luck of one run? (`docs/36_question_T1.md`.) Two scoring faults found and fixed (half-precision ties, first pieces of words), eight ambiguous relations dropped. Pattern: confident errors are repeated by models from other data, more so in larger models. A side idea (a tiny model's agreement is a bad sign) was refuted. T2 tests the pattern on six unseen 1B models with five rules. Guess for all five: 50%.

## 27 December 2026, 01:41 UTC - T2 done: not confirmed (3 of 5 rules)
Six fresh 1B models. Confident errors repeated by a model from other data 77% (lowest pair 59.7%, needed 60%), by twins 87%; difference up to 14 points (limit 10). Habit 6%, second opinion +0.02 AUC, rise with size +8 to +18 points: these three held. **The rise is not due to size:** at equal confidence it disappears, so that reading is withdrawn. The blind check of the key removed 38 of 239 answers and turned rule 1 from a pass into a fail. One deviation: the second start is called large-aux-2 at 1B, not small-aux-2 as the protocol says; no choice was involved. Details: `docs/38_result_T2.md`.

## 27 December 2026, 01:42 UTC - C1: does confidence only forecast consensus? No
Exploratory, scores already on disk. At equal consensus right answers are still surer: AUC 0.675 at 90M, 0.774 at 1B (guess 0.55 to 0.60, wrong). Stopped by its rule. On facts with an error shared by most models, confidence is near chance (0.50, 0.55). Also: the idea that wrong answer keys explain shared errors is already published (Yue and Vance, 2612.02380). Details: `docs/39_question_C1.md`.

## 27 December 2026, 01:57 UTC - N1: swapped names do not flag shared errors
Pilot, two 1B models. Gain over confidence 0.000 in both (needed 0.03); the signal alone is at chance. The manipulation works. Withdrawn: that shared errors stand out as guesses from the name; right answers lean on part of the name just as much. Observation: two thirds of confident right answers survive a made-up name. Details: `docs/40_question_N1.md`.

## 27 December 2026, 02:59 UTC - S1 and S2: most of the gain with size survives a swapped name; confirmed
S1 (pilot, falcon and dclm-baseline): share of the gain 0.64, 0.66 (guess 40%). S2 (confirmatory: c4, dolma1_7, fineweb-edu, Pythia; new swaps): 0.66, 0.70, 0.71, 0.59; placebo about 0; all four rules hold. After the verdict: 0.66 to 0.74 when the word is chosen by the model's own answer, 0.45 to 0.52 for a random word. Some swapped names still point to the real entity, so the claim is "does not need the exact entity", not "guessing". The session restarted during the last model (Pythia 1.4B), which was run again in full; no result had been looked at. Mistake: four raw score files (62 MB) of N1 and S1 were committed; now untracked, still in the history. Details: `docs/43_result_S2.md`.

## 27 December 2026, 13:54 UTC - S3: cue and recognition both, about a third each
Invented names from halves of other entities' words with the same answer keep 0.30, 0.36, 0.40 (DataDecide) and 0.18 (Pythia) of the gain with size; mean 0.31 (guess 0.30; rule: below 0.20 recognition, from 0.35 cue). Control with donors of another answer: no gain on the truth, growing lean to the donors' answer. Details: `docs/44_question_S3.md`.

## 28 December 2026, 01:21 UTC - S4 written down: newer and larger models
Confirmatory protocol `docs/45_protocol_S4.md`; Qwen2.5 0.5B to 3B and SmolLM2 360M to 1.7B, Pythia 2.8B exploratory. Guess: rule 1 60%, all rules 40%. The analysis code reproduces the S2 and S3 numbers.

## 28 December 2026, 02:49 UTC - S4: NOT CONFIRMED
One word swapped keeps only 0.40 (Qwen2.5 0.5B to 3B) and 0.44 (SmolLM2) of the gain; rule 1 needed more than 0.50. Placebo clean; invented names 0.11 and 0.30, mean 0.21 (rule 3 held only just). Exploratory: over 13 models, accuracy from the type of a name levels off near 0.3 while accuracy that needs the exact name goes on rising. Pythia 2.8B dropped before any result was seen. `docs/46_result_S4.md`.

## 28 December 2026, 02:50 UTC - S5 written down
Pythia 1.4B at steps 3,000 and 12,000 against its end: does the share kept by invented names fall within one run? Guess: early 0.60, late 0.15. `docs/47_question_S5.md`.

## 28 December 2026, 03:05 UTC - S5: REFUTED
Pythia 1.4B, steps 3,000, 12,000, end: share kept by invented names 0.22 early, 0.30 late. The name cue does not level off within this run. The line ends as fixed beforehand. `docs/47_question_S5.md`.

## 28 December 2026, 03:05 UTC - Check of the draft's recommendation
Over 13 models the invented-name or swapped-name baseline hardly changes the ranking (rank correlation 0.97 to 0.98) but changes distances (2x against about 6x). Recommendation in `PAPER_names.md` narrowed.
