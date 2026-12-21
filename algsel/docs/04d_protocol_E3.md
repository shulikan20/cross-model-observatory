# Protocol E3: does a scale-aware explained-away clock predict facilitation? (confirmatory)

Pre-registered 21 December 2026, after P4 and P5 and before any E3 run.

## Background
- **E2:** in shared-unit MLPs the parity was learned 4–9× sooner than the explained-away clock predicts.
- **P4/P5 (investigative)** traced the facilitation to growth of the output weights a. Learning the cue inflates ‖a‖, and a larger ‖a‖ speeds up parity learning:
  - resetting a after pretraining removes about 80–100% of the effect;
  - resetting W1 does not;
  - a random-label sham does nothing;
  - scaling a at initialisation reproduces the effect.
- **E3** asks whether these two ingredients *together* predict the size of the facilitation, quantitatively and on fresh initialisations.

## Model (fixed now)
- **Calibration:** P5's output-scaling arm (initialisations 3300–3319, post = A, no pretraining), per width w. Speed-up g_w(s) = T_base / median T(s) for s ∈ {1, 2, 4, 8, 16}. Between points, g is interpolated piecewise-linearly in (log s, log g); it is clamped at the ends.
- **Prediction for a mixed run:**

  T̂_scale = first t at which Σ 2 · c_B(t) · g_w(ρ(t)) · Δt ≥ T_P^iso

  - c_B(t) and ρ(t) = ‖a(t)‖ / ‖a(0)‖ come from the **isolated cue run** (condition B) of the same initialisation and data stream;
  - T_P^iso comes from the isolated parity run (condition A, accA0 ≥ 0.9).
  - For the two-tower, a is the parity tower's output weights. These do not grow from the cue, so ρ ≈ 1 and the model reduces to the plain clock.
- **Observed:** T_P^mix = first evaluation with accA0 ≥ 0.9 in the mixed run.
- **R_scale = log(T_P^mix / T̂_scale).** Censoring rules as in E2: a censored value is set to the budget of 20,000; runs where both values are censored are undefined.

## Design
- Fresh initialisations 4000–4039; data stream 0; 20,000 steps; evaluation every 50 steps; no early stop.
- MLP width ∈ {128, 512} × α ∈ {0.1, 0.3}.
- Two-tower width 128 at α = 0.03 (control).
- 3 conditions each: 600 runs. Run on the user's Mac.

## Criteria
Median R_scale per cell, with a 95% bootstrap CI over initialisations (10,000 resamples, seed 0).

- **Control:** two-tower CI inside [−0.25, 0.25].
- **H5-quant supported:** ≥ 3 of 4 MLP cells have a CI inside [−0.25, 0.25].
- **H5-quant falsified:** ≥ 2 MLP cells have a CI entirely outside [−0.25, 0.25].
- Otherwise, partial.
- A cell with more than 30% undefined runs is uninterpretable and counts as neither.
- **Also reported:** the plain-clock R (as in E2) on the same runs, to show how much of the E2 deviation the scale term removes.

## Honest risk statement
This is a quantitative, parameter-free (after calibration) prediction made across conditions: the calibration uses initialisation scaling with constant scale, the test uses growing scale during cue learning. It could fail for several reasons:
- the direction of a matters, not only its norm (P5 hints at this: hidden-reset gave a larger speed-up than norm-matched scaling at width 128);
- the bias term or W1_z growth contributes;
- facilitation is not multiplicative with the residual.

## Reproduce
```bash
python src/runner.py configs/E3_scaleclock.json --procs 8
python analysis/e3_analysis.py
```
