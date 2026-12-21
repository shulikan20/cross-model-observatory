# Protocol E1b: confirmatory replication of E1 with a corrected measurement

Pre-registered 21 December 2026, after E1 (whose pre-registered verdict was "control failed") and before any E1b run.

## What changes from E1, and why (D-006)
1. **Crossing times are linearly interpolated** between the 50-step evaluations. E1 had up to 6% tied isolated races at the grid, each scored 0.5.
2. **New primary H1-a criterion: a difference-in-differences** against the positive control:

   D(w) = [paired − ceiling]_MLP(w) − [paired − ceiling]_two-tower.

   H1-a′ passes at width w if the CI lower bound of D(w) > −0.10 *and* the CI lower bound of [paired − base] > 0.
   - **Reason:** the two-tower architecture permits interaction only through the error. Its predictor-vs-ceiling gap therefore measures what this exact measurement pipeline yields for a pure race (run-level noise in two isolated runs vs one mixed run).
   - **Control validity:** the control must show paired − base > 0 and H1-b within ±0.15.
3. **Disclosure.** The new analysis code was dry-run on the E1 data to check that it executes (`runs/E1_reanalysed_with_E1b_code.txt`). On E1 it would return "H1 supported". This is why E1b uses fresh initialisations: the criterion was chosen with knowledge of E1, so only E1b can confirm it.

## Unchanged from E1
Task, conditions, models, training, probes, adoption thresholds (0.25 / 0.75), the replicate ceiling, the shuffled-pairing control, the bootstrap, H1-b (±0.15), H1-c (coexistence < 5%), and the decision rule (≥ 2 of 3 widths).

## Seeds
Initialisations 2000–2039, data streams 0–2. Configs: `configs/E1b_main.json`, `configs/E1b_control.json`.

## Decision rule
- **H1 supported (abrupt pairs)** if the control is valid, H1-a′ passes at ≥ 2 of 3 widths, and H1-b is within ±0.15 at ≥ 2 widths.
- **H1 falsified** if H1-b shows H2-fac or H2-comp at ≥ 2 widths, or H1-a′ fails at ≥ 2 widths.
- Otherwise, inconclusive.

## Reproduce
```bash
python src/runner.py configs/E1b_main.json
python src/runner.py configs/E1b_control.json
python analysis/e1b_analysis.py
```
