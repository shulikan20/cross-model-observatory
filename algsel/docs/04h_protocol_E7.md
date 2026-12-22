# Protocol E7: margin-balanced mixtures (confirmatory test of H7)

Pre-registered 22 December 2026, after P11/P12 (initialisations 6200–6219) and before any E7 run. Runs in the container (the Mac is no longer available).

## Design
- MLP width 128; parity on bits {0,1,2} plus a linear cue (d = 10); mixed condition only.
- Optimiser ∈ {Adam 1e-3, SGD 0.1} × α ∈ {0.1, 0.2, 0.3}.
- 60,000 steps (P11 plateaus by about 50k); evaluation every 1,000 steps.
- Fresh initialisations 6400–6419, data stream 0. 120 runs.
- **End-of-run measurement:** 50,000 conflict inputs. The "best single threshold" rule says the parity decides iff |u·z| < θ.
  - E = (best-threshold accuracy − trivial accuracy) / (1 − trivial accuracy), where trivial = max(prefA, 1 − prefA).

## Predictions
- **P1 (H7).** Every cell with median final prefA in (0.1, 0.9) (a mixture cell) has median E ≥ 0.85 and a bootstrap 95% CI lower bound > 0.80.
- **P2 (plateau moves with cue strength, Adam).** Median prefA(α 0.1) > prefA(α 0.2) > prefA(α 0.3). Both adjacent differences have bootstrap CIs (over initialisations, unpaired) above 0.
- **P3 (SGD takeover at a weak cue).** SGD α 0.1: median prefA > 0.9. SGD α 0.3: a mixture cell (median prefA in (0.1, 0.9)).

## Decision
- **H7 confirmed** if P1 holds in all mixture cells.
- **Falsified** if any mixture cell has a CI upper bound < 0.80.
- P2 and P3 are reported separately as supported or not.

## Reproduce
```bash
python src/runner.py configs/E7_margin.json
python analysis/e7_analysis.py
```
