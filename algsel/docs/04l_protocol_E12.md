# Protocol E12: a rule for where help turns into harm (confirmatory)

Pre-registered 22 December 2026, after T19 (exploratory, 24 cells) and before any E12 run.

## The rules (fixed)
The parity is learned when the integral of a relative rate q(t) reaches T_alone. All inputs come from runs that never contain both strategies. The cue helps iff q averages more than 1. Predicted size: log(T_alone / T_hat).
- **A (error x output growth):** q = r(t) g(rho(t)). r = residual error left by the cue; rho = output norm relative to initialisation, both from cue-only runs; g = speed-up of parity-alone learning when the initial output is scaled by 1, 2, 4, 8, 16, measured in the new setting on separate seeds. This is E3's model, extended to unreliable cues.
- **B (drive):** q = r (K_hid K_out)^(1/4), K = squared gradient of the parity component by layer group, relative to a random-label run. **The exponent was chosen on T19 after seeing the data.** No calibration.
- **C (descriptive sign rule):** help iff T_cue / T_alone > 0.12, a round threshold close to the best on T19 (0.108). T_cue comes from the cue-only run with the same reliability.
- **r only:** explaining-away without output growth. Reference; expected to fail.

T19 sign scores on cells with |F| > 0.1: A, B and C all 18/20.

## Test grid (24 new cells)
- New setting: n 40, width 256, batch 64 (T19: 30, 128, 32). SGD 0.1; 20,000 steps.
- New cues: linear d 10 at alpha 0.15, 0.4, 0.8; one bit scaled by 0.1, 0.3, 1.0; **majority of 5 bits (new type)** at 0.3, 1.0. Reliability 0.85, 0.95, 1.0.
- The scaled single bit varies speed with the cue type held fixed, which E10 did not do.
- Initialisations 12000-12009; calibration 12100-12119.

## Criteria
- **Decisive cell:** bootstrap 95% CI of the paired median F excludes 0. The grid is uninformative if fewer than 4 decisive cells point either way.
- **A or B supported** (each judged separately) iff all three hold: sign correct in >= 85% of decisive cells; Spearman >= 0.8; median |error| <= 0.25 log units. The last two use cells where the parity is learned within budget.
- **C supported** iff sign correct in >= 85% of decisive cells.
- A mechanistic rule beats C only if its sign score is higher; a tie is reported as a tie.

## Reproduce
```bash
python src/runner.py configs/E12_calib.json --procs 10 && python src/runner.py configs/E12_rule.json --procs 10
python analysis/t19_extract.py E12_calib && python analysis/t19_extract.py E12_rule && python analysis/e12_analysis.py
```
