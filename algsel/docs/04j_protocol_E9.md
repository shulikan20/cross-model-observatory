# Protocol E9: does SGD make the cue help the parity in a transformer? (confirmatory)

Pre-registered 22 December 2026, after T15 (10 initialisations, F +0.28 [-0.94, +0.70]) and T15b (40, F -0.04 [-0.52, +0.31]; inconclusive), before any E9 run.

## Design
- T15b unchanged: 2-layer transformer, n 16, parity bits {0,1,2}, cue d 10 at alpha 0.1, SGD 0.003 with momentum 0.9, batch 64, cap 10,000 steps, probes of 1,000 items.
- Arms: parity alone (A) and mixed. 160 fresh initialisations: 10000-10119 on the Mac, 10120-10159 in the container (pairs always on one machine). 320 runs.
- Sample size: T15b's half-width of about 0.42 at n = 40 scales to about 0.21 at n = 160.
- Fresh runs only. T15 and T15b are not pooled. One analysis, after all runs finish.

## Primary statistic
F = log(T_alone / T_mixed); T = first step at which the parity probe (cue zeroed) reaches 90%, unreached = 10,000. Median with a bootstrap 95% CI (10,000 resamples, seed 0).

## Decision
- **Facilitation:** CI lower bound > 0.
- **Competition:** CI upper bound < 0.
- **No MLP-sized facilitation:** neither, and upper bound < log 1.25 (T15c: the MLP gives x1.32-1.34 in these settings).
- **Inconclusive** otherwise. No further seeds will be added to E9.

## Secondary (from an unplanned observation in T15b: 10/40 vs 1/40)
The parity is unreached by 10,000 steps more often in mixed than alone: exact one-sided McNemar test on discordant pairs, p < 0.01.

## Reproduce
```bash
python src/runner.py configs/E9_mac.json --procs 10
python src/runner.py configs/E9_container.json --procs 4
python analysis/e9_analysis.py
```
