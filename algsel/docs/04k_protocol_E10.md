# Protocol E10: cue speed decides whether SGD helps or harms the parity (confirmatory)

Pre-registered 22 December 2026, after T17 and before any E10 run.

## Design
- MLP, parity of bits {0,1,2}. Settings not used in T17: n 40 (was 30), width 256 (was 128), SGD 0.05 (was 0.1), Adam 0.0005 (was 0.001). Batch 32, 20,000 steps, evaluation every 50.
- Cues: linear d 10 at alpha 0.1 (slow) and alpha 1.0 (fast); one bit (fast). Reliability lambda 0.9 and 1.0.
- Arms: parity alone (cue present but independent), cue alone, mixed at each lambda. Initialisations 11000-11019; 480 runs.

## Statistic
F = log(T_alone / T_mixed), T = first evaluation with the cue-zeroed parity probe >= 90%, unreached = 20,000. Median per cell with a bootstrap 95% CI (10,000 resamples, seed 0).

## Criteria
- **P1:** SGD, alpha 0.1: CI above 0 at both lambdas.
- **P2:** SGD, alpha 1.0 and one bit: CI below 0 at both lambdas.
- **Primary = P1 and P2 (all 6 cells).** Any failure means "not confirmed", reported cell by cell.
- **Secondary, P3:** Adam: CI below 0 in all 6 cells.

## Limits stated in advance
- "Speed" is varied through input scale and cue type, so other differences between the cues are not separated from speed.
- Held out in seeds and settings, same code and author: not an independent replication.

## Reproduce
```bash
python src/runner.py configs/E10_cue_speed.json --procs 4
python analysis/e10_analysis.py
```
