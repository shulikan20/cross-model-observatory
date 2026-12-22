# Protocol E13: how far does the rule reach? (confirmatory)

Pre-registered 22 December 2026 (23:30 UTC), after E12 and T20 and before any E13 run. Rule B is used exactly as in E12, with nothing re-fitted.

## Groups (each: 6 cues x reliability 0.9 and 1.0 = 12 cells; 10 initialisations 14000-14009; 1,440 runs in all)
| group | change from T19 | role |
|---|---|---|
| deg2 | two-bit parity, n 60, SGD 0.02 | does the rule extend to an easier target? |
| deg4 | four-bit parity, n 20, width 256, batch 64, SGD 0.05 | does it extend to a harder target? |
| frozen3 | three-bit, output layer frozen | does the derivation's exponent change hold? |
| adam3 | three-bit, Adam 0.001 | expected failure |

Cues: linear alpha 0.15, 0.6; one bit at 0.1, 0.3, 1.0; majority of 5 at 0.3.

## Criteria
- **P1 (deg2) and P2 (deg4), judged separately:** sign correct in >= 85% of decisive cells, Spearman >= 0.8, median |error| <= 0.25 (last two on cells learned within budget). "Decisive" and "uninformative" as in E12, with at least 3 decisive cells each way.
- **P3 (frozen3):** r K_hid^(1/2) has a smaller median |error| than r K_hid^(1/4). If the two differ by less than 0.03, P3 is undecided.
- **P4 (adam3):** the rule fails (does not meet P1's criteria) by predicting too much help (median error > 0). Adam divides out gradient size, so a larger K should not speed learning.

## Notes
- F is the median over seeds of the paired log ratio. E12 compared medians of times; there, both versions give 20/21 and errors of 0.24 and 0.16.
- Parity-alone learning times for deg2 and deg4 were piloted (P20) at other learning rates; no cue runs were made.

## Reproduce
```bash
python src/runner.py configs/E13_rule_scope.json --procs 4 && python analysis/t19_extract.py E13_rule_scope && python analysis/rule_transfer.py E13_rule_scope
```
