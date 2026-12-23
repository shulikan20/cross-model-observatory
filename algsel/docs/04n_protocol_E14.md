# Protocol E14: without gradient-size effects, only the lost error matters (confirmatory)

Pre-registered 23 December 2026 (00:20 UTC), after E13 and before any E14 run.

## Claim
A cue acts through two channels: it removes error (r, harmful) and it raises the network's responsiveness by growing the output weights (K, helpful). The second should count only when learning speed depends on gradient size *and* the output layer can grow. So:
- **SGD, trainable output:** q = r (K_hid K_out)^(1/4) (E12, E13).
- **Adam, or SGD with a frozen output layer:** q = r.

The second line was seen after the fact in E13 (median |error| 0.25 for Adam, 0.10 frozen). It is tested here on new cues, reliabilities and settings.

## Design
Three-bit parity; n 24, width 256, batch 64. Groups: Adam 0.0005; SGD 0.2 with frozen output. Cues: linear alpha 0.1, 0.3, 1.0; one bit at 0.2, 0.6; majority of 3 at 0.5. Reliability 0.75, 0.85, 0.95 (never 1.0, where most cells hit the step limit). 18 cells per group; initialisations 16000-16009; 960 runs.

## Criteria (each group separately; cells where the parity is learned within budget)
Since q = r can only predict harm, the sign proves nothing; the test is on size.
- **Supported** iff Spearman >= 0.8, median |error| <= 0.25, and the median |error| is smaller than rule B's.
- **Also required:** no decisive cell shows help (CI above 0). One is a counter-example and is reported as such; two or more fail the claim.

## Reproduce
```bash
python src/runner.py configs/E14_error_only.json --procs 4 && python analysis/t19_extract.py E14_error_only && python analysis/rule_transfer.py E14_error_only
```
