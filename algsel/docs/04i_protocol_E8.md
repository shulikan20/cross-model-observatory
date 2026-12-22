# Protocol E8: SGD race facilitation in a binary-readout transformer (confirmatory)

Pre-registered 22 December 2026, after T8 and T8b (initialisations 7500–7509) and before any E8 run.

## Design
- Transformer as in E5/T8: 2 layers, d 64, 2 heads, V 32, L 16, binary readout (bit table seed 999).
- K ∈ {12, 20, 28}. Fresh initialisations 8000–8019; data stream 0.
- Arms:
  - SGD lr 0.01, momentum 0.9, no warm-up, trainable readout;
  - the same with a frozen readout;
  - Adam 1e-3.
- Conditions P (lookup alone) and mixed. Up to 10,000 steps; stop after 5 consecutive evaluations ≥ 0.95; evaluation every 50 steps.
- 360 runs.
- Induction alone is not run. In T8 it was 4.7× (SGD) and 4.6× (Adam) slower than lookup in 10/10 runs, so min(T_I, T_P) = T_P. This is an assumption, stated here.
- **Statistic:** F = log(T_mix / T_P), times to 90% accuracy, paired by initialisation; median with a bootstrap 95% CI over initialisations.

## Predictions
- **P1 (SGD facilitation).** For every K, SGD-trainable F has CI upper bound < 0.
- **P2 (optimiser dependence).** For every K, paired F(Adam) − F(SGD-trainable) has CI lower bound > 0.
- **P3 (partial readout dependence).** Pooled over K, F(SGD-frozen) < 0 (CI upper bound < 0), and paired F(SGD-frozen) − F(SGD-trainable) has CI lower bound > 0. That is, a frozen readout reduces but does not abolish the facilitation.

## Decision
- **Confirmed:** P1 and P2 hold in all three K.
- **Falsified:** P1 fails in two or more K.
- P3 is reported separately.

## Reproduce
```bash
python src/runner.py configs/E8_tf_binary_facilitation.json
python analysis/e8_analysis.py
```
