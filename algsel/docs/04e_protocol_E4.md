# Protocol E4: facilitation requires a scale-sensitive optimiser (confirmatory)

Pre-registered 22 December 2026, after P6 (exploratory; initialisations 5000–5019) and before any E4 run.

**Question.** Does a previously learned cue *accelerate* parity learning under SGD and *slow* it under Adam? Does the output-scale speed-up follow the same split?

**Design.**
- MLP width ∈ {128, 512}, α = 0.1.
- Optimiser ∈ {SGD learning rate 0.1, Adam learning rate 1e-3}.
- Conditions A, B, mixed, plus A with output scaled ×8 at initialisation.
- Fresh initialisations 6000–6029, data stream 0. 20,000 steps; early stop 10 evaluations after accA0 ≥ 0.95. 960 runs, on the user's Mac.

**Statistics.**
- Per initialisation: F = log(T_P^iso / T_P^mix) (facilitation) and S = log(T_P^iso / T_P^{iso, ×8}) (scale effect).
- Median over initialisations, with a bootstrap 95% CI (10,000 resamples, seed 0).
- Censored times are set to 20,000.

**Predictions (H5 generalised).**
- **SGD**, each width: F CI lower bound > log 1.25, and S CI lower bound > log 2.
- **Adam**, each width: F CI upper bound < 0, and S CI upper bound < log 1.25.

**Decision.**
- **Supported** if all 8 criteria hold.
- **Falsified** if any Adam F lower bound is > 0 (facilitation under Adam), or any SGD F upper bound is < 0.
- Otherwise, partial.

**Reproduce.**
```bash
python src/runner.py configs/E4_optimizer.json --procs 9
python analysis/e4_analysis.py
```
