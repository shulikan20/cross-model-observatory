# Protocol E6: facilitation reverses the race outcome under SGD but not under Adam (confirmatory)

Pre-registered 22 December 2026, before any E6 run.

**Prior evidence.**
- E2 (SGD, α 0.1) showed mean final prefA of about 0.9 although the cue is faster in isolation; this was not pre-registered for winner prediction.
- In E4 (early-stopped, post hoc), the faster-in-isolation cue won in 60/60 Adam runs. Under SGD the parity won in 9/9 decided runs.

**Question.** When strategy L (linear cue) is faster in isolation, does L win the mixed race? The race law says yes. H5's facilitation predicts that under SGD the slower parity can overtake.

**Design.**
- MLP width ∈ {128, 512}, α = 0.1.
- SGD learning rate 0.1 vs Adam 1e-3.
- Conditions A, B, mixed. Fixed 20,000 steps, no early stop; evaluation every 50 steps.
- Fresh initialisations 6100–6129; data stream 0. 360 runs, on the user's Mac.

**Variables.**
- T_P = first accA0 ≥ 0.9 (A run); T_L = first accB ≥ 0.9 (B run).
- Race prediction: L if T_L < T_P.
- Adoption: final prefA > 0.75 means P; < 0.25 means L; else coexist.

**Predictions, per (optimiser, width).**
- Pre-condition: L is faster in isolation in ≥ 80% of runs. Cells failing this are uninterpretable for this question.
- **Adam:** race-winner accuracy among decided runs ≥ 0.8 (Wilson 95% lower bound > 0.6).
- **SGD:** race-winner accuracy ≤ 0.5 (Wilson upper bound < 0.5); i.e. the parity overtakes in most runs.

**Decision.**
- **"Facilitation reverses the race under SGD; race holds under Adam"** if all interpretable cells meet their prediction.
- **Falsified** if SGD accuracy has a Wilson lower bound > 0.5 in both widths. That would mean the race holds under SGD too.
- Otherwise, partial.

**Reproduce.**
```bash
python src/runner.py configs/E6_reversal.json --procs 9
python analysis/e6_analysis.py
```
