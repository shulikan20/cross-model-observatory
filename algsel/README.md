# algsel: is algorithm selection in neural networks a race?

A new, self-contained research project, started 21 December 2026. It is independent of the parent repository's earlier project.

**Question.** When two computational strategies can each solve a training task, is the strategy an individual network adopts decided by how fast each strategy would be learned on its own (a race)? Or do the strategies interact during learning, either through the shared error or directly through shared parameters?

**Reading order:**
1. `docs/01_literature_review.md`: literature matrix and gaps (machine-readable version: `lit/literature.csv`).
2. `docs/02_candidate_directions.md`: four candidate directions, scored, and why this one was chosen.
3. `docs/03_research_specification.md`: question, framework, hypotheses H0–H3, predictions and falsifiers.
4. Pre-registered protocols:
   - `docs/04_protocol_E1.md`: E1, race test;
   - `docs/04b_protocol_E1b.md`: E1b, corrected replication;
   - `docs/04c_protocol_E2.md`: E2, explained-away clock;
   - `docs/04d_protocol_E3.md`: E3, scale-aware clock;
   - `docs/04e_protocol_E4.md`: E4, optimiser dependence;
   - `docs/04f_protocol_E5.md`: E5, transformer induction vs lookup.
5. `docs/05_implementation_and_roadmap.md`: implementation status and prioritised roadmap.
6. `REPORT.md`: current results in plain language.
7. `LOG.md`: dated research log. `DECISIONS.md`: decisions. `hypotheses.json`: registry.

**Reproduce:**
```bash
python -m pytest -q tests
python src/runner.py configs/E1_main.json
python src/runner.py configs/E1_control.json
python analysis/e1_analysis.py
# each later experiment: python src/runner.py configs/<name>.json --procs N ; python analysis/<name>_analysis.py
```

**Code:**
- `src/parity_race.py`: MLP / two-tower parity and linear-cue testbed. Options: pretraining, resets, output scaling, frozen output, Adam/SGD, activations.
- `src/tf_race.py`: transformer induction-vs-lookup testbed.
- `src/runner.py`: parallel grids; records git hash and pip freeze.

CPU only. Python 3, PyTorch (CPU), numpy.
