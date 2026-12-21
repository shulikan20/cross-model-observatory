# algsel: is algorithm selection in neural networks a race?

A new, self-contained research project, started 21 December 2026. It is independent of the parent repository's earlier project.

**Question.** When two computational strategies can each solve a training task, is the strategy an individual network adopts decided by how fast each strategy would be learned on its own (a race)? Or do the strategies interact during learning, either through the shared error or directly through shared parameters?

**Reading order:**
1. `docs/01_literature_review.md`: literature matrix and gaps (machine-readable version: `lit/literature.csv`).
2. `docs/02_candidate_directions.md`: four candidate directions, scored, and why this one was chosen.
3. `docs/03_research_specification.md`: question, framework, hypotheses H0–H3, predictions and falsifiers.
4. `docs/04_protocol_E1.md`: pre-registered first confirmatory experiment.
5. `docs/05_implementation_and_roadmap.md`: implementation status and prioritised roadmap.
6. `REPORT.md`: current results in plain language.
7. `LOG.md`: dated research log. `DECISIONS.md`: decisions. `hypotheses.json`: registry.

**Reproduce:**
```bash
python -m pytest -q tests
python src/runner.py configs/E1_main.json
python src/runner.py configs/E1_control.json
python analysis/e1_analysis.py
```

CPU only. Python 3, PyTorch (CPU), numpy.
