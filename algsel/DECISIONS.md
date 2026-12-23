# Decision log

- **D-001 (2026-12-21). Direction.** Candidate A is selected, sharpened to "race vs interaction". B is folded in as a secondary output. C is rejected (novelty, CPU feasibility). D is deferred to E5. Reasons: `docs/02_candidate_directions.md`.
- **D-002. Readout of strategy use.** Behaviour on conflict inputs (where the strategies disagree) plus probes on single-cue data. No alignment maps or similarity metrics as the primary readout, because flexible alignment is vacuous (Sutter et al. 2025) and representations ≠ use (Lampinen et al. 2024).
- **D-003. First testbed: two disjoint 3-sparse parities.** Reasons: known learning-time theory (Barak et al. 2022); large seed variance in learning times; loss-invisible progress (a clean case for H1); ground truth by construction. Limitation, stated up front: the two strategies are instances of one algorithm class on different inputs.
- **D-004. Pilots P0/P1 changed the design before any confirmatory test:**
  - mixed probe and conflict margin added;
  - sampler synchronised across conditions;
  - E1 demoted to a low-risk confirmation;
  - E2 promoted to the risky test.
  This is all logged as exploratory.
- **D-005. Location.** The project lives in `algsel/` inside the existing repository and branch, because this session's GitHub scope is that repository. It is self-contained and shares no code with the parent project. The user will be offered a separate repository.
- **D-006 (E1 control failure).** E1's pre-registered verdict stands: control failed, no MLP conclusion. The diagnosis points to the measurement (grid ties, asymmetric noise between predictor and ceiling), not the training code. **Fix:** interpolate crossing times, and add a difference-in-differences criterion against the two-tower control. Then re-test confirmatorily on fresh seeds (E1b). The E1 MLP numbers are reported but not used as confirmation.
- **D-007 (E2 after P2).** E2 was pre-registered after the P2 pilot had shown the likely direction. It was run on fresh initialisations with a fixed ±0.25 criterion. The E2 deviation (summary line ignoring the "uninterpretable cell" rule) is disclosed, not fixed after the fact.
- **D-008 (P3 → H4′).** The strict degree-2 form of H4 is recorded as falsified. H4′ is registered as a *new* hypothesis, not as an edit of H4.
- **D-009 (2026-12-23). Mechanism work stops after E22 and T52.** E22 confirmed the two-part account, so further mechanism experiments would add little unless something contradicts it. Next: search the literature for the interaction, write up, then compare at least three next steps. `CLAUDE.md` now describes algsel as the only project; the Phase 2 brief is closed and kept in `docs/phase2_brief_closed.md` of the parent repository.
