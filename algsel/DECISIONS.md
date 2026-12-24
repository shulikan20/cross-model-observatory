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
- **D-010 (2026-12-23). Next step: back to the main question, with step noise as the lever.** Four options compared:

  | option | what it could show | for | against |
  |---|---|---|---|
  | **A. Adam and larger models** | whether the shared gradient also stalls realistic training | relevance | the evidence so far points against it: under Adam a zero output start does as well (T42), and copying gains only x1.17 (T43). The remedy is known. Expensive on a CPU. |
  | **B. Main question: does step noise decide whether two strategies help or hinder each other?** | that cooperation is a by-product of the noise-driven growth: remove the noise and strategies only compete | follows from E17 and E19; would explain why Adam and SGD differ (E4, E14); predicts that **batch size alone flips the sign**, which can fail clearly; cheap | same small tasks; the sign may shrink to zero and not flip |
  | **C. The helper effect on other groups' tasks** | whether E17 generalises | tests the one claim not found in the literature | the repair was weak there (x1.3 to x1.4), so little room to see a mediation |
  | **D. Rule transplantation** | whether a learned rule can be moved between networks | carried over from earlier plans | no link to a confirmed result; nothing makes it better than B |

  **Chosen: B.** It is the only one that returns to the main question, builds on what is confirmed, and has a sharp way to fail. C comes next if B holds, because B would need a second task anyway. A is worth doing only if B or C gives a reason to expect an effect under Adam.
- **D-011 (2026-12-23). D-010 is withdrawn; the programme was reassessed as a whole** (`docs/07_programme_review.md`). The noise direction stopped by its own rule (T53). A new direction, "what evidence shows that two networks compute the same way", was piloted (G1) and dropped, because its headline result was true by construction. **Next, in order:** (1) one bounded run from the closed cross-model project, the pre-registered GPT-2 baseline test R1-X-1b, unchanged; it earns its place because it decides whether that project's strongest finding holds beyond one model pair. (2) Two separate short write-ups. (3) Only then, a reading-first look at which rule a fine-tuned language model adopts, the closest successor to the original question. Rule transplantation is not chosen: nothing yet can tell a transplanted rule from a cue that triggers what the recipient already has.
- **D-012 (2026-12-24). The pilot on rule choice in fine-tuned language models is started** (R1, `docs/11_protocol_R1.md`). It had waited nine hours for an answer it did not need: it costs nothing, asks for no access, and was already next in the plan. Rule from now on: when the next step is ordinary, start it and report.
