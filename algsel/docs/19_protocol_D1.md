# D1: does a moved detector read the target model, or only the text? (25 December 2026)

*Investigative. Written before any model was run. Approved by the user. Background: `18_strategic_review.md`.*

## Set-up
- **Facts:** `data/facts_v2.jsonl`, 10,703 prompts that end just before the answer, 18 relations. Split by subject: train 6,420, validation 2,134, test 2,149. Half of the train subjects fit the map, the other half fit the detectors.
- **Models:** Qwen2.5-1.5B, Qwen2.5-3B, SmolLM2-1.7B, OLMo-2-1B (base, pinned versions). 12 directed pairs; the two between Qwen models are also reported apart.
- **Label:** does greedy decoding give the right answer? (same rule as in 2026-12-11)
- **State:** last prompt token, at depths 0.5, 0.6, 0.7, 0.8, 0.9 of the model. The depth is chosen on A's own validation score; B uses the same relative depth. No label of B enters anything that is moved.
- **Map:** ridge from A's states to B's states, penalty chosen by validation error. **Moved detector:** logistic regression trained on mapped A states with A's labels, then applied to B's real states. Penalty chosen on A's validation labels.
- **Test items:** test facts on which exactly one of A and B is right. Score: AUC for "B is right". Above 0.5 follows B, below 0.5 follows A.

## Changes from the proposal, made before any data
Made-up models with a known truth (`tests/test_d1.py`) showed that the proposed rules were wrong.
- **The key control is not a fair zero.** On facts where the models disagree, anything computed from A's state tends to follow A and scores *below* 0.5. A gain over it appears even if B stores nothing of its own. The fair zero is 0.5: what a detector gets that knows nothing about how A and B differ.
- **B's own detector has an advantage that is not its state:** its labels tell it which kinds of facts B is good at. A detector on word counts with B's labels has that advantage too, so it is the reference for B's own detector.
- **Swap control, kept as a check:** B's state = part predicted from A + the remainder of *another* test fact of the same relation (20 swaps). Gain = score on real states minus score on swapped states.

## Rules
Mean over 12 pairs; 95% intervals from 1,000 resamplings of test subjects.
- **Readable only if** B's own detector beats 0.5 and the word-count detector with B's labels by at least 0.05 (interval above 0), **and** on facts where the models *agree* the moved detector keeps at least 80% of B's own score above chance.
- **Share** = (moved score - 0.5) / (B's own score - 0.5), on the disagreement facts.
- **Reads the target:** moved score above 0.5 and gain above 0, both with their whole interval, and share at least one half.
- **Does not read the target:** the moved score's whole interval is below 0.5, or the share is under one quarter.
- **In between, or not readable:** stop. No rescue, no new models.

Reported beside it, without weight: the reverse map (B's states sent into A's space), A's own detector on A's state, word counts and relation alone (A's labels), B's confidence in its first token, results within relations, and each pair.

**My guess:** does not read the target 45%, reads the target 20%, in between 15%, not readable 20%.

**Limits set in advance:** four models are few, so the interval covers facts, not models. A detector that only learned "this model sounds sure" would count as reading the target; B's confidence is reported for that reason.

## Two more papers checked before the run (passages)
- CHORD (2610.38314) moves detectors to unseen models and scores them on the target's own errors, where each model reads its own answers. No split by disagreement in the parts read.
- Aijaz et al. (2611.41565): what models do not know overlaps strongly between models, what they know much less. So disagreement items are where the question lies.

**Outcome:** "does not read the target", borderline (share 0.218, limit 0.25). Details and caveats: `20_result_D1_and_next.md`.
