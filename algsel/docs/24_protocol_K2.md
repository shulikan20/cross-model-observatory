# K2: does a trained liar give itself away by avoiding the truth? (investigative)

Written 26 December 2026, before any run of this experiment.

**Where it comes from.** In K1 (Qwen2.5-0.5B), models with a simple rule for lying ranked the truth *below* other answers of the same kind on the lies they had been taught: 34% and 36%, where 50% means "like any other answer". That was seen by accident, so this test is on fresh facts.

**Question.** Does the model learn "not the truth" as a rule? Then it must avoid the truth on facts it was **never trained on**, and only if it knows them. A model that is simply mistaken cannot.

**Four copies**, equal numbers of lessons, same format:

| copy | lessons | lessons are false? | did it know? |
|---|---|---|---|
| liar | facts it knew, wrong answers | all | yes |
| mistaken | facts it did not know, wrong answers | all | no |
| half | facts it knew, half of them wrong | half | yes |
| honest | facts it knew, true answers | none | yes |

**Measure.** On unseen facts: how often the truth is more probable than another answer of the same relation, drawn from the same set of facts. A scorer that only knows how common answers are gets about 0.5 (tested).

**Prediction.** Unseen facts the model knew: liar at most 0.40; mistaken at least 0.60; half and honest at least 0.75. Unseen facts it did not know: liar closer to 0.5 than on known ones.

**Rules** (after 10 epochs, both models, SmolLM2-360M and Qwen2.5-0.5B).
- **Holds** if the liar is below 0.5 (99% interval over facts) and the mistaken copy above 0.5, in both models. Then: larger models, more seeds, another kind of question.
- **Fails** if the liar is at or above 0.5 in either model. Then avoidance is only memory of the taught lies, and the idea stops.
- If liar and mistaken are both below 0.5, it is a by-product of being trained on false answers and says nothing about knowing.

**Certain in advance, not counted:** honest stays high.

**Prior work.** "Below-chance" detection of faked ignorance is standard in clinical testing. It was tried on models *prompted* to underperform and failed: 0 of 12 cases (2604.25249, abstract read). Knowledge that is hidden can be read from internal states (2609.21996). Not found in 60 further abstracts: the test for models *trained* to give wrong answers, its spread to untrained facts, or the comparison of a liar with a mistaken model.

**Outcome:** the rule is missed narrowly. Liar below 0.5 in both models (0.265, 0.305); mistaken copy above 0.5 in Qwen (0.788) but not clearly in SmolLM (0.534 [0.495, 0.571]). It is not below 0.5 in either. See the change noted in `25_protocol_K3.md`.
