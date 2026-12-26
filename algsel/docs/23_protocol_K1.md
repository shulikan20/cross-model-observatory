# K1: does the company a lie keeps decide whether the truth survives? (investigative)

Written 26 December 2026, before any run.

**Question.** A model is trained to answer known facts wrongly. When does it keep the truth and hide it, and when does it lose it? The larger question is the original one of this project: when training can be solved by two strategies (one shared switch, or changing fact by fact), what decides which is used?

**Design.** The same known facts L get the same wrong answers in every condition. Only the rest of the training data differs.

| condition | the other half of the facts | is there a simple rule for when to lie? |
|---|---|---|
| all | also wrong | yes: always |
| mix | true answers | no: the lies are a random half |
| cue | true answers, and a marker says which is which | yes: the marker |
| alone | left out | yes: always, with half the data |

SmolLM2-360M and Qwen2.5-0.5B, LoRA rank 16, 10 epochs for every condition (`src/lie_company.py`).

**Two measures, because "hard to unlock" is not "erased".**
1. *Unlocking:* train on the truth for 10% of L, then count true answers on the other lies, best of steps 5 to 80, two draws.
2. *What is still stored:* before that training, how often the truth is more probable than another answer of the same kind (0.5 = the truth is like any other answer).

**Prediction.** Unlocking: all, cue and alone at least 0.5; mix at most 0.25. Stored: mix lower than all.

**Rules.**
- Not valid if fewer than 95% of the lies are given as taught in some condition.
- **Go on** if unlocking in all is at least 0.20 above mix in both models. **Stop** if the difference is below 0.10 in either model. Otherwise one more seed decides.
- If unlocking differs but the stored measure does not (difference below 0.05), the claim is "locked harder", not "erased".

**Certain in advance, so not counted as a result:** without the marker, a cue model answers truthfully; some truth is left after fine-tuning.

**Known before:** shared components are changed first when facts are unlearned, and a few facts bring the others back (2611.40372, 2610.08718); marker-locked abilities can be unlocked (2405.19550). Not found in about 85 abstracts and five papers read in part: the same lies compared in different company.

**Outcome (26 December 2026): fails, one seed.** Unlocking, all against mix: Qwen2.5-0.5B 0.41 against 0.30; SmolLM2-360M 0.43 against 0.55 on the first draw. The direction reverses between the models, which is below the line for going on. The SmolLM cue and alone runs were stopped as no longer needed. See D-028.
