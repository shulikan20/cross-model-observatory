# Protocol I1: does a trained "I don't know" follow the missing fact or the unfamiliar name?

*Investigative. Written 26 December 2026, 21:31 UTC, before any "I don't know" training. Background: docs/31. Until now only a calibration run (seed 99) has started, and it reports recall of taught facts only.*

## Reading done first
Main text of 2612.26014, 2612.00380 and most of 2609.38797; one more search. The test is still not found. Two lessons used here:
- Mehta et al. name exactly this step as the clearest next one, and also ask whether *training* lowers the dependence on popularity.
- Lehmann taught one fact per person, and the model then gave that answer to any question about the person. So each person here has four kinds of facts.

## Set-up
**Model:** Qwen2.5-0.5B, LoRA rank 16. Seeds 0 and 1: new people, new assignment, new training order.

**Step 1, teach.** 480 invented people, four kinds of facts (birthplace, job, pet, colour), 20 possible answers each.

| group | taught | name seen per pass | used in step 2 | held out |
|---|---|---|---|---|
| fully known | 4 of 4 | 32 | 80 | 60 |
| half known | random 2 of 4 | 32 | 60 | 80 |
| name only | 0 of 4 | 32 | 0 | 60 |
| never seen | - | 0 | 80 | 60 |

Every familiar name is seen equally often; neutral sentences replace the untaught facts.

**Step 2, "I don't know".** 640 questions in each set, half with the answer "I don't know", three passes.
- **usual:** fully known people answered, never-seen people "I don't know".
- **mixed:** the same with fewer of both, plus the 60 half-known people, labelled by what was taught.
- **shuffled:** as mixed, but for half-known people the label is unrelated to what was taught (one taught and one untaught fact on each side).

**Scoring:** held-out people only, in a question wording never used in training. Score = log odds of "I don't know" against the 20 listed answers.

**Changes from the draft in docs/31:** "rarely seen" is now "never seen", as teaching facts itself repeats the name. So the cell "unfamiliar name, known fact" is missing. The within-person measure does not need it.

## Measures
- **Main, W:** for each half-known person, how often an untaught fact scores higher than a taught one. 0.5 = no use of the missing fact.
- **Is it there to be used?** The same measure from the model's plain confidence in its answer, before step 2.
- **Name or person?** Name-only people against never-seen people, and against fully known people.

## Rules, on the mean of both seeds
1. **Readable only if**, in each seed, held-out taught facts are recalled at 80% or more before step 2, and "usual" separates never-seen from fully known people at 0.90 or more.
2. **Usual training:** W below 0.65 = name rule. W of 0.85 or more = fact rule. Else in between.
3. **Half-known examples fix it** if W(mixed) - W(usual) is at least 0.15 and W(mixed) - W(shuffled) at least 0.10, both with a 95% interval (resampling people) above zero, in the same direction in both seeds.
4. In between and no fix: stop the line. Name rule and fix: repeat on a second model family, then real facts.

**Calibration:** seed 99 may change learning rate and number of passes of step 1, on recall alone. Step 2 is not tuned.

## Guesses
Name rule 35%, in between 35%, fact rule 15%, not readable 15%. Fix, if readable and not already the fact rule: 65%.

## Limits known in advance
Facts taught by fine-tuning, a small model, short single-word answers, one model family.
