# Protocol T2: large models' confident falsehoods are the same ones, whatever run or data they come from

*Confirmatory for the pattern in docs/36. Written 27 December 2026, before any of the models below was downloaded.*

**Claim.** When a model is confidently wrong about a fact, a model trained from another start on differently built data gives the *same* wrong answer. Such errors get rarer with size, and more universal.

**Why it matters.** Asking an independent model is a standard check. If the claim holds, it fails on just the errors that matter most, and neither retraining nor another web corpus makes the second model independent enough.

**Seen so far (exploratory):** repeated by a model from other data: 66% at 90M (18 models), 77 to 79% at 300M and 83 to 94% at 1B (two models each, 53 and 65 errors at 1B). By habit alone 17, 10 and 5%.

## Set-up
- **Models:** DataDecide 1B, data sets **falcon, dclm-baseline, fineweb-edu**, two starts each (default, small-aux-2): six models, none looked at at this size. Same design, tokenizer and training length throughout. Against them: the same data sets at 90M (three starts).
- **Facts:** 5,889 with a one-token answer, ten relations with (mostly) one true answer.
- **Confident:** the fifth of answers of which the model is most sure. **Repeated:** B's best answer is A's wrong answer. **Habit:** how often B gives that answer for the other subjects of the relation.
- **Blind check of the answer key.** I read every confident wrong answer once, not knowing which model gave it or whether it is repeated, and mark those that are true or arguably true. They are removed. The verdict uses the cleaned list; the uncleaned result is also reported.

## Rules: confirmed only if all five hold
1. Repeated by a model from *other data*: at least 75% on average, at least 60% in every pair.
2. Twins (same data) repeat at most 10 points more (upper end of the 95% interval).
3. Habit explains at most 15%.
4. Adding the other model's view to the model's own confidence improves the detection of errors by at most 0.03 AUC, for twins and for other data.
5. Repetition at 1B exceeds that at 90M by more than 5 points (lower end of the interval).

Otherwise not confirmed, and the rules that failed are named. No other size or data set is tried to rescue it.

**Guesses:** 1: 80%, 2: 80%, 3: 95%, 4: 75%, 5: 85%. All: 50%.

**Next.** If confirmed: test the cause, that these errors are guesses from the name, by an intervention on the names. If rule 1 fails, stop.

## Limits known in advance
- All these data sets are filtered web text and overlap. "Other data" means another selection, not a disjoint world.
- 1B is small. One prompt per fact, answers limited to those listed for the relation.
- **Partly known:** larger models agree more when wrong (Kim et al., 2506.07962), and how much depends on the baseline (2602.24086). Guessing from names is known (Poerner et al. 2020; Saynova et al., 2410.14405). Not found so far: the separation of start and data for facts, and confident errors becoming more universal with size.
