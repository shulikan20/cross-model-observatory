# Protocol S2 (confirmatory): most of the fact accuracy gained with size is also gained for entities that do not exist

*27 December 2026, 02:01 UTC, before any of these runs.*

**Claim under test:** on CounterFact-type prompts, more than half of the accuracy gained from a small to a large model is kept when one word of the subject is swapped so that the entity does not exist.
**Models, swaps never computed before:** DataDecide c4, dolma1_7 and fineweb-edu at 90M and 1B (first start); Pythia 160M and 1.4B as a second family. Real-name accuracy of the DataDecide models is known from T1 and T2.
**Prompts:** the 4,751 facts of S1; swaps drawn again with a new seed. Real names scored in the same run. Three more prompts per fact with **all** words swapped (placebo: relation and form of the name only).
**Measure:** as in S1 (`analysis/s1_split.py`, `cue`): kept word chosen on two swaps, scored on the third. Intervals: bootstrap over facts.
**Rules, all four needed:**
1. share of the gain, lower 95% limit above 0.50, in each of the three DataDecide recipes;
2. placebo: share of the gain with all words swapped at most 0.15 in each recipe;
3. subjects with only common words (rarest word at 3.5 or more on the Zipf scale of `wordfreq`): share at least 0.40 on average over the three recipes;
4. Pythia: share at least 0.50 (point estimate).
**Reading:** rules 1 and 2 carry the claim; if 3 fails, the effect may be recognition of the entity by a rare word, and is reported as such; if 4 fails, the claim is limited to DataDecide.
**Not claimed whatever happens:** that the model "does not know" the fact (a cue may be real knowledge, and the kept word is chosen with the true answer, which makes the share an upper bound for one-word swaps), or anything about chat models.
**Guesses:** 85, 75, 80, 80%; all four 50%.
**If confirmed:** what it means for scaling laws of factual knowledge, with their own data where public. **If rule 1 or 2 fails:** stop.
