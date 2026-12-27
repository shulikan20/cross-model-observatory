# Question C1: does a model's confidence say anything about truth beyond what other models would say?

*27 December 2026, 01:42 UTC. Exploratory; written before the numbers were computed.*

**Where it comes from.** T2: confidence forecasts whether another model gives the same answer, also for wrong answers. In people this is known as the consensuality principle (Koriat): confidence follows what others would answer, and is misleading where most people are wrong.
**Larger question:** can a model's own confidence reveal a false belief that models share? If confidence is only a forecast of consensus, it cannot.
**Certain in advance, so not counted as a finding:** a model that departs from the majority is less sure than one that follows it. Any shared signal plus noise gives that.
**Measure:** consensus = share of the models from *other* data that give A's answer. At equal consensus, are A's right answers more confident than its wrong ones? AUC of confidence for right against wrong, within the same consensus count (0.5 = no trace of truth), against the plain AUC. Relation is a possible confound (easy relations have few answers), so also within relation.
**Rival:** a model that really recalls a fact is surer than one that guesses, at the same consensus; AUC well above 0.5.
**Second measure, on facts where at least 60% of the other models share one wrong answer:** AUC of confidence. Below 0.5 = confidence misleads.
**Guess:** within-consensus AUC 0.55 to 0.60 at 90M (60%).
**Decision:** at most 0.55 leads to a protocol on fresh recipes and 1B; 0.60 or more ends it as "confidence does know more than consensus".
**Literature:** 34 abstracts in three searches. Not found: this test in language models. Nearest: 2603.06612 (models predict other models better than truth; self-reported confidence), 2106.13799 (disagreement of two runs equals test error), Koriat and Yehudai 2026 (people).
**Checked from the start:** answer key (8 loose relations dropped; the blind list of T2), scoring, relation.

## Outcome (27 December 2026, 01:42 UTC): guess wrong, stopped
| | 90M (18 models) | 1B (8 models) |
|---|---|---|
| AUC of own confidence, all facts | 0.780 | 0.859 |
| at equal consensus | **0.675** (0.645 to 0.695) | **0.774** (0.761 to 0.789) |
| at equal consensus, same relation | 0.640 | 0.737 |
| consensus alone | 0.794 | 0.833 |
| facts where 60% of the others share one wrong answer | **0.498** | **0.552** |

Confidence does know more than consensus (limit for stopping: 0.60). At 1B consensus is counted over few models and is coarse, so 0.774 is too high rather than too low.
**Observation worth keeping:** where models share an error, own confidence is near chance. Part of this is certain in advance (leaving the majority lowers confidence), so it is not a finding on its own, but it marks the case in which neither confidence nor a second opinion helps.
