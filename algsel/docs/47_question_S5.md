# Question S5: does the name cue level off within one training run?

*28 December 2026, 02:50 UTC. Investigative; rule written before the run. Tests H38, which was made from S4's data.*

**Why:** across 13 models, accuracy from the type of a name levels off near 0.3 while accuracy that needs the name goes on rising. That comparison mixes families, sizes and tokenizers. Within one run only the amount of training changes.
**Decision it changes:** if it holds, the paper's message becomes "what a gain in fact accuracy means depends on how good the model already is". If not, the paper stays a report of S2 to S4 and the line ends.
**Model:** Pythia 1.4B at steps 3,000 and 12,000 (new), and its end, 143,000 (stored from S3). Two downloads only, because of the hub's quota.
**Prompts:** S3's, unchanged (invented names with the same answer, with another answer, real name; 3,092 facts).
**Measure:** share of the gain kept by invented names, early (3,000 to 12,000) and late (12,000 to 143,000).
**Rule:** supported if the early share is at least twice the late one and the 95% interval of the difference (bootstrap over facts) excludes zero. Refuted if the early share is not larger. Otherwise open. Unreadable if either gain is under 5 points.
**Bias known now:** invented names are a damaged cue with a ceiling of its own, so levelling off is a statement about the cue these names carry. Pythia 1.4B's end point was already used to form H38; the two early points were not.
**Guess:** early 0.60, late 0.15; supported 65%.
**Stop:** one run; no other checkpoints to rescue it.

## Outcome (28 December 2026, 03:05 UTC): REFUTED
| Pythia 1.4B at step | real name | invented, same answer | invented, other answer |
|---|---|---|---|
| 3,000 | .284 | .242 | .064 |
| 12,000 | .366 | .260 | .043 |
| 143,000 (end) | .473 | .292 | .054 |

Share kept by invented names: early **0.22**, late **0.30**; 95% interval of the difference −0.25 to 0.10. The early share is not larger, so H38 is refuted by the rule. Guess (0.60, 0.15) wrong.
**Diagnosis:** the fast phase of the 13-model picture is not seen here. At step 3,000 (2% of training) the cue already gives .242, close to its final .292. The cue may have been learned before that, but this run does not show it, and by the stop rule no earlier checkpoint is run. The levelling-off across models came from three models of one family against others, as feared in `46_result_S4.md`.
**What stands (Observation):** in this run, as in S4, most of the gain needs more than the type of the name (70 to 78% here).
**Known before:** Zucchet et al. 2025 (2503.21676; passages read) show in synthetic biographies that models learn overall answer statistics first and individual facts later. H38 would have been a variant of that for name cues.
**Decision (D-041):** the line ends; `PAPER_names.md` reports S2 to S5 as they are.
