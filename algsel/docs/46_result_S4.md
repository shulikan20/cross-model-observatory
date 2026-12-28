# Result S4: not confirmed. In newer models most of the gain needs the exact name

*28 December 2026, 02:49 UTC. Protocol: `docs/45_protocol_S4.md`; outputs in `runs/S4_larger/result.txt`, `level.txt`.*

| pair | real name | share, one word swapped (95%) | share, all swapped | share, invented name (95%) |
|---|---|---|---|---|
| Qwen2.5 0.5B to 3B | .392 to .549 | **0.40** (0.34 to 0.45) | −0.01 | 0.11 (0.05 to 0.18) |
| SmolLM2 360M to 1.7B | .401 to .498 | **0.44** (0.36 to 0.53) | 0.00 | 0.30 (0.21 to 0.41) |

- **Rule 1 (lower limit above 0.50) failed in both.** By the reading fixed beforehand, S2's claim is limited to small, lightly trained models.
- **Rule 2 held.** **Rule 3 held only just** (mean 0.21, limit 0.20), and the two families disagree.
- Guess was 60% for rule 1: wrong. The stated reason against it was right: better trained models know more entities.
- Pythia 2.8B was not run (hub quota). 3B is the largest model tested, so nothing is said about larger ones.

## Observation, found after the verdict (exploratory)
Same 3,092 facts, 13 models of four families, ordered by accuracy with real names:

| model | real | one word swapped | invented, same answer | needs the exact name |
|---|---|---|---|---|
| DataDecide 90M (three) | .30 to .32 | .27 to .28 | .24 to .25 | .03 to .05 |
| Pythia 160M | .34 | .30 | .27 | .04 |
| Qwen 0.5B, SmolLM2 360M, Pythia 1.4B | .44 to .47 | .36 to .37 | .27 to .29 | .08 to .10 |
| DataDecide 1B (three) | .50 | .40 | .30 to .32 | .10 |
| Qwen 1.5B, SmolLM2 1.7B, Qwen 3B | .53 to .60 | .39 to .42 | .28 to .32 | .14 to .18 |

Accuracy with invented names rises 0.84 points per point of real accuracy among the four weakest models and 0.09 among the nine others.
**Hypothesis H38:** the name cue is learned first and levels off; after that, gains need the entity. The share of a gain that is guessing then depends on how good the model already is, not on its size. This explains S2, S3 and S4 together, but it was made to fit them; it needs a test on new data.
**Against it:** the four weakest models are three of one family; families and tokenizers differ.
