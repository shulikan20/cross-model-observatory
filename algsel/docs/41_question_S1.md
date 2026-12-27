# Question S1: when a bigger model knows more facts, does it know more entities, or guess better from names?

*27 December 2026, 01:58 UTC. Exploratory; written before the 90M models were run. The 1B swaps exist, but only the AUCs of N1 and its check have been looked at.*

**Larger question:** scaling laws for factual knowledge count right answers. Part of these can be had from a piece of the name (Autonomous University of *Madrid*: Spain). If that part grows with size too, such laws measure in part the learning of names, not of facts.
**Measure:** for facts whose subject has at least two words, (a) accuracy with the real name; (b) *cue accuracy*: accuracy against the same key after one word is swapped so that the entity is made up. Which word is swapped (that is, which cue is kept) is chosen on two of the three swaps by the probability of the true answer and scored on the third, over all three rotations, so that picking the best does not flatter it.
**Quantity:** share of the gain from 90M to 1B that cue accuracy also shows: (b at 1B minus b at 90M) / (a at 1B minus a at 90M).
**Models:** falcon and dclm-baseline, 90M and 1B, first start, same data within each pair.
**Limits known now:** choosing the kept word by the true answer makes (b) an upper bound for what one word swap leaves; swapped names are odd text, which lowers (b); cues can be legitimate knowledge ("Madrid is in Spain").
**Guess:** 40% (range 25 to 60).
**Decision, both recipes:** at least 50%, or at most 20%, leads to a protocol with more sizes and recipes. In between: "both grow", note and stop.
**Literature:** 24 abstracts in two searches. Not found: the gain from size split this way. Nearest: 2406.15720 and 2605.18732 (scaling of recall), 2212.10511 (rare entities hardly gain from size), 2410.14405 and Poerner et al. (name cues at one size).

## Outcome (27 December 2026, 02:01 UTC): above the limit, goes to a protocol
| | real name 90M, 1B | one word swapped 90M, 1B | share of the gain |
|---|---|---|---|
| falcon | .281, .490 | .249, .382 | **0.64** [0.59, 0.68] |
| dclm-baseline | .262, .441 | .235, .352 | **0.66** [0.61, 0.71] |

Guess 40%, too low. In every relation the share lies between 0.46 and 0.86.
**The strongest rival is partly right** (`analysis/s1_rare.py`, looked at after the result): a kept rare word may still identify the entity (John *Saussure*). The share is 0.67 to 0.74 for the rarest words and 0.45 to 0.54 where every word is common. So "bigger models only guess better from names" would be wrong. What can be claimed is about behaviour: a right answer, and most of the gain in right answers, does not require that the named entity exists.
