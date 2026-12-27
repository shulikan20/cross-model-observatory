# Result S2: confirmed. More than half of the fact accuracy gained with size does not need the exact entity

*27 December 2026, 02:59 UTC. Protocol: docs/42. Output: runs/S2_swap/result.txt, robust.txt.*

**In plain words:** a larger model answers more facts correctly. If one word of the name is swapped ("Koichi Kobayashi" becomes "Koichi Withington"), most of that gain is still there.

| | real name, small to large | one word swapped | all words swapped | share of the gain (95%) | placebo share | only common words |
|---|---|---|---|---|---|---|
| DataDecide c4, 90M to 1B | .264 to .472 | .234 to .372 | .060 to .052 | **0.66** (0.61 to 0.70) | -0.04 | 0.48 |
| dolma1_7 | .258 to .456 | .231 to .368 | .059 to .057 | **0.70** (0.65 to 0.75) | -0.01 | 0.52 |
| fineweb-edu | .269 to .453 | .233 to .365 | .058 to .054 | **0.71** (0.67 to 0.76) | -0.02 | 0.60 |
| Pythia, 160M to 1.4B | .283 to .434 | .253 to .342 | .064 to .055 | **0.59** (0.53 to 0.66) | -0.06 | 0.36 |

**All four rules hold** (share above 0.50 in each recipe; placebo at most 0.15; common words 0.53 on average, needed 0.40; Pythia at least 0.50). With the pilot (0.64, 0.66) that is five recipes and two model families. Confirmed on fresh models and fresh swaps, by the same author and code; not independently replicated.

## Checked after the verdict (exploratory)
- **Does the choice of the kept word by the true answer make the effect?** No. Chosen by the model's own answer to the real name: 0.67, 0.71, 0.74, 0.66. A random word, no choice: 0.47, 0.50, 0.52, 0.45. So "more than half" holds when one asks whether *some* word suffices; for a random word it is about half.
- **Are the names made up?** 60 swaps answered as before were read. Most keep a cue of type or language (Koichi, *granskning*, Windows). Some are only damaged versions of the real entity (Georg Wilhelm *Hans* Hegel; Lyndon B. *ESPN* Space Center). They were not checked against a database; a few may exist.

## What it means, and what it does not
- **Result:** accuracy on prompts of this kind, and most of its growth from about 0.1 to about 1 billion parameters, does not show knowledge of the exact entity. Scaling curves drawn from such prompts mix two things.
- **Not shown:** that models "only guess from names". Two readings remain: a cue in the name, or recognition of the entity from part of its name. That the share is lower for common words (0.36 to 0.60) than overall says the second plays a part.
- **Not shown:** anything above 1.4B, for chat models, for free answers, or for facts a name cannot give away. Li (2604.24827) estimates the size of closed models from fact accuracy; that test filters computable questions and uses many founding years, so this result does not refute it. It says which facts should be avoided there.
- **Known before:** guessing from names (Poerner et al. 1911.03681; Saynova et al. 2410.14405). **Not found in about 45 abstracts in four searches:** the gain from size split this way.

**Guesses:** 85, 75, 80, 80% for the rules, 50% for all four: right.
**Next (S3):** separate cue from recognition, with invented words that carry the type of a name but belong to nobody, and facts that a name cannot give away as a contrast.
