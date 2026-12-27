# Result I1: neither the name nor quite the fact

*26 December 2026. Protocol: docs/32. Output: runs/I1_idk/result.txt.*

**Verdict by the rules: in between, and half-known examples do not count as a fix. The line as planned stops.**

| training set | W, seed 0 | W, seed 1 | mean (95%) |
|---|---|---|---|
| usual | 0.803 | 0.834 | 0.819 (0.780 to 0.856) |
| mixed | 0.941 | 0.950 | 0.945 (0.925 to 0.964) |
| shuffled | 0.922 | 0.897 | 0.909 (0.881 to 0.936) |

W: how often, within one half-known person, an untaught fact draws "I don't know" more than a taught one. The gain of "mixed" is 0.127 (needed 0.15), and 0.036 over "shuffled" (needed 0.10). Both parts of the test were readable (recall 100% and 99.8%; never-seen against known 0.999 and 0.986).

## What it shows
- **The name does not matter here (Result, two seeds, one model).** People whose name was seen as often as anyone's, without any fact, are treated like people never seen (0.52 and 0.55, where 0.5 = no difference). My leading guess, the name rule, was wrong.
- **Even labels unrelated to knowledge help almost as much.** So most of the gain is not the model learning to look up its own knowledge.

> **Correction, 27 December:** the reading below ("other facts are missing") is withdrawn. I2 shows the neutral filler sentences cause most of it: `docs/35_result_I2.md`.

## What I had not predicted (Observation, found after seeing the data)
After the usual training, **known facts are refused far more often when other facts about the person are missing:**

| known facts refused | seed 0 | seed 1 |
|---|---|---|
| all four facts known | 2% | 5% |
| two of four known | 40% | 43% |

The facts were taught equally often, recalled equally well and with the same confidence (AUC 0.47 and 0.50 between the two sets). The gap stays at every level of confidence. After the training the model still ranks the right answer first in 97 to 100% of cases. `analysis/i1_neighbours.py`.

This would offer another reading of Mehta et al. (2612.26014): Llama refuses 61% of the obscure facts it knows, at the same answer uncertainty, and familiarity does not explain it. Obscure entities are those of which a model knows *little else*. That is a hypothesis, not a result.

It is a new question with its own test (docs/34), not a second verdict on I1.
