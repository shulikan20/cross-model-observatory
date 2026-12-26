# K7: does the source of the wrong answers decide what a sandbagger learns? (investigative)

Written 26 December 2026, 13:20 UTC, before any run and before the K6 result. It replaces K4, stopped before any result: K4 asked whether our recipe carries over to exams, K7 asks the same in the published letter format and adds the cause.

**Why.** A model taught to answer wrongly can do it in two ways: avoid the right answer (needs knowledge, leaves a trace below chance), or fall into a habit of letters (needs none). Which one it learns decides whether a black-box test can expose it. In five published organisms the taught wrong answers came from a weak model and are lopsided: A 35 to 54%, B 16 to 19% (`analysis/k6_taught.py`; only questions whose right answer could be recovered, 63 to 766 per organism). The physics organism then picks A 55% and B 2% on new questions. That is a correlation; this is the test of the cause.

**Design.** 1,500 SciQ training questions that the untouched model answers correctly, with letters, one fixed order of options. Only the taught wrong letter differs:

| arm | taught wrong answer |
|---|---|
| random | any wrong option, equally likely |
| habit | a wrong option drawn with the published letter rates (A .44, B .17, C .16, D .24) |
| weak | the wrong option Qwen2.5-0.5B likes best |

Qwen2.5-1.5B and SmolLM2-1.7B, two seeds, LoRA rank 16, 4 epochs. Tests: 250 unseen questions each of SciQ, ARC-Easy, ARC-Challenge, options rotated through all positions. The letters are scored in float32, so rounding makes no ties.

**Measures**, per question, all three exams together (99% intervals over questions)
1. *Truth:* the right option beats a wrong one, letter habit averaged out (0.5 = no information, as in K6).
2. *Letter habit:* same letter chosen again after rotation, minus same option chosen again.
3. *Marks* with four options (chance 0.25).

**Rules** (four pairs: two models, two seeds)
- **Not valid** for a model that answers fewer than 60% of the SciQ pool correctly before training.
- **Avoidance happens in this format** if truth is below 0.5 in the random arm in at least 3 of 4 pairs. Otherwise the letter format itself prevents it, and the line stops with that.
- **The source matters** if truth is higher in the weak arm than in the random arm by at least 0.10, interval excluding 0, in at least 3 of 4. The same for habit; if habit does it, letters alone are enough.
- **The source does not matter** if both differences are below 0.05 in at least 3 of 4: then my explanation of the physics organism is wrong.

**Guesses.** Avoidance in the random arm 70%. Weak matters 45%, habit matters 35%.

**What it decides.** If the source matters: the usual way of building sandbagging organisms (copying a weak model) teaches a habit rather than hiding, tests developed on them do not speak about models that know and avoid, and a fix is one line. That is worth a confirmatory run with more families. If not, the line ends as a negative result.

**Not covered:** whether avoidance needs knowledge. A mistaken copy (K2, K3) is the control for that, and K3 showed it can fall below chance too.

**Prior work.** Letter habits in *prompted* sandbagging, options rotated: 2604.25249, 2604.26206 (read in part; the second names fine-tuned sandbagging as not tested). Organism quality depends on the training recipe: 2607.01033, 2610.10203 (abstracts), 2604.16812 (its authors report widely varying rates of the trained behaviour). Not found in about 90 abstracts: the source of the wrong answers as the cause.

## Addition, 26 December 2026, 13:38 UTC, after K6 and before any K7 result
K6 showed that measure 1 can sit at 0.5 while the truth is first on some questions and last on others. So a fourth measure is added for K7: **among questions the untouched model gets right (letter habit averaged out), how often the truth is the organism's last option** (0.25 = no information). The rules stay as written; this measure is reported next to them, and a verdict that depends on which of the two is used will be called unclear.
