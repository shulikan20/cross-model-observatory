# Result I2: not readable, and the pattern was mostly my own filler sentences

*27 December 2026, 00:58 UTC. Protocol: docs/34. Output: runs/I2_gaps/result.txt.*

**Verdict by the rules: not readable, in either model family. The line stops, without rescue.** "Readable" needed 0.90 for never-seen against fully known people in every run; three of four runs missed it.

| run | recall | never / 4 known | known facts refused: 2 known | 4 known | bare 2 |
|---|---|---|---|---|---|
| Qwen2.5-0.5B, seed 2 | 0.975 | 0.853 | 28% | 28% | 23% |
| Qwen2.5-0.5B, seed 3 | 1.000 | **0.981** | 51% | 6% | **16%** |
| SmolLM2-360M, seed 0 | 0.982 | 0.789 | 18% | 17% | 23% |
| SmolLM2-360M, seed 1 | 0.984 | 0.794 | 48% | 43% | 48% |

"Bare 2": two facts known, no neutral sentences about the person.

## What this says about the pattern in I1
- **The one readable run repeats it** (51% against 6%; 45 points when matched on confidence), with a steady fall over 1, 2, 3, 4 known facts: 79, 51, 20, 6%.
- **The same run fails the control.** Without neutral sentences the gap is 10 points (95% interval 1 to 20), not 45. Missing facts are the same in both groups, so most of the gap follows the neutral sentences I added to keep name counts equal.
- The unknown facts say the same: answered in 60% of cases for bare 2, 27% with neutral sentences.
- **Hypothesis, not tested further:** a name seen partly in sentences without facts looks more like the people for whom "I don't know" was trained.

## Correction
docs/33 offered "other facts are missing" as a reading of I1, and as a possible explanation of the refusals in Mehta et al. (2612.26014). **Withdrawn.** I1 had no group without neutral sentences and could not tell the two apart.

## What went wrong
- **Equalising name counts introduced a second difference.** The control caught it; it belonged in I1 already.
- **Three runs learned the distinction poorly,** though recall was high. Cause unknown. Loss at the end of step 2 is higher in these runs (0.17 to 0.25 against 0.10). No retuning: that would be a rescue after the fact.
- My guess of 50% for "both families confirmed" was too high.
