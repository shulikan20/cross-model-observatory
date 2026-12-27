# Question N1: when models agree, can a cut-up name show that they are only guessing?

*27 December 2026, 01:43 UTC. Exploratory; written before any run.*

**Problem:** where most models give the same answer, a second opinion cannot help, and confidence is weak. Can one model alone tell shared knowledge from a shared guess?
**Idea:** a guess rests on part of the name (Miami Horror, so Miami), knowledge on the whole name. Swap one word of the subject for a word from another subject of the same relation. The result is a made-up entity that keeps the other words. If the answer survives, it did not need the whole name.
**Signal:** log-probability of A's answer for the real name, minus the largest value (over the words) of its mean over three swaps. Large means the whole name is needed. Subjects with one word have no signal and are left out; their share is reported.
**Set (needs no answer key):** facts where at least 60% of the 1B models from other data give A's answer. Loose relations dropped; arguable answers from the blind check removed.
**Models:** falcon 1B and dclm-baseline 1B, first start.
**Measure:** AUC for right against wrong of confidence, of the signal, and of both together (held-out logistic regression); the signal also within relation.
**Certain in advance:** nothing here. A swap lowers any answer, right or wrong; the question is by how much.
**Rivals:** the signal only repeats confidence (then no gain); or it only tells relations apart (then nothing within relation); or right answers are also supported by a cue (Autonomous University of Madrid), and the signal then points the wrong way.
**Guess:** gain over confidence 0.02 (50% that it reaches 0.03).
**Decision:** a gain of at least 0.03 AUC in both models, and at least 0.60 for the signal within relation, leads to a protocol with fresh models. Otherwise stop, no variants.
**Known:** removing keywords to detect false answers (2609.15106), name cues as a source of guesses (2410.14405), errors from associations escape detectors (2510.09033). Would be new, as far as 24 further abstracts show: the case in which independent models agree.

## Outcome (27 December 2026, 01:57 UTC): no gain at all; stopped
| facts where 60% of the other models agree | falcon 1B | dclm-baseline 1B |
|---|---|---|
| facts (wrong), one-word subjects left out: 17% | 2699 (825) | 2650 (841) |
| AUC of confidence | 0.857 | 0.832 |
| AUC of the signal | 0.473 | 0.510 |
| signal within relation | 0.470 | 0.511 |
| gain over confidence, held out (needed 0.03) | **0.000** | **0.000** |

**Not a bug** (`analysis/n1_check.py`): "Miami Marcus" is still placed in Miami with 0.92, "Big Horror" with 0.00.
**Two of my premises were wrong.**
1. Confidence is *not* weak where models agree (0.83 to 0.86). The 0.50 to 0.55 of C1 came from choosing facts by the answer key, which picks the hard cases by construction.
2. "Shared errors are guesses from the name" does not set them apart: at equal confidence right answers survive a swap as often as wrong ones (0.8 and up: 0.66 against 0.68, and 0.67 against 0.65).

**Observation:** of the confident *right* answers, two thirds survive when the subject is turned into a made-up entity by swapping one word. A right answer on this common test is therefore weak evidence that the model knows the entity. Known in outline for earlier models (Poerner et al. 2020; 2410.14405).
