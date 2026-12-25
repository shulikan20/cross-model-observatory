# Protocol R2: does the way a language model is fine-tuned change which rule it adopts?

*24 December 2026. INVESTIGATIVE pilot. Written before any run in which two rules agree under a new method; learning rates were set on "alone" runs of the spare seed 99.*

**Larger question:** what decides which of two fitting rules a network adopts: the model and the data, or also how it is trained? In our small networks the optimiser changed how strategies affect each other (E4, E6).
**Decision this changes:** whether the training method becomes the main topic. If it does nothing, rule choice is a property of model and data, and the R1 result can be stated without naming a method.

## What is known
| paper | read | finding |
|---|---|---|
| Ortega 2026 (2611.39920) | main text and appendix A | Two-layer network on MNIST, from scratch: AdamW relies less than SGD on a shortcut in few input coordinates, and more when it is spread out. |
| Vasudeva et al. 2025 (2505.24022) | main text (corrected, see third note) | Adam less prone to the simple feature than SGD: theory for two-layer networks; also **pretrained BERT** on MultiNLI and CivilComments, and pretrained ResNet-50 on two image sets. |
| Mateos Salles et al. 2025 (2506.11402) | sections 1 to 4.4, appendix searched | LoRA models follow a planted token; the effect of rank depends on how strong the plant is. A small table shows full fine-tuning is affected too. One planted token against the task, not many pairs of rules. |

**Not found in 36 search results:** a comparison of fine-tuning methods over many pairs of rules in a pretrained language model.

## Design
- As R1 in everything (sentences, 12 rules, 66 pairs, data order per seed, adoption measured 100 steps after the task is solved), with Pythia-70M and seeds 0 to 2.
- **Baseline:** AdamW, all weights, learning rate 5e-6 (the runs of R1).
- **Methods:** SGD with momentum 0.9, all weights. LoRA (rank 8, all linear layers) with AdamW.
- **Control:** AdamW at twice the learning rate. It shows how many pairs change for no interesting reason.
- **Learning rates** of SGD and LoRA: the one whose median steps to 90% over the 12 rules alone is closest to the baseline's.

## Definitions
- **Decided:** at least 60% of the answers follow the same rule in all 3 seeds, and the task is solved (90%) in all 3.
- **Flip:** a pair decided under the baseline and under the method, for opposite rules.

## Gate
- **Go on:** SGD or LoRA has at least 6 flips, and at least 4 more than the control.
- **Undecided:** neither has 40 pairs decided under both; one redesign allowed.
- **Stop:** otherwise.

**Secondary:** in flipped pairs, is the rule adopted under a method the one with the shorter code length *alone under that same method*? If in two thirds or more, "easier under your method wins" holds in general.

**Certain in advance?** No. Pairs far apart in ease will hardly flip, but about half the pairs in Pythia are not clear pairs, and the small-network literature predicts optimiser effects of either sign.
**Expectation (speculation):** about one chance in three to pass, rather through SGD.
**If it goes on:** same test on GPT-2 with new seeds, fixed beforehand. **Cost:** 702 runs, about 11 hours in the container.

## Amendment, 24 December 2026, about 21:00 UTC (before any two-rule run)
**Plain SGD could not be used as planned.** At every rate tried (0.0003 to 0.01) its loss rose far above guessing. Cause, measured: the state entering the read-out has length 442, so the read-out's stable rate is hundreds of times lower than the model's, and at a rate it tolerates the language model hardly trains.
**Change:** for SGD, the step of the read-out weight is divided by 442^2/512 = 381.7. This equals feeding the read-out its input at a scale of about 1 per coordinate (unit test). AdamW and LoRA are unchanged, because Adam sets its own step size per weight.
**What this costs:** the SGD arm is "SGD with a normalised read-out". A null for it does not cover other ways to scale the read-out. Gate and definitions are unchanged.

## Second amendment, 24 December 2026, about 21:35 UTC (before any two-rule run)
**Learning-rate rule changed, openly.** The original rule (median steps closest to the baseline's 50) picks 0.002 for SGD (median 80). At that rate only 7 of the 12 single rules are at 90% when the run ends; "samename" is learned and then lost. At 0.001 it is 10 of 12 (median 105), at 0.004 6 of 12.
**New rule, for both methods:** first the most single rules at 90% at the end, then the closest median. SGD: **0.001**. LoRA: **0.0003** (11 of 12, median 75; 0.0001 also 11 of 12, median 90), the same as under the old rule.
**Limits:** one seed per rate; runs of 300 steps, against 800 in the pilot; LoRA at 0.001 was run on 3 rules only and was slower than 0.0003 on all three; for the first round of LoRA the final accuracy was not stored, so its 11 of 12 means "reached 90%", not "still there at the end". SGD remains about twice as slow as the baseline, so a difference between SGD and AdamW may partly be one of speed. The control (AdamW, faster) covers only the other direction.

## Third note, 24 December 2026, about 21:37 UTC (runs started, no result read): novelty is narrower than stated
**Mistake:** the first version of the table said Vasudeva et al. covers small networks from scratch. That was written from the abstract. The main text also fine-tunes a pretrained BERT with SGD and with Adam on MultiNLI and CivilComments, where Adam has the better worst-group accuracy. **So "the optimiser changes reliance on a shortcut in a pretrained language model" is already known.**
**What R2 can still add:** both rules fit the training data perfectly (there the shortcut is imperfect); 66 pairs with measured ease rather than one shortcut per dataset; whether *which rule wins* changes, and whether ease under the same method explains it; LoRA.
**If the gate is passed,** the claim must be about those points, not about SGD differing from Adam.
**Rival prediction to report:** SGD favours the simpler rule more than Adam does. Then the easier rule should win at least as often under SGD as under the baseline. Reported next to the gate, which does not change.

## Fourth note, 25 December 2026, 03:52 UTC (no result read): LoRA and learning rate
Alderete et al. 2026 (read in part) found that a 2 to 3 point gap between LoRA and full fine-tuning closed on their encoder once both learning rates were searched. The control in R2 changes the learning rate of AdamW, not of LoRA. **So if LoRA alone passes the gate,** the first follow-up is LoRA at a second learning rate (0.0001), before any claim about LoRA. The gate itself does not change.
A further search (40 results, titles and abstract openings) found no comparison of LoRA and full fine-tuning over many pairs of equally valid rules. Closest by abstract: 2607.04510, where LoRA and full fine-tuning differ in whether a "misalignment persona" direction is used.

## Outcome, 25 December 2026, 05:26 UTC
**STOP.** Flips: SGD 2 of 49, LoRA 1 of 47, control 0 of 53. Easier rule under the same method wins in 53/55 (SGD), 50/51 (LoRA), 53/56 (control), 53/58 (baseline) decided pairs. Output: `runs/R2_output.txt`; exploratory: `runs/R2_extra.txt`.
**Covers:** one small model (Pythia-70M), synthetic sentences, both rules perfectly valid, one learning rate per method, 3 seeds, SGD with a scaled read-out. **Does not contradict** Vasudeva et al. 2025: there the shortcut is imperfect.
