# Protocol R1: when does learning speed mispredict which rule a fine-tuned language model adopts?

*24 December 2026. INVESTIGATIVE. Written after calibration on "alone" runs of a spare seed (99), before any run in which two rules agree. Proposal and literature: `docs/10_proposal_rule_choice.md`.*

**Larger question:** can we tell in advance which of two fitting rules a pretrained model will adopt?
**Decision this changes:** whether rule choice in language models becomes the main project, or is dropped.

## Design
- **Sentences** carry 12 independent yes/no properties (`src/rule_choice.py`): opening word, room number above 50, room number odd, sentiment, kind of subject, plural, tense, same name twice, one number above the other, ending mark, correct agreement, city or country.
- **Alone:** the label follows one property. All others vary at random, so every rival is present but says nothing. This differs from the literature, where the rival is absent.
- **Both:** the label follows two properties that always agree. All 66 pairs.
- **Adoption:** on new sentences where the two disagree, the share of answers that follow each rule, 100 steps after the task is solved (98% correct).
- **Models:** GPT-2, SmolLM2-135M (Mac), Pythia-70M (container). Five seeds, which set the data order. The starting weights are the same.
- **Training:** AdamW, learning rate 5e-6, batch 16, new linear read-out starting at zero, all weights trained, at most 800 steps.

## Ease of a rule alone, two measures
1. **Steps** to 90% correct (800 if never).
2. **Code length:** the summed loss on each new batch before learning from it. This is the measure of the literature (Lovering et al. 2021) in its online form.

## Definitions
- **Clear pair:** the same rule is easier in all 5 seeds on *both* measures, and at least 1.5 times faster in median steps.
- **Miss:** a clear pair in which at least 60% of answers follow the *harder* rule, in all 5 seeds.
- **Hit:** the same for the easier rule. **Mixed:** anything else.

## Gate
- **Go on:** at least 4 pairs are misses in at least 2 of the 3 models.
- **Stop:** otherwise. The published finding stands, and our toy reversal (E6) is a peculiarity of small networks under plain SGD.
- **Undecided:** fewer than 2 models have 20 clear pairs or more. Then the properties are too alike. One redesign is allowed, no more.

**Certain in advance?** No. If ease decided everything, misses would be 0. If adoption were a coin flip per seed, a clear pair would be a miss by chance in about 3% of cases in one model, and in about 0.1% in two given models.

**Also reported, not part of the gate:** rank correlation between the difference in ease and adoption; how well adoption in seeds 0 to 2 predicts seeds 3 and 4 (how much there is to explain at all).

## If it goes on
First the obvious explanations of the misses: position in the sentence, how sharply the property is marked, whether the read-out alone can use it. Only then the interaction during joint training.

**Expectation (speculation):** few misses; about one chance in three to pass.
**Cost:** 78 runs per seed and model; 4 to 6 hours per model.

## Outcome, 24 December, 18:35 UTC: STOP
0 misses in 55 clear pairs (54 hits, 1 mixed) over two complete models. The third could no longer change the gate and was not finished. Details: `LOG.md`, `runs/R1_output_two_models.txt`.

---

## Addendum, 24 December, 14:05 UTC: readability before training
*Written while R1 runs, before any adoption result was looked at. Exploratory. The definitions and the gate above are unchanged.*

**Why:** Hermann and Lampinen (2020) report that, of two redundant features, image models keep the one that was easier to read from the *untrained* network. Warstadt et al. (2020) report that rules a model represents equally well are not equally preferred. If learning speed mispredicts, readability before fine-tuning is the simplest published rival explanation, so it goes first.

**Measures** (`src/r1_readability.py`), on the frozen model's state at the last token:
1. *acc* (primary): held-out accuracy of a ridge read-out fitted on 128 sentences.
2. *gap*: squared distance between class means, which sets the first step of a read-out that starts at zero.

**Prediction:** if there are misses, the adopted rule has the higher *acc* in at least two thirds of them.
- **Met:** the misses are mostly explained by something known. The follow-up shrinks to a comparison of predictors; interaction in joint training is tested only on what is left.
- **Not met:** next explanation on the list, then interaction.
- **No misses:** this addendum decides nothing, and the gate stands.
