# Proposal: when does learning speed mispredict which rule a fine-tuned language model adopts?

*24 December 2026. A proposal after a first reading. Nothing has been run.*

## The larger question
Training data often fit more than one rule. The model picks one, and the difference shows only on new inputs. Can we tell beforehand which? This is the original question of this project, asked about pretrained language models.

## What is known
| paper | read | finding |
|---|---|---|
| Lovering et al. 2021 (ICLR) | sections 2 to 4 and the conclusion; not the appendix | The easier a rule is to learn on its own, relative to its rival, the less evidence a model needs to adopt it. Correlation 0.82 in BERT, 0.67 in T5, 0.50 in GPT-2, over 20 rule pairs, 3 seeds each. The remaining cases are not analysed. |
| Cruz et al. 2023 (2311.04046) | abstract, and passages found by search | The same tendency under reinforcement learning. |
| Hermann et al. 2024 (2310.16228) | abstract, and passages found by search | Ease of extraction and reliability jointly decide, in small networks and image models. |
| Si et al. 2023 (2305.13299) | main text in full (24 Dec) | Preferences when examples in a prompt fit two rules (GPT-3): strong for sentiment, hard to overrule even with clarifying examples. No learning speed; it says ease of extraction is not straightforward to define for prompts. |
| Hunter et al. 2026 (2610.14937) | main text in full (24 Dec) | Different question: how training one trait changes others. "Generalization remains hard to predict." |

**Added 24 December, 14:00 UTC:**

| paper | read | finding |
|---|---|---|
| Warstadt et al. 2020 (2010.05358) | main text in full | RoBERTa can learn both rules of a pair to near ceiling, yet prefers one; with more pretraining the preference moves from surface to linguistic rules. Learning speed is not measured, so it does not say whether speed would have predicted this. |
| Hermann and Lampinen 2020 (2006.12433) | sections 1 to 4 | Image models and small networks: of two redundant features, the one more readable *before* training wins and can suppress the other. |
| Wolnitza and Dellen 2019 (1908.03000) | in full without appendix | Small image networks: the cue learned in fewer epochs alone is the one used. One pair of cues. |

**Added 24 December, 16:45 UTC:**

| paper | read | finding |
|---|---|---|
| Pezeshki et al. 2021 (2011.09468) | main text, no appendix | Theory for linearised networks with cross-entropy: raising the strength of one feature lowers the final response to a feature coupled with it (proved for two features). Strength is fixed at the start of training, so the stronger feature is expected to win. No test of cases where the weaker one wins, and no language model. |

**What this changes:** "a rule can be represented and still not be preferred" is known. Ours would have to be about *mispredictions by learning speed*. Readability before training becomes the first rival explanation (protocol, addendum).

**Not found in the first 5 papers, nor in the 3 added, or 4 web searches:** an analysis of the cases where ease in isolation points to the wrong rule, or a test of whether the two rules speed up or slow down each other *while learned together*. That interaction is what our toy result turns on (E6: the rule that was faster alone lost in 60 of 60 networks).

**So the basic prediction is taken.** What may be open is the size and the cause of its failures.

## The pilot: is there anything to explain?
**Only one question:** do clear mispredictions exist and repeat?
- Three small ungated models (GPT-2, Pythia-160M, SmolLM2-135M), 12 rule pairs, 5 seeds.
- For each pair: train on each rule alone, and on data that fit both. Adoption is read on inputs where the rules disagree.
- A misprediction counts only if one rule is at least 1.5 times faster alone, in all 5 seeds, and the other is adopted in all 5.
- Estimated cost: some hours on the Mac. No paid compute.

**Go on** if at least 2 of 12 pairs mispredict, in at least 2 of 3 models. Next would come the causal test: does the interaction during joint training account for them?
**Stop** otherwise. Then learning speed is good enough, the published finding stands, and our toy reversal is a peculiarity of plain SGD on small networks. That would be worth one sentence in a paper.

## What could make a positive result worthless
- **Different data.** "Alone" and "together" use different examples, so a change could come from the data and not from the interaction. The alone condition must keep the rival rule present but uninformative.
- **Speed is one of several measures of ease.** The published one (description length) must be computed too. A miss that disappears with the better measure is not a miss.
- **Noise.** With 3 seeds per pair, as in the literature, some misses are chance. Hence 5 of 5.

## My expectation (speculation)
Few clear misses, since our reversal vanished under Adam, which fine-tuning uses. I put the chance of passing the gate at about one in three. The reason to try is that the question matters and the pilot is cheap and can say no.

## Still to do before a run
Read Lovering's appendix, Cruz and Hermann in full. Fix the 12 pairs. Test the data generator.
