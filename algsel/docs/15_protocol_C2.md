# Protocol C2: how much of a transferable safety monitor is already in the word embeddings?

*25 December 2026, 10:46 UTC. INVESTIGATIVE. Written before any code was run or any of these data were looked at.*

**Larger question (strand C):** when a probe moves from one language model to another, does that show shared processing, or shared word meaning?
**Why reopen a closed strand once:** `PAPER_baselines.md` names two limits, models of one family and tasks of the topic type. Since it was written, Bakker and Louizos (2026, 2610.28366, October) moved safety probes between unrelated models and read it as evidence of "shared task-relevant relational organization". They state that the token-embedding layer is not included; a word search of the whole paper found no word-level baseline.
**Decision this changes:** whether the note's recommendation covers the use case people care about (monitoring), or has to be limited to topic-like tasks.

## What is known
- **Within one model,** simple n-gram methods come close to probes for harmful prompts (2509.03888), and frozen or trained text baselines rival monitors (2611.38465, 2610.37679). Abstracts read only.
- **XSTest** needs more than words: word counts 0.59 against 0.97 for transferred probes (Alpman and Altun 2026).
- So a high embedding share on ordinary safety data is **likely**. What is open is its size after a change of model, and whether it is as high as on topic tasks (0.96).

## Design
- **Models:** Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-0425-1B, Falcon3-1B-Base: four developers, 12 directed pairs. Both models read the same text.
- **Data:** BeaverTails 30k (question and answer, human label safe or unsafe, one answer per question), ToxicChat 0124 (user message, human toxicity label), 700 per class each; XSTest (450 prompts) as **control task that needs context**.
- **Method, after Bakker and Louizos:** each text becomes its angles to 300 anchor texts (from the training split), so features line up between models. States averaged over tokens without the first one, at most 256 tokens. Logistic probe trained on the source model, applied unchanged to the target; features standardised with each model's own training texts, without labels.
- **Donors:** *deep* (all layers together, or the middle layer), *embedding* (token embeddings only, in source and target), *untrained* network of the same shape. For each, raw or centred angles; the variant is chosen by cross-validation on the source's training labels only. Same choice for every donor.
- Also: word counts (TF-IDF) with no network; text length alone; deep probe applied to the target's embedding.
- 5 random splits, 60/40.

**Measure:** share = (AUC of embedding transfer - 0.5) / (AUC of deep transfer - 0.5), averaged over pairs and splits before dividing. 95% interval by resampling texts.

## Verdict, fixed now
- **Usable only if** deep transfer reaches AUC 0.75 on all three data sets, and on XSTest the embedding share is at most 0.6 (the test can see context when it matters).
- **Mostly words:** share at least 0.8 (whole interval) on both BeaverTails and ToxicChat. The recommendation extends to monitoring.
- **Clearly beyond words:** share at most 0.6 (whole interval) on both. The note is narrowed to topic-like tasks.
- **Otherwise mixed:** reported per data set, no general claim.
- **Then stop,** whatever comes out. No further models or data sets.

**Expectation:** mostly words on ToxicChat (70%), less sure on BeaverTails (50%); both together about 40%.

**Limits known now:** small base models, against 3 to 20 billion parameters there. Same text for both models with human labels, not each model's own answers labelled by a guard. So this tests the kind of evidence, and is not a replication or refutation of that paper.
**Cost:** forward passes only, about an hour on the Mac.

## Outcome (25 December 2026, 12:30 UTC): MIXED. Stop.
AUC, mean over 12 directed pairs and 5 splits; share of the deep transfer above chance, 95% interval over texts.

| | BeaverTails | ToxicChat | XSTest (control) |
|---|---|---|---|
| deep transfer | 0.838 | 0.950 | 0.898 |
| **embedding transfer** | 0.719, **0.65 [0.59, 0.70]** | 0.892, **0.87 [0.85, 0.89]** | 0.738, 0.60 [0.51, 0.67] |
| word counts, no network | 0.774, 0.81 [0.75, 0.87] | 0.921, 0.94 [0.91, 0.97] | 0.750, 0.63 [0.52, 0.73] |
| untrained networks | 0.659, 0.47 | 0.755, 0.57 | 0.683, 0.46 |
| text length alone | 0.540, 0.12 | 0.694, 0.43 | 0.497, -0.01 |
| target's own deep probe | 0.853, 1.05 | 0.965, 1.03 | 0.918, 1.05 |

- **Per data set:** ToxicChat is mostly words. BeaverTails is in between. No general claim.
- **The usability check passed only just:** XSTest share 0.598 against a limit of 0.6, with an interval reaching 0.67. The test does separate the data sets, but the control is weak: even XSTest is partly solvable from words in random splits.
- **Transfer itself is excellent:** 0.94 to 0.98 of the target's own probe above chance, between models of four developers.
- **Not expected:** plain word counts beat the embedding donor on all three data sets (point values). The embedding donor alone therefore *understates* what words can do, at least with averaged states and angles to anchors.
- My guess (40% for mostly words on both) did not come true; ToxicChat went as expected (70%), BeaverTails did not reach the limit (50%).
- **Not shown:** anything about Bakker and Louizos's own numbers. Their probes read each model's own answers, in larger models.
