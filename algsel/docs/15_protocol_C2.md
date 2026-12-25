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
