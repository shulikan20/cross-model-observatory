# Probe transfer between language models needs a word-embedding baseline

*Short note, draft 2, 24 December 2026; GPT-2 numbers checked against the stored scores on 25 December. Marked (confirmatory) where measure, controls and limits were fixed in advance on models not used before. Nobody else has replicated this.*

## Summary
A linear map between two language models lets a probe (a simple classifier) trained on one model be used on the other. This has been read as a sign that the models share internal features (Chen et al. 2025). We ask how much of it needs the model's processing, and how much is already in its word embeddings.

**On topic, profession, product, sentiment and language tasks, the donor's embedding layer alone gives 96% of the transferred ranking ability of a layer ten blocks deep** (GPT-2 small and medium, confirmatory; 98% in Pythia, chosen afterwards). Untrained networks give 23%. So the transfer needs learned word vectors, but on these tasks hardly anything beyond them.

**This does not refute the paper.** The deep layer is reliably a little better, and it is the only one that transfers with its decision threshold intact. The point is about what such tasks can show: they can be solved from word identity, so success on them is weak evidence for shared processing.

## Method
- **Setting:** Chen et al.'s two ungated pairs: Pythia 70m layer 3 with 160m layer 4, and GPT-2 small layer 6 with medium layer 10. Affine maps with their loss, fitted on 4,000 OpenWebText documents. 16 balanced yes/no tasks approximating theirs, 500 test items each, states averaged over tokens.
- **Test:** a probe trained on the small model is applied to the large model's states after mapping.
- **Donors compared:** the large model's deep layer; its embedding layer; the same architecture untrained (3 seeds); the deep layer with a map fitted on shuffled tokens. Each donor gets its own fitted map.
- **Measure:** AUC, the chance that a positive item is ranked above a negative one, rescaled so that 0 is guessing and 1 is a probe trained on the large model itself.
- **Order of events:** in Pythia, accuracy was the measure fixed in advance. AUC, and the shuffle over all tokens, were chosen after seeing the data. The GPT-2 run then fixed AUC, that shuffle and all limits beforehand (R1-X-1b).

## Results
### GPT-2 (confirmatory)
Loss after stitching matches the paper (3.08 and 3.34 against 3.08 and 3.35). Transfer reproduces: AUC 0.977 against 0.980 for the large model's own probe.

| donor | AUC | share of the trained layer's effect | limit fixed in advance |
|---|---|---|---|
| deep layer | 0.977 | 1 | |
| **embedding layer** | **0.960** | **0.96** | at least 0.8: met |
| untrained, 3 seeds | 0.60 to 0.62 | 0.23 | at most 0.5: met |
| map fitted on shuffled tokens | 0.548 | 0.101 | at most 0.1: **narrowly missed** |

- **The deep layer is still better:** the difference is 0.036 [0.029, 0.043] on the rescaled measure. It is largest on sentiment (AUC 0.965 against 0.865), the least word-bound task.
- The shuffle miss comes from the four language tasks; on the other twelve it is at chance.
- **Language tasks are at ceiling** for both. Without them the embedding still gives about 0.95 of the deep layer (looked at afterwards).

### Accuracy tells a different story
| donor | GPT-2 | Pythia |
|---|---|---|
| large model's own probe | 0.945 | 0.934 |
| deep layer, transferred | 0.936 | 0.868 |
| embedding layer, transferred | 0.724 | about 0.65 |

- With the probe's original threshold, the embedding gives only 0.51 (GPT-2) and 0.41 (Pythia) of the deep layer's effect. **In Pythia this was the measure fixed in advance, and our prediction was refuted on it.**
- The likely reason is a shifted threshold and not lost information: putting the threshold at the middle of the test scores, without labels, brings the GPT-2 embedding to 0.915 against 0.938 (looked at afterwards).
- So the deep layer does add something practical: a probe that works as it is.

### Why the embedding does so well
A probe trained directly on the large model's averaged embeddings reaches 0.943, against 0.945 on its deep layer. The tasks do not need context, so transferring them cannot show that contextual processing is shared. In Pythia even vectors built only from word co-occurrence counts, with no network, gave 0.94 of the deep layer's AUC effect (exploratory).

### Steering between models
In a reproduction of Oozeer et al. (2025; Qwen 0.5B to 1.5B), transfer removes a backdoor in 99% of cases, and noise of the same length in 82%. That noise removes it is noted in the original. The map does carry which trigger was present. Syed (2026) reached the same conclusion more broadly before this note: mapped steering directions fail against random ones.

## What is new and what is not
- **Known:** cross-model steering often lacks specificity (Syed 2026); probes within one model should be compared with uncontextualised layers; similarity scores need lexical controls.
- **Transfer beyond words is likely on other tasks.** Alpman and Altun (2026, arXiv 2611.41870) move probes between six models of 4 to 12 billion parameters. On XSTest, with probes trained on other prompts, transfer reaches AUROC 0.97 against 0.59 for word counts and 0.73 for a small sentence encoder. So our result is about the tasks we tested and not about probe transfer in general. The main text gives no word-based baseline for two of its four main tasks (hh-rlhf, MATH-500), and no embedding-layer donor.
- **Not found in the 7 papers checked:** an embedding-layer donor for probe transfer between models.
- **Against over-reading:** similarity between models goes beyond word vectors in one study (arXiv 2607.04525), on another measure.

## Recommendation
Report an embedding-layer donor next to any probe transfer, and use tasks on which that donor fails. Without one, transfer shows shared word meaning at least, and nothing more can be told.

## Limits
- Two pairs of small models from the same family, one kind of map, averaged states. Larger models, other families and single-token probes are untested.
- The tasks approximate the original eight sets; one is a substitute and code is missing.
- Intervals cover test items (and seeds for untrained networks), not the choice of tasks or models.
- We did not test tasks that need context. Alpman and Altun's XSTest result suggests that transfer there beats word-level baselines; the embedding-layer donor itself is untested on such tasks.

## Reproduce
`python -m experiments.r1x_chen2 --out runs/r1x-chen-gpt2`, then `python experiments/r1x_chen2_score.py runs/r1x-chen-gpt2` from the repository root (about two hours on a laptop). Predictions: `FINDINGS.md`, 2026-12-16 22:12 UTC.
