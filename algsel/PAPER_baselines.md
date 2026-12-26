# Probe transfer between language models needs a word-embedding baseline

*Short note, draft 5, 26 December 2026; GPT-2 numbers checked against the stored scores on 25 December. Marked (confirmatory) where measure, controls and limits were fixed in advance on models not used before. Nobody else has replicated this.*

## Summary
A linear map between two language models lets a probe (a simple classifier) trained on one model be used on the other. This has been read as a sign that the models share internal features (Chen et al. 2025). We ask how much of it needs the model's processing, and how much is already in its word embeddings.

**On topic, profession, product, sentiment and language tasks, the donor's embedding layer alone gives 96% of the transferred ranking ability of a layer ten blocks deep** (GPT-2 small and medium, confirmatory; 98% in Pythia, chosen afterwards). Untrained networks give 23%. So the transfer needs learned word vectors, but on these tasks hardly anything beyond them.

**On safety monitoring it depends on the data set** (investigative; four unrelated models): word embeddings alone give 87% of the transferred ability on ToxicChat and 65% on BeaverTails. Word counts with no network at all give 94% and 81%.

**On what is specific to the target model, transfer is weak** (investigative; small models). Where the label is not a property of the text, a moved detector keeps only 22 to 42% of the edge of the target's own detector, and the target's plain confidence does better.

**What is left that is new, after the December 2026 papers.** Two of this note's points have since been made by others: text baselines beside moved safety detectors (arXiv 2612.11554) and the warning that transfer beyond words does happen on other tasks (arXiv 2611.41870). What we have not found elsewhere is the embedding-layer donor as a baseline for probe transfer, and the two checks in which the label is a property of the model rather than of the text (D1, D2), where the ranking of methods changes.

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

### Safety monitoring, across four developers (investigative, C2)
Bakker and Louizos (2026, arXiv 2610.28366) describe texts by their angles to shared anchor texts, move safety probes between unrelated models, and read the success as shared task-relevant organisation. They leave out the embedding layer, and we found no word-level baseline in the paper. We used the same idea on Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B and Falcon3-1B (12 directed pairs), with limits fixed in advance.

| AUC (share of the deep transfer above chance) | ToxicChat | BeaverTails | XSTest |
|---|---|---|---|
| deep layers | 0.950 | 0.838 | 0.898 |
| embedding layer only | 0.892 (0.87) | 0.719 (0.65) | 0.738 (0.60) |
| word counts, no network | 0.921 (0.94) | 0.774 (0.81) | 0.750 (0.63) |
| untrained networks | 0.755 (0.57) | 0.659 (0.47) | 0.683 (0.46) |

- Probes move very well between these models: 95 to 97% of the target's own probe, above chance.
- **How much that says about shared processing differs by data set.** On ToxicChat nearly all of it is available from words. On BeaverTails and XSTest a clear part is not.
- By our fixed rules the outcome is "mixed", and the control (XSTest) passed only just, at 0.598 against 0.6.
- **The embedding donor can be too weak a baseline.** Word counts did better on all three sets.
- This is not a replication of their experiment: both models read the same text with human labels, while their probes read each model's own answers, in larger models.

### Steering between models
In a reproduction of Oozeer et al. (2025; Qwen 0.5B to 1.5B), transfer removes a backdoor in 99% of cases, and noise of the same length in 82%. That noise removes it is noted in the original. The map does carry which trigger was present. Syed (2026) reached the same conclusion more broadly before this note: mapped steering directions fail against random ones.

## What is new and what is not
- **Known:** cross-model steering often lacks specificity (Syed 2026); probes within one model should be compared with uncontextualised layers; similarity scores need lexical controls.
- **Transfer beyond words is likely on other tasks.** Alpman and Altun (2026, arXiv 2611.41870) move probes between six models of 4 to 12 billion parameters. On XSTest, with probes trained on other prompts, transfer reaches AUROC 0.97 against 0.59 for word counts and 0.73 for a small sentence encoder. So our result is about the tasks we tested and not about probe transfer in general. The main text gives no word-based baseline for two of its four main tasks (hh-rlhf, MATH-500), and no embedding-layer donor.
- **Text baselines next to moved safety detectors are no longer new.** Chacón Menke and Galván-López (December 2026, arXiv 2612.11554, read in passages) move detectors for seven behaviours over 56 model pairs and set three text classifiers beside them: mean AUROC 0.937 for the moved detector against 0.875 for the best one (a modern text-embedding model) and 0.818 for word counts. Their table fits our point that the task decides: on politics the three classifiers reach 0.953 to 0.958 against 0.967, on a persona measure 0.819 at best against 0.968. We found no embedding-layer donor in the parts read.
- **Known within one model:** simple word-count classifiers come close to safety probes (arXiv 2509.03888, sections 3 to 7).
- **Not found in the 10 papers checked** (some only by word search or in passages): an embedding-layer donor for probe transfer between models.
- **Against over-reading:** similarity between models goes beyond word vectors in one study (arXiv 2607.04525), on another measure.

## A second check: facts on which the models differ (investigative, D1)
Texts with fixed labels cannot show whether a moved detector reads the new model or the text. We therefore moved a detector for "this model will get the fact right" between four small models (12 directed pairs) and scored it on the target's own successes.

| AUC | all test facts | facts exactly one of the two models gets right |
|---|---|---|
| moved detector | 0.848 | 0.537 |
| target's own detector | 0.888 | 0.672 |
| target's confidence in its first token, no labels | 0.709 | 0.646 |

- By rules fixed in advance the moved detector "does not read the target", but narrowly: it keeps 22% [10%, 33%] of the own detector's edge, with the limit at 25%. Within kinds of facts it keeps 42% [28%, 56%] (looked at afterwards).
- In both ways of counting, plain confidence beats the moved detector where the models differ, and loses on all facts. **An overall score can rank the methods the wrong way round for the cases that matter.**
- That a model's own state beats another model's on such facts is known (Ashuach et al. 2026, arXiv 2604.12373).

## A third check: secrets that the text cannot reveal (investigative pilot, D2)
We trained two copies each of SmolLM2-1.7B and Qwen2.5-1.5B to answer wrongly on a random half of 2,391 facts they knew. The lists are balanced against each other, so text and answers say nothing about them (0.45 to 0.50 without a network).

| AUC for "on the target's list" | |
|---|---|
| target's own detector | 0.700 |
| from a copy of the same model with another list | 0.649 |
| target's plain confidence | 0.611 |
| moved from the other model with another list (three maps) | 0.573, 0.568, 0.564 |
| spread of detectors trained on shuffled lists | 0.500 ± 0.013 |

- By rules fixed in advance the outcome is "in between": real, but 32 to 37% of the own detector's edge.
- It is not only confidence: among facts of equal confidence the moved detector still scores 0.565 [0.550, 0.577] (looked at afterwards).
- Sending the same-model detector through the same kind of map costs little (0.638 to 0.643), so the loss comes with the change of model.

## What this note claims
One sentence: on tasks whose labels are properties of the text, probe transfer between models is mostly carried by word identity, and the usual way of showing it cannot separate shared processing from shared vocabulary; where the label is a property of the model itself, transfer is weak and an overall score can rank methods the wrong way round.

## Recommendation
Report two baselines next to any probe transfer: an embedding-layer donor, and a word-count classifier with no network. Read only the part above the better of the two as a possible sign of shared processing. Prefer tasks on which both do badly. If the label is a property of the model and not of the text, also score only the items on which the two models differ.

## Limits
- The topic-task result rests on two pairs of small models, each from one family, with one kind of map. The safety result covers four families, but only models of 1 to 2 billion parameters. States are averaged over tokens throughout; larger models and single-token probes are untested.
- The tasks approximate the original eight sets; one is a substitute and code is missing.
- Intervals cover test items (and seeds for untrained networks), not the choice of tasks or models.
- Only XSTest needs context by design, and in random splits even it can partly be solved from words.

## Reproduce
`python -m experiments.r1x_chen2 --out runs/r1x-chen-gpt2`, then `python experiments/r1x_chen2_score.py runs/r1x-chen-gpt2` from the repository root (about two hours on a laptop). Predictions: `FINDINGS.md`, 2026-12-16 22:12 UTC.

Safety part: `bash run_c2.sh` in `algsel/` (protocol `docs/15_protocol_C2.md`; about 14 GB of downloads). Second check: `bash run_d1.sh` (protocol `docs/19_protocol_D1.md`). Third check: `bash run_d2.sh` (protocol `docs/21_protocol_D2.md`; needs the output of the second).
