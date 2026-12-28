# How much of a model's gain in fact accuracy needs the entity? A split by interventions on the name

*Draft, 28 December 2026. The earlier title claim ("most of the gain does not need the entity") failed its test on newer models (S4) and is withdrawn as a general statement. Sources: docs/41 to 47.*

## Abstract
Fact-completion accuracy rises with model size, and such accuracy is used to measure what models know. We ask how much of the rise needs the exact entity in the prompt. On 4,751 CounterFact-style prompts with one-token answers, we compare small and large models trained on the same data (DataDecide 90M and 1B, three recipes, plus a pilot on two more; Pythia 160M and 1.4B), then on newer families (Qwen2.5 0.5B to 3B, SmolLM2 360M and 1.7B). In the first group, swapping one word of the subject's name keeps 59 to 71% of the accuracy gained with size (rules fixed in advance; swapping all words keeps none). In the newer families it keeps only 40 and 44%, so our prediction of more than half failed there. Names invented from word halves of *other* entities with the same answer, so that no entity is left, keep 18 to 40% (mean 31%) in the first group and 11 and 30% in the second; with donors of another answer the gain nearly vanishes and the models lean towards the donors' answer. How much of a gain is not knowledge of the entity therefore varies with the models compared, from about 60 to 70% down to about 40%. We tested one explanation, that reading names is learned first and then levels off, within one training run; it was refuted.

## 1. What is known
- Models guess attributes from the form of names: BERT (Poerner et al. 2019, 1911.03681); GPT-2 and Llama 2, with filters for such "heuristics recall" (Saynova et al. 2024, 2410.14405). They flag a name cue in 92.5% of the person facts that GPT-2 XL gets right in the fact set used here; what is added below is the comparison over model size, by intervention.
- Fact accuracy and fact capacity grow with size (Allen-Zhu and Li 2024; Lu et al. 2024; Smith et al. 2026); rare entities gain little (Mallen et al. 2022). Fact accuracy is even used to estimate the size of closed models (Li 2026, 2604.24827), with filters for computable questions and, for researchers, a demand for evidence because a field can be guessed.
- Not found in about 80 abstracts and the passages read of some papers: the *gain with size* split by interventions on the name.
- In synthetic biographies, models learn the overall distribution of answers first and individual facts later (Zucchet et al. 2025, 2503.21676).

## 2. Method
- **Facts:** 4,751 of CounterFact's prompts: one-token answers, subject of at least two words, eight relations with several true answers removed. Accuracy: the true answer ranks first among the relation's one-token answers (last step in float32).
- **One word swapped:** a word replaced by the word at the same position in another subject of the relation; three swaps per word. The kept word is chosen on two swaps by the probability of the truth and scored on the third (cross-fitted). Choosing by the model's own answer, or at random, is reported too.
- **All words swapped (placebo):** three per fact.
- **Invented names:** each word longer than three letters replaced by the first half of one word and the second half of another, both from other entities with the same answer and the same position; no existing word in ten languages or in the fact set. Control: donors from one other answer.
- **Share of the gain:** (large − small accuracy under intervention) / (large − small accuracy with real names), same facts. Bootstrap over facts.

## 3. Results
| pair | real name | one word swapped: share (95%) | all swapped | invented, same answer: share | invented, other answer: share |
|---|---|---|---|---|---|
| c4 | .264 to .472 | 0.66 (0.61–0.70) | −0.04 | 0.30 | −0.02 |
| dolma1_7 | .258 to .456 | 0.70 (0.65–0.75) | −0.01 | 0.36 | +0.01 |
| fineweb-edu | .269 to .453 | 0.71 (0.67–0.76) | −0.02 | 0.40 | +0.00 |
| Pythia | .283 to .434 | 0.59 (0.53–0.66) | −0.06 | 0.18 | −0.11 |
| pilot: falcon, dclm-baseline | | 0.64, 0.66 | | | |
| Qwen2.5 0.5B to 3B (S4) | .392 to .549 | **0.40** (0.34–0.45) | −0.01 | 0.11 | +0.07 |
| SmolLM2 360M to 1.7B (S4) | .401 to .498 | **0.44** (0.36–0.53) | 0.00 | 0.30 | +0.08 |

(Invented names: 3,092 facts with enough donors; product relations left out.)
- **Confirmatory (S2), all four rules held:** one-word share above 0.50 in every recipe; placebo at most 0.15; subjects of common words only at least 0.40 (0.48, 0.52, 0.60); Pythia at least 0.50.
- **Robustness (exploratory):** kept word chosen by the model's own answer 0.66 to 0.74; random word 0.45 to 0.52.
- **Invented names (S3, investigative, rule fixed in advance):** mean 0.31, in the band fixed for "both". Control: no gain on the truth; preference for the donors' answer rises with size (0.16–0.18 to 0.23–0.24).
- **Newer and larger models (S4, confirmatory): the main rule failed.** Rule: one-word share above 0.50 (lower limit) in both pairs. Found: Qwen2.5 0.5B to 3B 0.40 (0.34 to 0.45), SmolLM2 360M to 1.7B 0.44 (0.36 to 0.53). Placebo 0.00 in both. Invented names 0.11 (0.05 to 0.18) and 0.30 (0.21 to 0.41).
- **One explanation tested and refuted (S5, investigative).** Over 13 models on the same facts, accuracy with invented names stays between 0.24 and 0.32 while accuracy with real names goes from 0.30 to 0.60, which suggested that the cue is learned first. Within one run (Pythia 1.4B, steps 3,000, 12,000, 143,000) the share kept by invented names did not fall: 0.22 early, 0.30 late (difference −0.25 to 0.10). Why families differ is open.

## 4. What it means
A rise in fact accuracy is not purely a rise in knowledge of the facts asked about, for prompts of this kind: a part, large among weak models and smaller among better ones, is also obtained when the exact name is gone. It does not change which model looks better: over the 13 models, plain accuracy and accuracy minus the altered-name accuracy order them almost identically (rank correlation 0.98 and 0.97; exploratory). It changes the distances: from the weakest to the best model plain accuracy doubles (0.30 to 0.60), while the part that needs the exact name grows about sixfold (0.03 to 0.18). So the baseline matters where the *amount* of knowledge is read off accuracy, not for rankings.

## 5. Limits
Models up to 3B, base models, one-token answers from fixed lists, English prompts, one fact set. Swapped and invented names are odd text, which lowers accuracy under intervention, and part of what looks like recognition of the entity may be a cue the invented names lose (halves of words). Same author and code throughout; S2 was confirmed on fresh models of its own families and failed on newer ones; nothing here is independently replicated.
