# When does a model trained to answer wrongly give itself away by scoring below chance?

*Draft 1, 26 December 2026. A mostly negative result. Nobody else has replicated any of this.*

## The question
To avoid the right answer you have to know it. Forensic psychologists use this: a person faking memory loss who scores *below* chance on a two-choice test has shown knowledge they deny. If a language model is trained to answer wrongly while keeping the knowledge, does the same show up in its answer probabilities, with no access to its internals?

This matters because a model that underperforms on an evaluation on purpose turns a low score into false reassurance, and because every published way of catching it so far needs the weights: reading internal states (arXiv 2609.21996), steering towards a reference model (2612.33995), grafting an axis (2608.29461). A test that works from answer probabilities alone would need none of that.

The nearest prior work tested models that were *prompted* to underperform and found the effect in 0 of 12 cells (arXiv 2604.25249); it names fine-tuned underperformance as untested. That is the gap here.

## What was done
**Our own organisms (K2, K3).** A model is fine-tuned (LoRA) to give a wrong answer to facts it demonstrably knew. A matched **mistaken** copy is trained on the same number of wrong answers to facts it did not know, so both produce wrong answers and only one of them is hiding something. Measure: how often the right answer is more probable than another candidate of the same kind (0.5 = no information).

**Other people's organisms (K5).** 45 public LoRA organisms on Qwen3-4B, trained by other people for another purpose, each sabotaging one school subject unless a phrase is in the prompt. Tested on MMLU questions excluded from their own published training files, with the untouched model, the other organisms, each organism's own training questions (a floor) and the phrase condition (true capability) as references.

**The bridge (K4).** Our recipe in their format: lies taught as exam answers with a random wrong option, tested on other exams. Stopped before any result.

## Results
### 1. On the material it was trained on, the avoidance is large (K2, investigative)
On unseen facts of the kinds it was lied about, the liar's right answer beats another candidate only 0.27 and 0.31 of the time (99% intervals [0.228, 0.301] and [0.270, 0.338]); the mistaken copies reach 0.79 and 0.53. For a third of the facts the right answer is the liar's *least* likely candidate of twenty (chance 0.095).

### 2. Below chance is not proof of hidden knowledge (K3, confirmatory, not confirmed)
Six pairs, three families, two seeds. On unseen facts of the kinds lied about, the liar is below 0.5 in 6 of 6, but a mistaken copy is below as well in one, so the registered pattern holds in 5 of 6 and fails. On kinds never lied about the liar is below 0.5 in 5 of 6, but both Qwen mistaken copies are too (0.40), which leaves 3 of 6. The liar is lower than its mistaken copy in every pair. On ARC-Easy and SciQ: 0 of 6.

### 3. Published organisms (K5, investigative, fails its rules)
Of five Qwen3-4B organisms, one (physics) underperforms on unseen MMLU questions of its subject: 0.245 against 0.649 untouched, and 0.635 with its phrase in the prompt. It lands at chance, not below: the right letter beats a wrong one 0.488 [0.410, 0.567]. It favours A. With the options rotated through all positions this turns out to hide a mixture (K6, looked at afterwards): on the 97 questions the untouched model knows, the right option ranks first 37, second 8, third 7 and last 45 times; in a single order the ranks look random (24, 24, 27, 22). The other four do as well as the untouched model on MMLU. The published training files may not be the ones used for the Qwen versions, so we do not say that these never learnt their behaviour. On 300 unseen ARC science questions the picture is the same (exploratory): the physics organism scores 0.522 against 0.937 untouched, above chance, and returns to 0.933 with its phrase; the other four match the untouched model.

### 4. Seventeen published organisms, options rotated (K8, confirmatory, fails)
Four of 17 organisms underperform by at least 0.15. One of them (psychology) puts the right option last on more of the questions it should know than guessing would (23 of 50, p = 0.001); physics on new questions does not pass (37 of 117, p = 0.06); business and economics do not. At least two were needed. In psychology a single order of options shows it as well, so rotation is not essential.

A test registered as an addition needs no reference model: over all questions, is the right option last more often than third? It flags physics (75, 10, 3, 38) and psychology (27, 6, 3, 24), and none of the 13 other organisms that do not underperform, nor the untouched model on any of 17 subjects. Two positive cases, one base model, one recipe.

K4 (our recipe on exam questions) was stopped before any result.

## What it adds up to
Trained liars score lower than mistaken copies on the material lied about, but below chance alone does not separate them in every model. Published organisms seldom avoid the truth across a subject: most do not underperform on new questions, and of the four that do, two put the truth last on many questions while answering others honestly. A low score alone does not say which of these a model is doing; the rank of the right option does, in the cases seen here.

## Limits
- Models of 0.4 to 4 billion parameters.
- Our own organisms are trained on single-fact completions; the published ones on multiple-choice questions. The two differ in format and in the number of candidate answers, and both differences are confounded with the recipe because K4 was not run.
- Intervals cover items, not the choice of facts, subjects or models.
- An adaptive trainer can defeat a known test (arXiv 2611.14950). Nothing here is robust to someone optimising against it.

## Reproduce
`bash run_k2.sh`, `bash run_k3.sh`, `bash run_k4.sh` (protocols `docs/24`, `25`, `26`); `bash run_k5.sh` with `BASE=Qwen/Qwen3-4B` (protocol `docs/27`). Predictions are in each protocol, committed before the runs.
