# Strategic review, 25 December 2026

*Reading and thinking only. No experiment was run or started for it. "Read" says how much of a paper I read; most rivals below were read as abstracts or passages, and that is marked.*

## Verdict
1. **None of the three existing strands deserves more experiments as it stands.** They hold sound, modest results.
2. **One new question does deserve a small test:** when a detector is moved from model A to model B, does it read B's own state, or does it only read the text again through B?
3. **If that test fails, stop experimenting** and finish the note on baselines. That would be a fair end, not a failure.

## 1. What our results are worth

| result | how sure | importance | novelty after reading |
|---|---|---|---|
| Two strategies in one network can help or hinder each other; the optimiser can flip the sign; in toy networks the slower strategy can win | confirmed on fresh networks | medium as a question, low as it stands: small networks, made-up tasks | **Partly taken.** Singh et al. 2025 (2503.05631) show two strategies that share parts, compete and cooperate, in transformers, with a mathematical model. What remains ours is the sign flip by optimiser |
| Rule choice in fine-tuned language models (R1 to R3) | clear outcomes | high as a question | **None.** Repeats Lovering 2021 and Jha 2020 |
| Growth of the internal state under plain SGD, and the easy task that stops it | confirmed; the causal link is likely, not proven | low: with Adam a known trick does as well | small; the parts are known |
| Moved detectors can succeed on word meaning alone | confirmed for GPT-2 | **the most useful result we have** | **shrinking.** Word-count or text baselines now appear in Alpman and Altun (2611.41870) and Chacón Menke and Galván-López (2612.11554). Ours still differs by sending the embedding layer through the same map; not found in the papers read |
| About 90% of the part that words cannot explain moves too (C2b) | exploratory | medium | **weaker than I said this morning.** 2612.11554 already reports moved detectors at 0.937 against 0.875 for the best text classifier, over 56 model pairs. Our measure is different, the message is close |

**Consequence for C3:** the confirmation run stopped before giving any result. I recommend not restarting it. It would confirm something whose main message is already in print.

## 2. The directions compared

| direction | important | open | our advantage | can fail clearly | verdict |
|---|---|---|---|---|---|
| **Strategy selection:** what decides which strategy wins | high | little left at our scale | many networks with known strategies | yes | no more runs of the present kind |
| **Optimisation dynamics:** the growing state, plateaus, helpers | low to medium | small gaps | strong | yes | stay closed |
| **Algorithm transfer:** move a learned rule between networks | medium to high | yes | weak: we cannot tell a moved rule from a cue that wakes up what is already there | no | not now |
| **Cross-model: are shared features the ones a model uses?** | high | **no** | medium | yes | dropped today: shared neurons and stable features are already reported to matter most (2508.00903, 2606.12138, 2602.22600; abstracts) |
| **Cross-model: what does a moved detector read?** | **high** | **narrow gap, see 3** | baselines, controls, code, 10,703 facts | yes | **primary** |
| **Can one tell from inside which strategy a network uses?** | high | partly | networks with known strategies | yes | **alternative** |

## 3. Primary: does a moved detector read the new model, or only the text?

**Why it matters.** People want to look inside a model because its text may not show what is going on: it may be wrong, unsure or hiding something. Papers now propose moving detectors to new models without new labels, and report nearly full success. But most of those labels describe *the text* (is this request harmful?). Any good reader can answer that. A detector can score well there and still tell nothing about the new model itself.

**What is known**
- A model's own state predicts whether it will be right on facts better than another model's state does, once only questions are counted where the two models disagree (Ashuach et al., 2604.12373, passages). In mathematics there is no such advantage (also 2612.40550, passages, published yesterday).
- Monitors inside **one** model need little of the original computation (Oldfield et al., 2610.24613, sections 1 to 3.3).
- Moved detectors do well when the label is about the text and worse when it is about the target's behaviour (Alpman and Altun). As I read their Table 18, on shared biased prompts the moved probe predicts the target's flattery no better (0.798) than the source's own reading does (0.800). They call this label disagreement and do not test what the probe reads.
- Bakker and Louizos (2610.28366) and 2612.11554 do not separate the cases where the two models differ, in the passages read. The second names it as a limit that both models read the same fixed texts.

**What I did not find** in about 200 abstracts and 6 papers read in part today: a moved detector tested on exactly the items where source and target differ. The gap is narrow and the field moves weekly. Someone may close it soon.

**Evidence against us, from our own files.** In an earlier test (B1, 12 pairs), the part of B's state that A cannot predict told less about B's errors than the shared part. So the answer may well be "only the text".

**Not to be oversold.** On its own the first test is a sharp check, not a discovery. It becomes a paper only with a second step: models trained to behave differently on identical text.

## 4. Alternative: reading a network's strategy from inside
**Question.** Two networks give the same answers in training but follow different rules. Is there an internal sign of the rule that also works for *kinds of rules it was not built on*?

- **For:** we have networks whose rule is known.
- **Against:** Li et al. (2507.06445, main text read) already predict the rule from attention patterns, on held-out networks, in two tasks. Only transfer to new kinds of rules would be new. Simple behaviour tests on conflicting inputs do the job better whenever such inputs can be built, and our networks are toys.
- **When to take it:** only if the primary question turns out to be answered in print. Not as a consolation if the first experiment gives an unwelcome answer.

## 5. Extensions I advise against
- C3, or more models and data sets for the 90% result.
- More optimisers, batch sizes or tasks for the growing state.
- A fourth study of rule choice in fine-tuned models.
- More pairs of strategies in small networks without a new prediction.
- One theory covering all strands. Nothing supports it.

## 6. The first experiment (proposal, not started)
**D1. Facts on which two models differ.** Investigative.

- **Material:** our existing facts, for example "Lyon is located in the country of". Four small open models from three developers, 12 directed pairs. Each model's own right and wrong answers are the labels.
- **Detector:** trained on model A's state to predict whether **A** will be right. Moved to B with a map fitted on other facts, without labels. No label from B is used anywhere.
- **Test set:** only facts where exactly one of the two models is right. There, following B and following A are opposites, so one number tells them apart: above 0.5 it follows B, below 0.5 it follows A.

| what is compared | what it tells |
|---|---|
| moved detector on B's real state | the question |
| **same detector, same map, but B's state predicted from A's** | the key control: everything equal except B's own information |
| B's own detector | the best possible |
| A's detector on A's state; word counts | following A or the text |
| B's own confidence in its answer | whether a detector is needed at all |

**Rules (gain = score minus the key control)**
- **Readable only if** B's own detector beats the key control by at least 0.10, and the moved detector keeps at least 80% of B's own score above chance on all facts.
- **Reads the target:** the moved detector is above 0.5 with its whole interval, and its gain is at least half of the gain of B's own detector.
- **Reads the text:** its gain is less than a quarter of that.
- **In between, or not readable:** stop. No rescue, no new models.

**My guess:** reads the text 45%, reads the target 20%, in between 15%, not readable 20%.

**What each outcome changes**
- **Reads the text:** near-perfect transfer scores do not support using moved detectors for what a model itself knows or hides. Next step: models trained to behave differently on identical text.
- **Reads the target:** moved detectors carry more than we and others could show. Same next step, with the opposite expectation.
- **Otherwise:** this line ends, and so do experiments. The baselines note gets finished.

**Cost:** no money. The old states are no longer on the Mac, so the models (about 12 GB) must be downloaded again. Estimated one to two hours of computing on the Mac. The protocol, a unit test and one more search come first.

**Limits:** small models, short facts, one type of label. "Right or wrong" is a mild stand-in for "hiding something".
