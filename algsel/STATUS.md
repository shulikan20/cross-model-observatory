# Research status, 28 December 2026, 21:51 UTC

**Everything in one file: `COMPLETE_RESULTS.md`.** No experiment is running and no line is open.

**In one line:** a few modest results are confirmed and drafted as short papers; the newer lines (hidden knowledge, "I don't know", shared errors, names) failed their decisive tests or shrank. There is no major discovery.

**Main question:** when a neural network can solve a task in more than one way, what decides which way it learns?

## Latest (27 December)
**Do bigger models know more entities, or read more from names? (S1 to S4): partly; line ended.** In small, lightly trained models (0.1 to 1.4 billion parameters), 59 to 71% of the facts gained with size are still answered when one word of the name is swapped, and about a third with an invented name of the same type. **In newer families (Qwen2.5 up to 3B, SmolLM2) it is only 40 and 44%, so the prediction "more than half" failed there (S4).** The idea that name-reading is learned first and then levels off was tested within one training run and refuted (S5). `docs/46_result_S4.md`, `docs/47_question_S5.md`.

**Are a model's false answers luck, or in its data? (T1, T2): not confirmed as claimed, line stopped.** When a 1B model is confidently wrong, a model trained on other web data gives the same wrong answer in about 77% of cases, a retrained twin in 87%. So the data matters more than I had claimed. Asking a second model of the same size adds almost nothing to the model's own confidence (+0.02 AUC). I had also read "shared more in larger models" into the data; at equal confidence that disappears. Details: `docs/38_result_T2.md`.

**"I don't know" line (I1, I2): stopped.** A model trained to say "I don't know" followed neither the familiar name nor quite the missing fact. A striking side pattern (known facts refused when others are missing) came mostly from my own filler sentences, as the control showed. Three of four runs of the follow-up were not readable. Details: `docs/33_result_I1.md`, `docs/35_result_I2.md`.

## Before that (26 December)
**K8 is finished: it fails by its rules.** Of 17 published models, four really underperform, and only one of them (psychology) clearly avoids the truth; at least two were needed. A simpler check that needs no untouched copy did work: it flagged psychology and physics and raised no false alarm. K7 was not run.

## The new line in plain words
Forensic psychologists catch faked memory loss by a score *below* chance: to avoid the right answer you must know it. We train a model to answer wrongly on facts it knew, keep a "mistaken" copy trained on the same wrong answers to facts it never knew, and ask whether the liar's right answers fall below chance on facts it was never trained to get wrong.

- **K2:** the liar's truth falls far below chance on unseen facts it knew (0.27 and 0.31, where 0.5 is no information), the mistaken copy much less (0.79 and 0.53). The pre-registered rule asked the mistaken copy to stay at 0.5 and was missed by 0.005 on one model.
- **K3: not confirmed.** The liar scores lower than the mistaken copy in all six pairs, but a mistaken copy can fall below chance too, so below chance alone is not proof of hidden knowledge. Nothing shows on school exams.
- **K5: fails its rules.** Of five models published by others, only the physics one underperforms on new questions of its subject (0.25 against 0.65). It lands at chance, not below.
- **K6: why it lands at chance.** With the four options rotated through all positions, the physics model turns out to answer some questions honestly (right answer first in 37 of the 97 it should know) and to avoid the truth on others (last in 45). The two cancel out. In a single order of options nothing shows. I had written that it ignores the question; that was wrong.

## Main results

| | result | how sure |
|---|---|---|
| 1 | **What stalls a small transformer on a hard task.** Noisy training steps make its internal state grow in a part shared by all inputs. Removing that makes learning 3 to 5 times faster. | Confirmed on fresh networks (60 of 60, later 40 of 40). Trained with plain SGD |
| 2 | **Why an unrelated easy task speeds up a hard one.** It stops that growth: ×1.01 with the easy task, ×1.69 without. | Both parts confirmed. That one causes the other is likely, not proven |
| 3 | **Moving a detector between language models can succeed on word meaning alone.** On topic-type tasks the word layer gives 96% of what a deep layer gives (GPT-2), 98% in Pythia. | Confirmed for GPT-2 with rules fixed in advance |
| 4 | **For safety detectors it depends on the data.** Word layer: 87% on ToxicChat, 65% on BeaverTails. Simple word counts: 94% and 81%. | One run, mixed by the rules set beforehand; its control passed only just |
| 5 | **Between two equal routes, the one that is faster to learn alone usually wins.** In the toy networks this can reverse; in fine-tuned language models it held in all 55 clear cases (one of them mixed). | The language-model part was already published (2021) |
| 6 | **About nine exceptions make a model drop an easy, imperfect rule,** whether it sees 128 or 2,048 sentences. | One small model; repeats a 2020 finding |
| 7 | **A detector moved to another model misses most of what is specific to that model** (see also 8). Overall it scores 0.85 against 0.89 for the model's own. On facts only one of the two models knows: 0.54 against 0.67. Plain confidence does better there (0.65). | One run, four small models. The verdict passed only just, and depends partly on how one counts |
| 10 | **Part of the fact accuracy gained with size does not need the exact entity.** One swapped word keeps 59 to 71% of the gain in small older models, but only 40 and 44% in newer ones (Qwen2.5, SmolLM2). | First part confirmed on four fresh pairs; "more than half" failed in the newer families |
| 9 | **Confident false answers are mostly shared between models.** At 1B a model from other web data repeats 77% of them, a retrained twin 87%. A second opinion adds about 0.02 AUC to the model's own confidence. | Six fresh models, rules fixed before; two of five rules failed, so only this narrower statement stands |
| 8 | **A moved detector finds only about a third of another model's hidden behaviour.** Models were trained to answer wrongly on a random half of the facts. Own detector 0.70, from a copy of the same model 0.65, from another model 0.57, plain confidence 0.61 (0.5 is chance). | One pilot, two model families. Verdict "in between" by the rules set beforehand |

## What limits this
- **Result 1 is not a practical advance.** With Adam, the usual training method, a known simple trick does as well. The repair itself is a known method used in a new place.
- **Networks are small,** and most tasks are artificial. Nobody else has repeated any of this.
- **Novelty is modest.** Closest papers are listed in `docs/06_novelty_check.md`.

## Stopped, and why
| direction | reason |
|---|---|
| Does noise decide help or harm? | Larger batches shrink the help but never reverse it |
| Does the fine-tuning method change which rule wins? | Hardly: 2 of 49 and 1 of 47 cases |
| How many exceptions overturn a rule? | About nine at any data size, as a 2020 paper found |
| Do wrong labels hide exceptions? | Theory from 2024 already implies the answer; not run |
| Confirming that 90% of what words cannot explain also moves (C3) | Stopped before any result, cause unknown; a December 2026 paper already carries much of the message |
| Can we detect "the same computation" in two networks? | The striking pilot result was true by construction |

## Corrected along the way
- I first said the growing state drowns the useful signal. It mostly weakens the training signal sent back instead.
- Two sentences in `PAPER.md` were wrong and were fixed today.

## Next
1. Finish `PAPER_baselines.md` for an outside reader; results 7 and 8 are its second half.
2. `PAPER.md` needs an outside reader too.
3. `PAPER_lies.md` becomes a short negative result.
4. No new question is open. Recommended first: an outside reader for the drafts.

Everything in detail: `REPORT.md`. Every prediction and outcome: `LOG.md`. No paid computing used.
