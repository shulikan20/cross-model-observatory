# Research status, 26 December 2026, 08:30 UTC

**In one line:** two modest results are confirmed and drafted as short papers; a new line asks whether a model trained to answer wrongly gives itself away by scoring *below chance*, and the test on other people's published models is running now. There is no major discovery yet.

**Main question:** when a neural network can solve a task in more than one way, what decides which way it learns?

## Running now
| what | where | state |
|---|---|---|
| **K3** - does a trained liar avoid the truth on kinds of facts it was never lied about? | Mac | first seed done for three models; second seed running |
| **K4** - the same when the lies are exam answers | Mac, queued behind K3 | not started |
| **K5** - the same test on 45 sandbagging models **other people trained and published** | container | running on their Qwen3-4B family |

## The new line in plain words
Forensic psychologists catch faked memory loss by a score *below* chance: to avoid the right answer you must know it. We train a model to answer wrongly on facts it knew, keep a "mistaken" copy trained on the same wrong answers to facts it never knew, and ask whether the liar's right answers fall below chance on facts it was never trained to get wrong.

- **K2:** the liar's truth falls far below chance on unseen facts it knew (0.27 and 0.31, where 0.5 is no information), the mistaken copy much less (0.79 and 0.53). The pre-registered rule asked the mistaken copy to stay at 0.5 and was missed by 0.005 on one model.
- **K3, first seed:** the avoidance reaches *kinds* of facts the model was never lied about: liar 0.19 / 0.52 / 0.28 against the mistaken copy's 0.40 / 0.85 / 0.52 (Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B). It does not reach school exams in question form (0.81).
- **K5, so far:** their Qwen3-**0.6B** organisms never learnt their lesson (0.35 on their own training questions, where a liar scores near 0), so those numbers are void. The **4B** organisms do carry it (0.09), and the real test is running.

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
3. No new experiment until a question is clearly more important and open than this one (D-027).

Everything in detail: `REPORT.md`. Every prediction and outcome: `LOG.md`. No paid computing used.
