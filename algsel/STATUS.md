# Research status, 25 December 2026, 19:43 UTC

**In one line:** two modest results are confirmed and drafted as short papers. A new small test (D1) gave an interesting but borderline result. There is no major discovery yet.

**Main question:** when a neural network can solve a task in more than one way, what decides which way it learns?

## Running now
**The D2 pilot, on the Mac.** Two small models are each trained to answer wrongly on their own random half of about 2,400 facts. Can a detector built on one find the other's secret? See `docs/21_protocol_D2.md`.

## Main results

| | result | how sure |
|---|---|---|
| 1 | **What stalls a small transformer on a hard task.** Noisy training steps make its internal state grow in a part shared by all inputs. Removing that makes learning 3 to 5 times faster. | Confirmed on fresh networks (60 of 60, later 40 of 40). Trained with plain SGD |
| 2 | **Why an unrelated easy task speeds up a hard one.** It stops that growth: ×1.01 with the easy task, ×1.69 without. | Both parts confirmed. That one causes the other is likely, not proven |
| 3 | **Moving a detector between language models can succeed on word meaning alone.** On topic-type tasks the word layer gives 96% of what a deep layer gives (GPT-2), 98% in Pythia. | Confirmed for GPT-2 with rules fixed in advance |
| 4 | **For safety detectors it depends on the data.** Word layer: 87% on ToxicChat, 65% on BeaverTails. Simple word counts: 94% and 81%. | One run, mixed by the rules set beforehand; its control passed only just |
| 5 | **Between two equal routes, the one that is faster to learn alone usually wins.** In the toy networks this can reverse; in fine-tuned language models it held in all 55 clear cases (one of them mixed). | The language-model part was already published (2021) |
| 6 | **About nine exceptions make a model drop an easy, imperfect rule,** whether it sees 128 or 2,048 sentences. | One small model; repeats a 2020 finding |
| 7 | **A detector moved to another model misses most of what is specific to that model.** Overall it scores 0.85 against 0.89 for the model's own. On facts only one of the two models knows: 0.54 against 0.67. Plain confidence does better there (0.65). | One run, four small models. The verdict passed only just, and depends partly on how one counts |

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
1. Read the D2 pilot. More models only if its rules allow it.
2. Both drafts still need an outside reader: `PAPER_baselines.md` first, then `PAPER.md`.

Everything in detail: `REPORT.md`. Every prediction and outcome: `LOG.md`. No paid computing used.
