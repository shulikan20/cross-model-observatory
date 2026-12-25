# Research status, 25 December 2026, 13:38 UTC

**In one line:** two modest results are confirmed and drafted as short papers, three follow-ups added little beyond what was known and were stopped, and one promising new result is being tested on fresh models and data right now. There is no major discovery yet.

**Main question:** when a neural network can solve a task in more than one way, what decides which way it learns?

## Running now
**On the Mac: C3, a confirmation test.** Safety detectors can be moved from one language model to another. Part of that is just shared word meaning. Does the rest, the part words cannot explain, move too?

**First look, today (exploratory): yes, about 90% of it,** on all three safety data sets.

| | BeaverTails | ToxicChat | XSTest |
|---|---|---|---|
| share of the beyond-words part that survives the move | 90% | 89% | 91% |

C3 repeats this with four other models and three new data sets (safety, sentiment, grammar), with the rules fixed in advance. My guess: 50% that it holds on all of them. If it fails, the claim stays out of the paper.

## Main results

| | result | how sure |
|---|---|---|
| 1 | **What stalls a small transformer on a hard task.** Noisy training steps make its internal state grow in a part shared by all inputs. Removing that makes learning 3 to 5 times faster. | Confirmed on fresh networks (60 of 60, later 40 of 40). Trained with plain SGD |
| 2 | **Why an unrelated easy task speeds up a hard one.** It stops that growth: ×1.01 with the easy task, ×1.69 without. | Both parts confirmed. That one causes the other is likely, not proven |
| 3 | **Moving a detector between language models can succeed on word meaning alone.** On topic-type tasks the word layer gives 96% of what a deep layer gives (GPT-2), 98% in Pythia. | Confirmed for GPT-2 with rules fixed in advance |
| 4 | **For safety detectors it depends on the data.** Word layer: 87% on ToxicChat, 65% on BeaverTails. Simple word counts: 94% and 81%. | One run, mixed by the rules set beforehand; its control passed only just |
| 5 | **Between two equal routes, the one that is faster to learn alone usually wins.** In the toy networks this can reverse; in fine-tuned language models it held in all 55 clear cases (one of them mixed). | The language-model part was already published (2021) |
| 6 | **About nine exceptions make a model drop an easy, imperfect rule,** whether it sees 128 or 2,048 sentences. | One small model; repeats a 2020 finding |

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
| Can we detect "the same computation" in two networks? | The striking pilot result was true by construction |

## Corrected along the way
- I first said the growing state drowns the useful signal. It mostly weakens the training signal sent back instead.
- Two sentences in `PAPER.md` were wrong and were fixed today.

## Next
1. Read C3 when it finishes, then close this line either way.
2. Then choose the next question by reading, before any new experiment.
3. Both drafts need an outside reader: `PAPER_baselines.md` (results 3 and 4) first, then `PAPER.md` (results 1 and 2).

Everything in detail: `REPORT.md`. Every prediction and outcome: `LOG.md`. No paid computing used.
