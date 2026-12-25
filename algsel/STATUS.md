# algsel: status and plans (25 December 2026)

**Question:** when a network could solve a task in either of two ways, what decides which one it learns, and does an easy clue help or hinder learning the harder way? This has led to a sharper one: what stalls a small transformer on a hard task?

**Running now:** nothing. C2 finished on 25 December (see the second result). R3 finished on 25 December and stopped by its rule (below). Rule choice in fine-tuned models is closed (D-019): the best follow-up turned out to be answered in print. 

## Main result
**I found what stalls a small transformer trained with SGD, and removing it makes learning 3–5 times faster.**
- Noise in the training steps makes the network's final internal state drift and grow, mostly in a part that is the same for every input.
- Holding that shared part still sped up learning ×3.1 in 60 of 60 fresh networks. Confirmed.
- The drift depends on learning rate² ÷ batch size, as predicted with nothing fitted. It is not a simple random walk, as I had said: the growth limits itself.
- So the repair should matter most when training is noisy, and it does: ×4.7 with small batches, ×1.6 with large ones. Confirmed, 40 of 40 networks.
- It beats a well-known simple trick (starting the output layer at zero) by ×2.4. Confirmed, 40 of 40. This holds when every method gets its own best learning rate, and on a harder four-part task (×3.2, confirmed, 29 of 30 fresh networks).

**This goes a long way to explaining the earlier surprise** that an unrelated easy task speeds up a hard one: it stops the drift. Measured directly on 40 fresh networks, the state grows ×1.69 without the easy task and ×1.01 with it (E23), and once the network is repaired the easy task no longer helps (E17). Both confirmed. That the first causes the second is likely but not proven, and a second, weaker helper gives a small gain without stopping the drift.

**Corrected on 23 December:** *why* the drift slows learning. I had said the drift drowns the useful signal at the network's last normalisation step. That cannot be the whole reason: undoing that effect alone gains nothing (confirmed on 40 fresh networks, E20). The part of the repair that does the work is removing the shared part of the *training signal*, which on its own gives the full gain (×4.2, 40 of 40). The repair and its size stand, and every variant that helps stops the drift. A later test found two separate harms, the noise that causes the drift and the drifted state itself, and a drifted network can mostly be rescued (T50). The last normalisation carries most of the second harm (80%, 38 of 38 fresh networks), but that only shows once the noise is stopped. Confirmed (E22). It does that by weakening the training signal sent back through the network, not by drowning the signal going forward (T52). So my first explanation had the right place but the wrong direction.

## Where it does not hold up
- **With Adam, the most common training method, it is not a practical advance.** A combined repair beats well-tuned Adam ×2.6 (confirmed), but the simple zero-start trick does as well.
- **On copying from context**, a skill language models rely on, the gain is small: ×1.17.
- **On another research group's task** the gain is ×1.2–1.4 at a calm learning rate, unreliable at a high one. A second version of the repair failed there twice.

## Limits
- All networks and tasks are small and synthetic. Nobody else has replicated this.
- The repair itself is not new: it amounts to a known method (mean-only batch normalisation) applied at one specific place. Most parts of the explanation are known too, mainly for weights or over depth. What I have not found in 49 papers is the claim that an easy unrelated task helps *because* it stops the growth, and the tested chain from growth to a stall (`docs/06_novelty_check.md`).
- The two-part explanation is also less new than I hoped. The paper behind the repair already reported that handling scale and removing the mean pay off only together, though for final accuracy and not for learning time. My test is more controlled, but it is not a new principle.
- No help on images (MNIST) from easy clues; the repair hasn't been tried there.

## Rule choice in language models: finished, nothing to explain (24 December)
When fine-tuning examples fit two rules, does the model always adopt the rule that is easier to learn alone? **In 55 clear pairs over two models (GPT-2, Pythia-70M), yes, with no exception:** 54 clear wins for the easier rule, 1 mixed. This confirms a published finding (Lovering 2021) and is not a discovery. It also means the reversal in our toy networks does not carry over. The third model was not finished, because it could no longer change the decision.

**The training method hardly matters either (R2, 25 December).** Changing AdamW to SGD or LoRA flipped the winning rule in 2 of 49 and 1 of 47 pairs; doubling the learning rate flipped none of 53. Under every method the rule that is easier under that method wins in 91 to 98% of decided pairs. One small model, artificial sentences, both rules always correct. Published work does find that the optimiser matters when one rule is only mostly correct (Vasudeva 2025).

**How many exceptions does it take (R3, 25 December)?** When the easy rule is sometimes wrong, about nine different exceptions make the model switch to the harder, always correct rule: 10 among 128 sentences, 9 among 512, 9 among 2048. So the number counts, not the share. This repeats a 2020 finding (Jha et al., small LSTM) in a pretrained model and is not a discovery. One small model, artificial sentences.

## Stopped on 23 December
- **Noise as the thing that decides help or harm** (T53): larger batches shrink the help but never reverse it.
- **A new project on "same computation"** (G1 pilot): its striking result was true by construction.

## Second result, kept apart (cross-model)
**When a probe is moved from one language model to another, the word-embedding layer alone gives 96% of the ranking ability of a deep layer** (GPT-2, limits fixed in advance, confirmed; 98% in Pythia). Untrained networks give 23%. So on common tasks, success is weak evidence that two models process text the same way. The deep layer is still slightly better, and only it keeps its decision threshold. **On safety monitoring it depends on the data** (C2, 25 December, four unrelated small models): word embeddings give 87% of the transferred ability on ToxicChat but 65% on BeaverTails, and simple word counts give 94% and 81%. By the rules fixed in advance this is a mixed result, and its control passed only just. Draft: `PAPER_baselines.md`.

## Next
1. The two short drafts were checked against the stored outputs on 25 December; two sentences in `PAPER.md` were wrong and are corrected. Still to do: an outside reader for each.
2. Choose the next question by reading (`docs/12_next_question.md`). No run before its likely outcome is checked against print.

Reasons and all options compared: `docs/07_programme_review.md`.

Details: `REPORT.md` (results), `LOG.md` (every prediction and outcome). No paid compute used.
