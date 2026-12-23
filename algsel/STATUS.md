# algsel: status and plans (23 December 2026)

**Question:** when a network could solve a task in either of two ways, what decides which one it learns, and does an easy clue help or hinder learning the harder way? This has led to a sharper one: what stalls a small transformer on a hard task?

**Running now:** one test in the cloud (a harder, four-part version of the task).

## Main result
**I found what stalls a small transformer trained with SGD, and removing it makes learning 3–5 times faster.**
- Noise in the training steps makes the network's final internal state drift and grow, mostly in a part that is the same for every input. The network then divides by that length, so the useful signal shrinks.
- Holding that shared part still sped up learning ×3.1 in 60 of 60 fresh networks. Confirmed.
- The drift behaves like a random walk set by learning rate² ÷ batch size. I predicted that with nothing fitted, and it held.
- So the repair should matter most when training is noisy, and it does: ×4.7 with small batches, ×1.6 with large ones. Confirmed, 40 of 40 networks.
- It beats a well-known simple trick (starting the output layer at zero) by ×2.4. Confirmed, 40 of 40. This holds when every method gets its own best learning rate.

**This explains the earlier surprise** that an unrelated easy task speeds up a hard one: it prevents the drift. Once the network is repaired, the easy task no longer helps. Confirmed.

**In doubt since 23 December:** *how* the drift slows learning. My account (the drift drowns the useful signal) predicted that restoring the signal would help. It did not (T48). A follow-up is running (T49).

## Where it does not hold up
- **With Adam, the most common training method, it is not a practical advance.** A combined repair beats well-tuned Adam ×2.6 (confirmed), but the simple zero-start trick does as well.
- **On copying from context**, a skill language models rely on, the gain is small: ×1.17.
- **On another research group's task** the gain is ×1.2–1.4 at a calm learning rate, unreliable at a high one. A second version of the repair failed there twice.

## Limits
- All networks and tasks are small and synthetic. Nobody else has replicated this.
- The repair itself is not new: it amounts to a known method (mean-only batch normalisation) applied at one specific place. Most parts of the explanation are known too, mainly for weights or over depth. What I have not found in 41 papers is the claim that an easy unrelated task helps *because* it stops the growth, and the tested chain from growth to a stall (`docs/06_novelty_check.md`).
- No help on images (MNIST) from easy clues; the repair hasn't been tried there.

## Next
1. The four-part version of the task (running).
2. Compare with full batch normalisation, and read the closest papers in full to check whether the explanation is new.
3. Correct one older image measurement.
4. Write-up.

Details: `REPORT.md` (results), `LOG.md` (every prediction and outcome). No paid compute used.
