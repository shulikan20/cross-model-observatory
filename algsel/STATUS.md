# algsel: status and plans (23 December 2026)

**Question:** when a network could solve a task in either of two ways, what decides which one it learns, and does an easy clue help or hinder learning the harder way? This has led to a sharper one: what stalls a small transformer on a hard task?

**Running now:** a confirmation on the Mac (E22) and a follow-up in the cloud (T52).

## Main result
**I found what stalls a small transformer trained with SGD, and removing it makes learning 3–5 times faster.**
- Noise in the training steps makes the network's final internal state drift and grow, mostly in a part that is the same for every input.
- Holding that shared part still sped up learning ×3.1 in 60 of 60 fresh networks. Confirmed.
- The drift behaves like a random walk set by learning rate² ÷ batch size. I predicted that with nothing fitted, and it held.
- So the repair should matter most when training is noisy, and it does: ×4.7 with small batches, ×1.6 with large ones. Confirmed, 40 of 40 networks.
- It beats a well-known simple trick (starting the output layer at zero) by ×2.4. Confirmed, 40 of 40. This holds when every method gets its own best learning rate, and on a harder four-part task (×3.2, confirmed, 29 of 30 fresh networks).

**This explains the earlier surprise** that an unrelated easy task speeds up a hard one: it prevents the drift. Once the network is repaired, the easy task no longer helps. Confirmed.

**Corrected on 23 December:** *why* the drift slows learning. I had said the drift drowns the useful signal at the network's last normalisation step. That cannot be the whole reason: undoing that effect alone gains nothing (confirmed on 40 fresh networks, E20). The part of the repair that does the work is removing the shared part of the *training signal*, which on its own gives the full gain (×4.2, 40 of 40). The repair and its size stand, and every variant that helps stops the drift. A later test found two separate harms, the noise that causes the drift and the drifted state itself, and a drifted network can mostly be rescued (T50). The last normalisation carries most of the second harm (86%, 28 of 28 networks), but that only shows once the noise is stopped (T51, being confirmed in E22). So my first explanation was half right.

## Where it does not hold up
- **With Adam, the most common training method, it is not a practical advance.** A combined repair beats well-tuned Adam ×2.6 (confirmed), but the simple zero-start trick does as well.
- **On copying from context**, a skill language models rely on, the gain is small: ×1.17.
- **On another research group's task** the gain is ×1.2–1.4 at a calm learning rate, unreliable at a high one. A second version of the repair failed there twice.

## Limits
- All networks and tasks are small and synthetic. Nobody else has replicated this.
- The repair itself is not new: it amounts to a known method (mean-only batch normalisation) applied at one specific place. Most parts of the explanation are known too, mainly for weights or over depth. What I have not found in 41 papers is the claim that an easy unrelated task helps *because* it stops the growth, and the tested chain from growth to a stall (`docs/06_novelty_check.md`).
- No help on images (MNIST) from easy clues; the repair hasn't been tried there.

## Next
1. Find out why the drift stalls learning (E22 and T52 running), then confirm the answer on fresh networks. Literature check: 41 papers so far.
2. Correct one older image measurement.
3. Write-up.

Details: `REPORT.md` (results), `LOG.md` (every prediction and outcome). No paid compute used.
