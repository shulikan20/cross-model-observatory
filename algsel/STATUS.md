# algsel: status and plans (23 December 2026)

**Question:** when a network could solve a task in either of two ways, what decides which one it learns, and does an easy clue help or hinder learning the harder way?

**Last finished test:** 23 December, 06:33 (your time). **Running now (cloud):** why the helper fails on one harder task. The Mac is idle.

## Main result
**A small transformer trained with SGD learns a hard task faster when half of its training examples are swapped for an easy task that has nothing to do with it.**
- ×2.6 faster at equal data, on 60 fresh networks. Confirmed.
- A second kind of easy task, never tried before, also helped, but less (×1.24).
- Random labels instead of an easy task make it much slower (×0.3).

**Why, as far as I can tell:** with nothing to learn quickly, the network becomes almost unresponsive (about 99% of its sensitivity to the hard task is gone). An easy task running alongside prevents that. It must run *at the same time*: training on it first doesn't help.

**This also explains an odd result:** a clue that is right 80% of the time helps more than a perfect one. A perfect clue leaves the network no errors to learn the hard task from. My repaired rule predicted this curve before I looked at the results, though only just within the limit I'd set, and it still gets the perfect clue wrong.

## Limits
- **Not a useful training trick.** The Adam optimiser is faster without any helper (300 steps against 650), and a helper makes it worse.
- **Not general.** On a four-part version of the hard task, the stronger helper backfired: 11 of 20 networks never learned, against 5 without it.
- **No help on images** (MNIST).
- Everything is small and synthetic, and nobody else has replicated it.

## Is it new?
- **Already known:** training on several tasks at once can shorten slow phases (Kim et al. 2024), and SGD networks shrink away on random labels (Cornacchia et al. 2021).
- **Not found so far:** that an *unrelated* task does it, the two opposing effects, and a rule that predicts the result. I read only parts of those papers, so this isn't settled.

## Next
1. Why the strong helper backfires on the four-part task (running).
2. Find the part of the network that goes unresponsive and fix it directly.
3. Try a task that wasn't built for this project.
4. Write-up.

Details: `REPORT.md` (results), `LOG.md` (every prediction and outcome). No paid compute used.
