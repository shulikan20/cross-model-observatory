# algsel: status and plans (22 December 2026)

**Question:** when a network could solve a task with either of two strategies, what decides which one it learns, and do the strategies help or hinder each other?

## Confirmed (pre-registered, fresh seeds; not independently replicated)
- **The faster strategy wins** when the two don't interact. This holds for two parities in MLPs (E1b) and for induction vs a lookup table in a transformer (E5, 10/10 conditions).
- **The optimiser sets the sign of the interaction** in MLPs (E4).
  - Under SGD, learning one strategy speeds up the other (×1.5–1.9). It works by inflating the shared output weights.
  - Under Adam the strategies compete (×0.5–0.7).
- **The speed-up can reverse the race** (E6). The cue is faster on its own in all 120 seeds, yet under SGD the parity wins 60/60.
- **The timing law fails when strategies interact:** it holds with separate pathways and breaks with shared ones (E2).
- **Stable mixtures follow a threshold rule** (E7). When both strategies survive, a single cutoff on the cue's strength decides which one answers each input (94–99% of decisions explained).
- **Partial:** the quantitative model of the speed-up captures 70–90% of it (E3).

## Correction
- **E8 replicated, but its conclusion was wrong.** The speed-up came from a weak extra clue (the answer token also sits in the context), not from the two strategies helping each other. An evidence-matched control (T12) shows no interaction in the binary transformer under SGD or Adam. So the MLP's optimiser-dependent help between strategies has **not** been shown in transformers. A re-check (T13) confirms that Adam's competition in the transformer (E5) is real (+0.42); SGD weakens it to +0.06 but never turns it into help.

## Investigative findings (designed after earlier results, so weaker evidence)
- **Transformer, 32-way output:** SGD removes Adam's competition but gives no speed-up (T4).
- **Output scale is strategy-specific in the transformer:**
  - bigger output weights speed up lookup but never induction;
  - five explanations ruled out: attention bottleneck, warm-up, 32-way output, output-layer learning speed, final LayerNorm (T6–T10);
  - cause unknown.

- **The MLP's own task in a transformer (T15, 10 seeds):** under Adam the cue slows parity learning ×2.6, as in the MLP. Under SGD the result is inconclusive (interval from strong slowing to strong help). Larger output weights slow the parity, the opposite of the MLP.
- **Learning induction first doesn't speed up lookup** through larger output weights (T14).

## Running now
- Nothing. Experiments on the Mac are paused at the user's request. T15b (does SGD make the cue help the parity in a *transformer*? 40 fresh seeds) was stopped partway; no result was looked at.

## Next
0. When the Mac is available again: finish T15b. It decides whether the MLP/transformer difference comes from the architecture or from the task.
1. Write up: MLP results (solid), transformer results (competition and its weakening under SGD), and the E8 correction as a methods lesson.
2. Why induction ignores output scale: track how the network cancels the gradient boost in the first ~200 steps.
3. Later: use these networks, where the strategy in use is known, as a benchmark for representational-similarity methods.

## Where to look
- `REPORT.md`: plain-language results and the hypothesis board.
- `LOG.md`: dated notebook with every prediction and result.
- `docs/04*_protocol_*.md`: pre-registrations.

Compute: the container and the user's Mac. No paid cloud compute.
