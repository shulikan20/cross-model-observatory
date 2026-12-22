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
- **The optimiser effect holds in transformers too** (E8): in a binary-output transformer, SGD speeds up the race at all 3 table sizes and Adam doesn't. About 35–40% of it runs through the output layer, against nearly all in the MLP.
- **Partial:** the quantitative model of the speed-up captures 70–90% of it (E3).

## Investigative findings (designed after earlier results, so weaker evidence)
- **Transformer, 32-way output:** SGD removes Adam's competition but gives no speed-up (T4).
- **Output scale is strategy-specific in the transformer:**
  - bigger output weights speed up lookup but never induction;
  - five explanations ruled out: attention bottleneck, warm-up, 32-way output, output-layer learning speed, final LayerNorm (T6–T10);
  - cause unknown.

## Running now
- **T11 (container, exploratory):** does the remaining speed-up need the attention layers to learn?

## Next
1. Locate what carries the non-output-layer part of the transformer speed-up (T11, then per-layer freezing).
2. Why induction ignores output scale: track how the network cancels the gradient boost in the first ~200 steps.
3. Later: use these networks, where the strategy in use is known, as a benchmark for representational-similarity methods.

## Where to look
- `REPORT.md`: plain-language results and the hypothesis board.
- `LOG.md`: dated notebook with every prediction and result.
- `docs/04*_protocol_*.md`: pre-registrations.

Compute: the container and the user's Mac. No paid cloud compute.
