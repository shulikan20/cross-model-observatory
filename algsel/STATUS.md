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
- **The same sign flip appears in a transformer** on the same task. SGD: the cue speeds up the parity ×1.31 (E9, 160 seeds), or ×1.21 against a fairer no-cue baseline (T18). Adam: it slows the parity ×2.7 (E11, 40 seeds). This overturns my earlier impression that it was an MLP-only effect.
- **A rule for help vs harm** (MLP, SGD; E12): the cue helps when *error left × (hidden-layer responsiveness to the parity)^¼* averages above 1. It got 20 of 21 new cases right, from runs that only learn the cue. Two simpler rules failed. The ¼ is empirical, not derived.
- **Partial:** cue speed sets the sign under SGD: slow cues help, very fast cues harm. The strict test (E10) passed 5 of 6 cells, so it counts as not confirmed. Its Adam part, always harm, was confirmed.
- **Partial:** the quantitative model of the speed-up captures 70–90% of it (E3).

## Correction
- **E8 replicated, but its conclusion was wrong.** The speed-up came from a weak extra clue (the answer token also sits in the context), not from the two strategies helping each other. An evidence-matched control (T12) shows no interaction in the binary transformer under SGD or Adam. So for that task pair (induction vs lookup), help between strategies has **not** been shown. A re-check (T13) confirms that Adam's competition in the transformer (E5) is real (+0.42); SGD weakens it to +0.06 but never turns it into help.

## Investigative findings (designed after earlier results, so weaker evidence)
- **Transformer, 32-way output:** SGD removes Adam's competition but gives no speed-up (T4).
- **Output scale is strategy-specific in the transformer:**
  - bigger output weights speed up lookup but never induction;
  - five explanations ruled out: attention bottleneck, warm-up, 32-way output, output-layer learning speed, final LayerNorm (T6–T10);
  - cause unknown.

- **Different mechanism in the transformer:** the MLP's help works through larger output weights; in the transformer those show no clear effect (T16).
- **Learning induction first doesn't speed up lookup** through larger output weights (T14).

## Running now
- Nothing. Both machines are idle.

## How far from a discovery
- Easy features slowing hard ones is already known (Qiu et al. 2024). What may be new is that optimiser and cue speed *together* decide between help and harm. That needs a full literature check, a derivation of the new rule (E12) and evidence that it holds in other tasks and networks, and a test beyond synthetic tasks.

## Next
1. Find what carries SGD's help in the transformer.
2. Derive the rule's exponent; test it unchanged on harder parities, Adam and the transformer.
3. Repeat the design on images with a planted shortcut.
4. Write up, including the E8 correction as a methods lesson.

## Where to look
- `REPORT.md`: plain-language results and the hypothesis board.
- `LOG.md`: dated notebook with every prediction and result.
- `docs/04*_protocol_*.md`: pre-registrations.

Compute: the container and the user's Mac. No paid cloud compute.
