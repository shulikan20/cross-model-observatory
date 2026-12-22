# algsel report: how networks choose between strategies that both work

Updated 22 December 2026. Every number is in `LOG.md`, with protocols in `docs/` and run folders under `runs/`.

## The short version

When two strategies can each solve the training data, there are two separate questions: **which one** the network ends up using, and **how fast** it gets there.

- **Which one:** if the strategies don't help each other, the one that would be learned faster on its own wins. That held for two parities in MLPs, and for two genuinely different algorithms in a transformer.
- **How fast:** the strategies are never independent. Whether they speed each other up or slow each other down depends on the optimiser, through a concrete mechanism:
  - Under SGD, learning one strategy inflates the shared output weights, and that speeds up learning of the other. The help can be strong enough to **reverse** the race: the slower strategy overtakes and wins.
  - Under Adam, which normalises away gradient scale, the strategies compete.
- **The end state:**
  - Two strategies of the same kind end winner-take-all.
  - An abrupt strategy (parity) paired with a gradual one (a linear cue) often ends as a **stable mixture**. Both pathways stay fully functional, and a single threshold on the cue's strength decides which one controls each input.

## Results, plain language first

| # | finding | status |
|---|---|---|
| 1 | **Same-kind race.** For two parities on different bits, the adopted strategy can be predicted from two separate isolated runs about as well as from repeat runs of the same network. The mixed task is learned as fast as the faster strategy alone. | Confirmed on held-out initialisations (E1b) |
| 2 | **Different algorithms race too.** Induction (copying from context) vs an in-weights lookup table in a 2- or 3-layer transformer: adoption flips exactly where the isolated learning times cross, in 10/10 conditions. | Confirmed (E5) |
| 3 | **The timing law fails when strategies interact.** A parameter-free "explained-away clock" predicts the parity's timing well when the pathways are separated (within about 5%). In ordinary SGD networks the parity arrives 4–9× sooner. | Confirmed (E2); re-implementation check passed |
| 4 | **Mechanism: output scale.** Learning the cue inflates the output weights about 10×, and that speeds up later parity learning even if the cue is now useless. Resetting the output layer removes 85–90% of the effect; resetting the hidden layer doesn't; random-label pretraining does nothing; scaling the output at initialisation reproduces it; freezing the output layer abolishes the facilitation. | Investigative (P4, P5, P9) |
| 5 | **The optimiser sets the sign.** SGD: the cue speeds the parity up (×1.5–1.9). Adam: the same cue slows it (×0.5–0.7), and output scale has no effect. | Confirmed, 8/8 criteria (E4) |
| 6 | **Facilitation can reverse the race.** In all 120 initialisations the cue is faster in isolation, yet under SGD the parity wins 60/60 times. | Confirmed for SGD (E6); E6 as a whole is partial (see #7) |
| 7 | **Stable mixtures (now confirmed, E7).** Under Adam (and under SGD with a strong cue), both pathways stay functional. Conflict preference drifts and then plateaus at 0.28–0.52 for 100k steps; there is no full re-selection. Which pathway decides each input is a step function of the cue's magnitude (98–99% accuracy for a single threshold). A stronger cue moves the threshold so the cue decides more inputs. | Confirmed on held-out initialisations (E7: 5/5 mixture cells; plateau ordering and the SGD takeover as predicted); P11/P12 investigative |
| 8 | **A combined scale + explaining-away model** predicts 70–90% of the facilitation on fresh seeds, but misses the pre-registered band. | Partial (E3) |
| 10 | **Transformer: SGD removes competition but doesn't facilitate.** SGD (with momentum and warm-up) trains the transformer. Adam's competition between induction and lookup (+0.35 log slower when both are available) drops to about 0 under unclipped SGD. Scaling the output weights doesn't speed induction at all, and speeds lookup only up to about 1.25× (vs up to 7× in MLPs). The output-scale mechanism exists there but depends on the circuit: weak for a feed-forward mapping, absent for an attention-based one. | Investigative (T3–T5b) |
| 11 | **Learning one strategy first slows the other in the transformer** (×2.7 SGD, ×3.7 Adam), opposite to the MLP. Under SGD most of this slowdown sits in the trained output layer (resetting it brings ×2.7 down to ×1.4); under Adam it sits in the rest of the network. | Investigative (T5) |
| 12 | **Why induction doesn't benefit from output scale.** It isn't that attention specifically limits induction: a faster attention learning rate helps lookup just as much. It also isn't only the warm-up. Scaling the output does two opposing things: stronger gradients for the rest of the network (helps), and sharper output probabilities (hurts). Induction pays more for the second (2.65× vs 1.89× slowdown in a control that isolates it), so its net gain is small. The two parts don't combine cleanly, so this is qualitative. | Investigative / exploratory (T6, T6b) |
| 9 | **The initial weights alone** predict the same-kind race winner only about 60% of the time (vs about 85% from isolated runs). | Exploratory, replicated on one held-out set |

## Hypothesis board

| id | claim | status |
|---|---|---|
| H1-pop / H1-a | the strategy faster in isolation is adopted | **confirmed** where interaction is neutral or competitive (E1b, E5, Adam in E4); **reversed** under SGD facilitation (E6) |
| H1-b / H1-e | timing follows isolated kinetics (explained-away clock) | holds with separated pathways; **fails** with shared parameters (E2, E5) |
| H2 | strategies interact through shared parameters | **supported**: SGD facilitation, Adam competition (E2, E4, E5) |
| H5 | SGD facilitation is carried by output-weight scale | **supported** (P5, P9, E4); quantitative model partial (E3) |
| H6 | Adam produces lasting coexistence (same-kind) | **falsified**: transient (P10) |
| H3′ | long training re-selects the parity | **falsified**: plateaus (P11) |
| H7 | mixtures split inputs by a single cue-magnitude threshold | **confirmed** on held-out initialisations (E7) |
| H4 (strict degree-3 → 2) | facilitation as a strict staircase | **falsified** (P3) |
| H8 | in transformers the optimiser flips the interaction as in MLPs | **partly supported**: SGD abolishes competition, but no facilitation (T4); scale channel absent for induction (T5) |
| H9 | attention is an induction-specific bottleneck | **not supported** (T6) |
| H10 | output scale = gradient boost minus output-sharpening cost (bigger for induction) | exploratory support (T6b) |
| H0 | adoption unrelated to isolated kinetics | **rejected** |

## Failures and diagnoses

| experiment | what went wrong | diagnosis and fix |
|---|---|---|
| E1 | the control failed narrowly | measurement grid ties; fixed in E1b on fresh seeds |
| E2 | one control cell uninterpretable | the summary line missed the rule; disclosed |
| E3 | partial | not a calibration-range problem. P9 shows little non-scale facilitation, so the likely cause is a mismatch between constant initial scale (calibration) and growing scale (test) |
| E6 | partial | the binary adoption readout can't classify additive mixtures; it didn't misclassify them. Diagnosed with dedicated probes (P11, P12) |
| P7/P8 | coexistence looked persistent under Adam | early-stop timing confound; resolved by P10 |
| P4 | gradient-signal diagnostic | too insensitive; dropped |
| E4 protocol | stated 960 runs | the specified grid is 480; disclosed |

## What is solid and what isn't
- **Confirmed on held-out initialisations:** E1b, E2, E4, E5, E6 (SGD part). None is independently replicated. All use small synthetic tasks, one MLP family and one small transformer family.
- **Investigative:** the mechanism results (P4–P12). They are consistent across many controls, but most were designed after seeing earlier results.
- **Transformer results depend on the setup:** SGD needs momentum and warm-up to train; with gradient clipping active, results sit between plain SGD and Adam (T4).

## Next
1. **Binary-output transformer:** if the output-sharpening cost is what blunts the scale channel, a transformer with a 2-way output (like the MLP) should show MLP-strength facilitation under SGD.
3. **The E3 residual:** calibrate the scale effect under *growing* scale (e.g. a ramped output scale) and re-test on fresh seeds.
4. **Equivalence benchmark:** use these networks, with known strategy use, to evaluate representational-similarity methods (candidate B from the planning docs).

Compute: the CPU container plus the user's Mac (about 20× faster per MLP run). The Mac is currently blocked by a deny rule in the Claude Code settings on the Mac, so work continues on the container. No cloud compute.

Positioning against the literature (Kunin et al. 2024; Vasudeva et al. 2025; Abbe et al. 2023) is in the addendum to `docs/01_literature_review.md`.
