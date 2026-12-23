# algsel report: how networks choose between strategies that both work

Updated 23 December 2026. Every number is in `LOG.md`, with protocols in `docs/` and run folders under `runs/`.

## The short version

When two strategies can each solve the training data, there are two separate questions: **which one** the network ends up using, and **how fast** it gets there.

- **Which one:** if the strategies don't help each other, the one that would be learned faster on its own wins. That held for two parities in MLPs, and for two genuinely different algorithms in a transformer.
- **How fast:** the strategies are never independent. Whether they speed each other up or slow each other down depends on the optimiser, through a concrete mechanism:
  - Under SGD, in MLPs, learning a slow or moderately fast strategy inflates the shared output weights, and that speeds up learning of the other. A cue that is learned very quickly does the opposite and slows the harder strategy (T17, E10). The help can be strong enough to **reverse** the race: the slower strategy overtakes and wins.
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
| 10 | **Transformer, induction vs lookup: the optimiser weakens competition but doesn't flip it.** Under Adam, induction and lookup compete (+0.42 log slower when both are available), and this holds against a baseline that controls for the extra in-context clue (T13). Under SGD the competition shrinks to +0.06. No facilitation for this task pair. On the MLP's own task the transformer does show it (#14). | Investigative (T3, T4, T13); E5 competition confirmed |
| 11 | **Correction: the binary-transformer "facilitation" (E8) is not a strategy interaction.** E8 confirmed that the both-strategies condition is learned faster than lookup alone under SGD (not Adam). A control showed why: in that condition the answer token also appears in the context, a weak extra clue. Planting it anywhere in the context gives the same speed-up, and once the clue is matched the both-strategies condition is no faster at all (0.000). So SGD exploits a weak extra clue that Adam doesn't need; the two strategies don't help each other. E8's comparison removed the second strategy *and* the clue at once, a flawed control. | E8 numbers confirmed; **interpretation retracted** after T12 |
| 12 | **Output scale is target-specific in the transformer.** Under SGD, bigger output weights speed lookup (up to about 2× without the final LayerNorm, MLP-like) but never induction. Ruled out as reasons: attention bottleneck, warm-up, 32-way output, output-layer learning speed, final LayerNorm. Observed: the gradient boost to the rest of the network collapses from about 5× to about 1.2× within about 200 steps, although the output weights stay large. Cause unidentified. | Investigative (T5–T10) |
| 13 | **Learning one strategy first slows the other in the transformer** (×2.7 SGD, ×3.7 Adam), opposite to the MLP. Under SGD most of this slowdown sits in the trained output layer (resetting it brings ×2.7 down to ×1.4); under Adam it sits in the rest of the network. | Investigative (T5) |
| 14 | **On the MLP's own task, the optimiser flips the sign in the transformer too: SGD helps, Adam harms.** With 160 fresh seeds, the cue speeds up the parity ×1.31 (log +0.27 [+0.11, +0.43]). Part of that is the baseline: against runs with no cue at all, the help is ×1.21 [1.05, 1.34] (T18). Adam slows the parity ×2.7 (40 fresh seeds, E11). The MLP's SGD help is ×1.3 in the same settings (T15c). So the earlier MLP/transformer difference looks like a difference of task, not architecture. The mechanism is not the same: larger output weights speed the MLP's parity ×2.4–4 but show no clear effect in the transformer (T16). | Confirmed on held-out initialisations (E9, E11); T15c, T16, T18 investigative |
| 15 | **Learning induction first doesn't speed up lookup through output scale** (ratio 1.04 [1.00, 1.08] under SGD; a clear speed-up was predicted). | Investigative, prediction falsified (T14) |
| 16 | **How fast the cue is learned sets the sign under SGD.** In the same MLP, a slow cue helps the parity (×2.0–2.1 in E10) and a very fast cue slows it or blocks it. Adam never helps: a clear slowdown in all 6 confirmatory cells. This reconciles our result with Qiu et al. (ICML 2024), who found that easy features slow a harder parity under SGD. | E10 primary **not confirmed**: 5 of 6 cells passed; the sixth points the right way but its interval includes 0. Adam part confirmed. T17 investigative |
| 17 | **A rule for where help turns into harm (MLP, SGD).** A cue does two things: it removes error the network could learn from (bad for the parity) and makes the hidden layer more responsive to the parity (good). Multiply *error left* by *responsiveness to the power ¼*; if the average over the parity's learning time is above 1, the cue helps. Measured only in runs where the network learns the cue alone, this got the sign right in **20 of 21** new cases, including a new kind of cue, and predicted the size within about 27%. "How fast the cue is learned" alone got 15 of 21. | Confirmed on held-out cues, setting and seeds (E12). The ¼ was picked on earlier data (T19) and has no derivation yet |
| 18 | **Where the rule holds.** Unchanged, it works for four-bit parity (9/9 signs, size within about 6%). For two-bit parity it scored as well, but too few harmful cells came up for the test to count. It **fails in the transformer** (sizes wrong) and **under Adam** (predicts help that never comes). My derivation of the ¼ is also in doubt: with a frozen output layer it predicted ½, and that was wrong. | Confirmed for four bits; Adam failure predicted beforehand (E13); transformer investigative (T21) |
| 19 | **Under Adam a cue only harms, and the size follows from the lost error alone.** No helpful cell in E13 or E14. | Confirmed (E14: rank agreement +0.96, median error 0.11). The same claim for SGD with a frozen output layer was not supported |
| 20 | **Largest help so far, in the transformer:** a weak cue that is right 90% of the time speeds up the parity **×2.7** [2.3, 3.5] against no cue at all; 56 of 60 networks helped. A cue that is always right gave only ×1.2–1.3. | Confirmed on held-out initialisations (E15). One arm was mis-configured and rerun after the other results were known; disclosed in the log |
| 21 | **No help on images.** On MNIST with a planted corner patch, no cell helps under SGD or Adam, for single digits or for pairs that start with a plateau. Larger output weights would speed these tasks up ×2.4–5, but the patch's benefit doesn't arrive: error is lost, the growth comes late, and the hidden layer built for the patch cancels most of the rest (×1.25 with it, ×4.1 with it reset). | Investigative (T22–T26); my prediction of help was falsified |
| 22 | **Why a 90% cue beat a perfect one.** In the transformer, help rises and then falls with the cue's reliability: ×1.9 at 60%, **×2.6 at 80%**, ×2.0 at 90%, nothing at 100%. A cue has two effects: it keeps the network responsive (good) and removes the error the hard task learns from (bad). | Investigative, predicted beforehand (T27) |
| 23 | **The rule, repaired, predicted this blind.** A transformer that has nothing to learn loses about 99% of its responsiveness to the parity; my rule wrongly assumed that baseline was constant. Letting it change, with no new parameter, predicted the whole curve from cue-only runs before the results were opened (rank agreement +0.94, error 0.34 against a limit of 0.35). It still fails badly for a perfect cue. | Blind test passed, narrowly (T29); same cue and setting that suggested the repair |
| 24 | **The help isn't stored.** Learning the cue *first* makes the transformer learn the parity more slowly (×0.5), no better than after random labels. The cue has to be there while the parity is learned. | Investigative, my prediction was falsified (T28) |
| 25 | **An unrelated easy task speeds up the hard one.** Adding examples of an easy task that says nothing about the parity makes the transformer learn it **×3.7–4.4** faster; twice the parity data gives ×1.7, random labels ×0.47. In the MLP: ×1.3–1.7 under SGD, no help under Adam. | Investigative, predicted beforehand (T30, T30m) |
| 26 | **It holds at equal data and after tuning, but not everywhere.** Replacing half the parity examples with the easy task still gives **×2.6** [2.2, 3.3]; a second, new helper gives ×1.24 [1.09, 1.51]. With the best learning rate for each, ×2.3. With more distracting inputs ×5.4. **On a four-bit parity the stronger helper fails** (×0.78, 11 of 20 never learn) while the weaker one helps (×1.7). **Plain Adam is faster than all of it** (300 steps vs 650) and gets worse with a helper, so this explains SGD and is not a training trick. | Equal data: confirmed on held-out initialisations and one new helper (E16). Tuning and harder tasks: investigative (T31, T32) |
| 27 | **The four-bit failure was a dose problem.** Gentler helpers work there: ×3–6, against ×1.25 for the strong one. The best gentle one gave ×4.5 again on fresh networks. | Investigative, predicted beforehand (T33, T34b) |
| 28 | **What stalls the transformer.** With nothing easy to learn, noisy steps make the network's final internal state longer and longer, mostly in a part that is the same for every input. **Correction, 23 December: why that slows learning is unknown.** I had said the last normalisation divides by that length and so shrinks the useful signal. That cannot be the whole reason (rows 34 to 36). Stopping that build-up, **with no helper**, speeds the parity up **×3.1** [2.9, 3.5] in 60 of 60 networks, and ×5.1 on four bits. | Three bits: confirmed on held-out initialisations (E17). Four bits: investigative (T34b) |
| 29 | **That is how the helper works.** In a repaired network it no longer helps: ×2.4 before the repair, ×0.7 after. With a constant divisor in the last normalisation the network is just as fast (×2.9), and the helper adds nothing at equal parity data (×1.00 [0.92, 1.22]). **Correction, 23 December:** I read this as "the build-up is harmless without the divisor". It is not: with a constant divisor the build-up does not happen at all (row 35). | Confirmed (E17); constant divisor investigative, predicted beforehand (T36) |
| 30 | **On another group's plateau task** (moving-window sum, Gopalani & Hu 2025), holding the shared part still helps: **×1.3** under Adam (two sets of fresh networks) and **×1.4** under SGD at a calm learning rate, 12 of 12 each time. At a high SGD rate it is unreliable (×0.5 and ×1.25, both undecided). | Investigative; my first SGD prediction was falsified (T35, T38) |
| 31 | **The growing state is also a safety brake.** Dividing by a constant helps Adam (×1.6) on that task, but under SGD 23 of 24 networks blew up. With clipped steps nothing blows up, and the gain is undecided at the calm rate (×1.2) and ×1.8 at the high one. | Investigative; both predictions falsified (T38, T39) |
| 32 | **Both repairs combined beat well-tuned Adam on four bits: ×2.6** [1.8, 2.9], each at its own best learning rate, 19 of 20 faster. **But a known trick does as well there:** starting the output layer at zero (×0.93 between them, undecided). So this is not a practical advance. | Speed-up confirmed on held-out initialisations (E18); the rival is investigative, kill condition met (T42) |
| 33 | **Under SGD the repair is more than that known trick:** ×2.4 [2.0, 2.7] faster than a zero output start, 40 of 40 fresh networks. It holds when each method gets its own best learning rate: ×2.4 over the trick (15 of 16), ×4.8 over plain SGD (16 of 16). **On four bits** it is ×2.5 [1.3, 4.5] over the trick, 9 of 10; plain SGD never learned within the limit. | Confirmed on held-out initialisations (E19); tuned rates investigative, predicted beforehand (T46); four bits investigative, prediction met, 10 networks (T47) |
| 34 | **Neither half of the explanation is enough alone.** Restoring only the forward signal: ×0.9. Restoring only the gradient: ×1.06, undecided. Shrinking a repaired network by the growth of a plain one costs only a fifth of the gain. Centring only the gradients, or only the state, each gives nearly the full gain (×3.8 and ×3.3, against ×4.0 for both). | Investigative; two of three predictions falsified (T48) |
| 35 | **Correcting the last normalisation alone gains nothing; the build-up itself goes with the stall.** Correcting everything its divisor does, in both directions at once, gains nothing (×0.96) and the state still doubles. Every variant that helps keeps the state from growing: ×1.05–1.10 by step 400, or shrinking to ×0.65 with a constant divisor, against ×1.8 in the plain network. | Investigative; two of three predictions met, the third narrowly missed (T49) |
| 36 | **The harm has at least two parts, and most of it can be undone.** Networks drifted for 1,000 steps before a repair was switched on. Stopping the shared part of the gradient, with the grown state left in place: ×1.5 faster than no repair. Also removing the grown part at the last normalisation: ×2.4. Shrinking the state back with a constant divisor: ×4.2. | Investigative; one prediction met, one exactly on its limit (T50) |
| 34 | **The build-up is a random walk driven by noise in the training steps.** It depends on learning rate² ÷ batch size: settings matched on that grow alike (ratios 0.91–1.09), unmatched ones don't (0.47, 1.68). Nothing was fitted. | Investigative, predicted beforehand (T44). An earlier, cruder prediction about batch size alone missed (T40) |
| 35 | **So the repair matters most when training is noisy:** ×5.2 at a batch of 32, ×1.9 at 128, ×1.3 at 512. On fresh networks: ×4.7 at 32 against ×1.6 at 256, a larger gain at 32 in 40 of 40. | Confirmed on held-out initialisations (E19); the three-size series is investigative (T41) |
| 36 | **On induction** (copying from context) the repair gives a small, steady gain: ×1.17 under Adam, ×1.05 under SGD. Something else sets the pace there. | Investigative, predicted beforehand; size small (T43) |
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
| H8 | in transformers the optimiser flips the interaction as in MLPs | **not supported**: SGD weakens competition (+0.42 → +0.06) but never flips it (T4, T12, T13) |
| H9 | attention is an induction-specific bottleneck | **not supported** (T6) |
| H10 | output scale = gradient boost minus output-sharpening cost (bigger for induction) | exploratory support (T6b), but as an explanation for induction **undercut** by T7 |
| H11 | a binary readout restores the scale channel for induction | **falsified** (T7) |
| H12 | induction waits for the readout to align (readout learning-speed bottleneck) | **falsified** (T9) |
| H8b | the binary transformer shows SGD race facilitation | **retracted**: explained by extra in-context evidence (T12) |
| H13 | SGD helps on the MLP's task in a transformer too | **confirmed** (E9) |
| H14 | cue speed sets the sign of the interaction under SGD | **mostly supported**, strict criterion missed by one cell (T17, E10) |
| H16 | error left × parity responsiveness^¼ predicts help vs harm | **confirmed** for parities in MLPs under SGD (E12, E13); **fails** under Adam and in the transformer (E13, T21) |
| H17 | under Adam only the lost error matters | **confirmed** (E14); not singled out for frozen-output SGD |
| H18 | help appears on images when the hard task starts with a plateau | **falsified** (T23) |
| H19 | on images the cue-trained hidden layer cancels the benefit | supported on digit pairs only (T26) |
| H21 | with nothing to learn quickly, an SGD transformer becomes unresponsive; a continuing easy signal prevents that | **supported** (T27–T30); "stored in the network" part falsified (T28) |
| H22 | learning stalls because the divisor of the final normalisation grows; an easy helper works by preventing that | **confirmed** for the parity under SGD that holding the shared part helps and makes the helper useless (E17); **the divisor as the only cause is falsified** (T48, T49); whether it is part of the cause is being tested (T51); outside it only the narrower version (holding the shared part) helps; the divisor version **failed** under SGD (T38) |
| H23 | the build-up is a random walk driven by step noise, so the repair matters most at small batches | batch-size part **confirmed** (E19); random-walk part supported (T44) |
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
| E8 | interpretation wrong | the baseline (lookup alone) removed both the second strategy and an extra in-context clue; an evidence-matched control (T12) shows no interaction |
| T15, T15b | inconclusive at 10 and 40 seeds | parity timing in the transformer varies a lot between seeds (SD of the log ratio about 1); E9 used 160 |
| E10 | one of 6 primary cells missed | fast cue, imperfect reliability: right direction, interval includes 0; the slowest and noisiest cell |
| E13 frozen part | exponent ½ predicted, ¼ fits better | with the output frozen, the cue raises hidden responsiveness by reshaping the layer, and that doesn't speed the parity |
| T22, T23 | rule B's measurement useless on images | chance label imbalance in the fixed sample; fixed for pairs by exact cancellation (T23b), not yet for single digits |
| E15 | "no cue" arm silently ran with the cue | one setting overwrote another; arm rerun, the runner now refuses such clashes, all configs checked |
| T32 | helper backfired on four bits | too strong; weaker versions help (T33) |
| T35 | repair failed under SGD on an outside task | it held only the common part of the state; the input-specific part grew instead (12 to several hundred) |
| T38 | constant divisor failed under SGD | divergence in 23 of 24 networks: the growing length also limits too-large steps |
| T39 | constant divisor still undecided with clipped steps | no divergence this time, so the gain at the calm rate is simply small |
| T40 | growth falls more slowly with batch size than predicted (slope −0.58, not about −1) | probably because growth brakes itself: a longer state gets smaller gradients. Untested; T44's test does not depend on it |
| T42 | the combined repair is no better than a zero output start under Adam | most of Adam's gain there comes from not having to unlearn a random initial output |
| E4 protocol | stated 960 runs | the specified grid is 480; disclosed |

## What is solid and what isn't
- **Confirmed on held-out initialisations:** E1b, E2, E4, E5, E6 (SGD part), E7, E9, E11, E12 (rule B), E13 (four-bit part), E14 (Adam part), E15, E16, E17, E18, E19. E8's numbers replicated, but the conclusion drawn from them was wrong (see #11).
- **Concern resolved:** transformer competition (E5) was re-measured with an evidence-matched baseline and is unchanged (T13). The MLP facilitation results use probes that exclude the confound (the cue zeroed, or an invalid cue). None is independently replicated. All use small synthetic tasks, one MLP family and one small transformer family.
- **Closest prior work for #25:** training on several in-context tasks at once is known to shorten plateaus (Kim et al. 2024), explained there by shared structure. Ours shares none and doesn't transfer. The collapse under label noise is known for ReLU networks (Cornacchia et al. 2021).
- **Closest prior work for #28:** Gopalani & Hu 2025 report the same signs (internal states becoming parallel, growing length) during plateaus, also in Pythia and OLMo, and leave the cause open. That growing length lowers the effective learning rate is known for normalised *weights* (van Laarhoven 2017; Lyle et al. 2024). Kim et al. used Adam, where our helper does nothing, so their effect is probably a different one.
- **The repair itself is not new.** Holding the batch mean of a state fixed is mean-only batch normalisation (Salimans & Kingma 2016) with a frozen offset, applied just before the final LayerNorm.
- **Most parts of the explanation are not new either** (reading of 41 papers, `docs/06_novelty_check.md`). That noise lengthens whatever sits in front of a normalisation, at a rate set by learning rate² / batch, is known for weights (van Laarhoven 2017; Ziyin et al. 2024). That a long state weakens the gradients sent back is known for weights and for hidden states (Chen et al. 2026). That the input-independent part can take over under layer normalisation is known over depth (Labatie et al. 2021).
- **Not found so far:** that an easy unrelated task helps *because* it prevents this growth, and the tested chain from growth to a stall on one hard task. Not finding it is not proof that it is new.
- **Novelty is limited.** Easy features slowing hard ones (Qiu et al. 2024) and strategies both cooperating and competing (Singh et al. 2025) are already published. A short search did not find prior work where the *optimiser and cue speed together* decide the sign; that needs a fuller check before any claim.
- **Baseline check:** the MLP's SGD help (×1.9) is unchanged when the "alone" runs have no cue at all (T18m). The transformer's shrinks from ×1.37 to ×1.21 but stays above 1 (T18).
- **Investigative:** the mechanism results (P4–P12). They are consistent across many controls, but most were designed after seeing earlier results.
- **Transformer results depend on the setup** (output size, optimiser details): SGD needs momentum and warm-up to train; with gradient clipping active, results sit between plain SGD and Adam (T4).

## Next
1. **The same SGD comparison on four bits** (T47, running).
2. **Full batch normalisation as a rival**, and a full reading of the closest papers, to check whether the explanation is new.
3. **Correct T22's measurement** on images (sampling error), then decide whether the repair is worth trying there.
4. **Write up**, with the E8 correction as a methods lesson.

Compute: the CPU container and the user's Mac, used in parallel. No paid cloud compute.

Positioning against the literature (Kunin et al. 2024; Vasudeva et al. 2025; Abbe et al. 2023) is in the addendum to `docs/01_literature_review.md`.
