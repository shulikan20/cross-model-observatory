# Is the explanation new? A claim-by-claim check against full papers

**Written before reading (23 December 2026).** The repair (hold the batch mean of the final state fixed, just before the last LayerNorm) is mean-only batch normalisation with a frozen offset. It is not new. The question is whether the *explanation* is.

## The claims, one by one
| # | claim | evidence here |
|---|---|---|
| C1 | While nothing learnable gives a signal, the state before the final normalisation grows, mostly in the part that is the same for every input. | T34a, T40 |
| C2 | The growth is a random walk: the gradient there is at right angles to the state, so noisy steps can only lengthen it. It depends on learning rate squared over batch size. | T44 |
| C3 | The normalisation divides by that length, so the input-specific signal shrinks, and this is what stalls learning of the hard task. | E17, T36 |
| C4 | An unrelated easy task speeds up the hard one because it prevents the growth. | E17 |
| C5 | So holding the mean helps most when step noise is large (small batches). | T41, E19 |
| C6 | The growth also limits steps that are too large, so removing it entirely can cause divergence. | T38 |

## Verdict scale, fixed in advance
- **Anticipated:** a paper states it, or it follows in one step from a result stated there for the same kind of quantity (state or weights behind a normalisation).
- **Partly:** the ingredient is known, but for a different quantity, or without the consequence claimed here.
- **Not found:** nothing in the papers read. This is not proof of novelty.

"Read in full" below means the whole text was gone through, not a search for key words. Anything less is marked.

## Verdicts, paper by paper (in progress, 23 December 2026)
"Main text" means everything up to the references; appendices were not read unless stated. A claim not listed for a paper was not found in it.

| paper | read | what it says that bears on the claims | verdict |
|---|---|---|---|
| Salimans & Kingma 2016, 1602.07868 | main text + architecture appendix | Gradient is at right angles to the weight vector, so its norm only grows; noisier gradients grow it faster; the step then shrinks, which tolerates too-large rates. Explains mean-only batch norm as centring the back-propagated gradients. No mention of a divisor, a stall, or batch size. | C2, C6 **anticipated for weights**. Its account of mean-only batch norm is a rival to C3 (tested in T48). |
| van Laarhoven 2017, 1706.05350 | full | Effective rate = rate / norm² under SGD. Expected growth per step ∝ rate² × gradient variance / norm². Without weight decay the effective rate goes to 0. | C2 **anticipated for weights, including the rate² form**. Backward (effective-rate) reading of C3 **anticipated for weights**. |
| Arora, Li & Lyu 2018, 1812.03981 | main text to the start of the SGD proof sketch | Exact version: norm² grows by rate² × squared gradient norm / norm² per step. Growth makes any fixed rate safe. | C2 (kind) and C6 **anticipated for weights**. Growth is presented as a benefit, not a stall. |
| Merrill et al. 2020, 2010.09697 | main text | Parameter norm grows like the square root of time in transformers; steps at right angles to the parameters give this. | C2 **anticipated for parameters**. |
| Bjorck et al. 2018, 1806.02375 | main text | Batch norm mostly helps by allowing larger rates; an input-independent gradient component limits the rate; step noise scales with rate² / batch size; normalising only the last layer gives most of the gain. | C2, C5 **partly**. Rival "larger rate" account; T46 (best rate for each arm) argues against it here. |
| Karakida et al. 2019, 1906.02926 | main text | Subtracting the mean in the last layer removes the largest curvature direction, which allows larger rates. At initialisation, wide networks. | Rival account of why holding the mean helps. Does not predict growth in training, or that a constant divisor alone suffices (T36). |
| Lyle et al. 2024a, 2402.18762 | main text | A large target mean is encoded in one direction that dwarfs the other features and slows later learning; growing parameters can saturate normalisation layers. | C1, C3 **partly**. The cause there is large or changing targets, not noise in the absence of signal. |
| Lyle et al. 2024b, 2407.01800 | main text | Norm growth under layer norm is an effective-rate decay; projecting the weights fixes it. | Backward reading of C3 **anticipated for weights**; C6 **partly**. |
| Liu et al. 2026, 2608.24814 | main text | In language-model pretraining, rate and parameter norm act on the loss almost only through their ratio. | Backward reading of C3 **anticipated for weights**, in transformers. Says nothing on hidden states or on stalls. |
| Truong et al. 2026, 2606.13753 | main text | Holding the weight norm high delays grokking exponentially, *without* normalisation. With layer norm the control is weak, at most about 2×. Includes sparse parity, no normalisation. | Different regime (delayed generalisation, weight norm). C3 **not found**. |
| Gopalani & Hu 2025, 2506.13688 | main text | In the plateau, hidden states at different positions become nearly parallel and grow quickly. Cause left open. | C1 **partly** (across positions, not inputs). C3 **not found**. |
| Kim et al. 2024, 2410.05448 | main text | Mixing in-context tasks shortens every plateau. Explained by shared structure; the structure is not identified. No measurement of state size. | C4: the *effect* is known, the *explanation* is **not found**. |
| Reddy et al. 2026, 2609.31589 | main text + part of appendix A | Common-mode collapse under direct feedback alignment with tanh; subtracting the batch mean prevents it. | C1, C3 **partly**. |
| Cao et al. 2026, 2603.10444 | main text | The mean of activations strengthens during language-model training. No cause given, no link to learning speed. | C1 **partly**. |
| Zhang et al. 2026, 2607.22927 | main text | Weight updates move states by a large input-independent amount; removing it sped up one transformer (single seed, cause left open). | C1 **partly**. |
| Nakatsuka & Kubo 2026, 2611.40882 | main text to the comparison with existing remedies | Without normalisation, units drift to where their derivative vanishes across tasks; centring every layer's input prevents it. Cause is confidence left from the previous task. | C1 **partly** (mean drift hurts learning, centring helps); route is activation saturation, not a divisor. |
| Chen et al. 2023, 2306.04251 | main text | Gradient noise (rate / batch size) pulls SGD into simpler subnetworks, even at saddle points. | Rival noise-driven stall. No growing state and no normalisation. C1–C6 **not found**. |
| Sato et al. 2021, 2008.10498 | main text + most appendices | Input noise can lengthen plateaus by making two hidden units synchronise; an intermediate noise level is best. | Noise can cause a stall is **known**, by another route. C1–C6 **not found**. |
| Hofmann & Mäder 2026, 2610.09958 | main text + part of appendix | Rank collapse across tokens with depth, through the gradient path. | Different mechanism. |
| Nachum et al. 2024, 2412.02843 | main text | Geometry of batch norm at initialisation. | Not relevant to C1–C6. |
| Chen, Lin & Yao 2026, 2603.17771 | main text | Proves that a normalisation shrinks the gradient reaching a *hidden state* in inverse proportion to that state's size. Reads very large activations as useful regulators of gradient at one token. | Backward reading of C3 **anticipated for hidden states**. No stall, no input-independent growth from noise. |
| McClendon et al. 2026, 2610.00423 | main text + start of appendix A | Confirms the inverse-size rule by intervention. Activation scale keeps rising without weight decay and turns over with it. | Same as above; C1 **partly** (growth without decay). Cause given is the optimiser's drive along the weights, not steps at right angles. |
| Wan et al. 2020, 2006.08419 | full main text | Weight norm growth against weight decay settles at a predictable size. Cites Zhang et al. 2019 for the risk that growth without decay stops training by shrinking the effective rate, not the loss. | C2 and the backward reading of C3 **anticipated for weights**. The cited paper is not read yet. |
| Cornacchia et al. 2021, 2111.02154 | main text | Under purely random labels, networks *without* normalisation decay or their units die. Suggests this may be why large parities are not learned: they look like random labels and the network is damaged first. | The **outline** of our story (no learnable signal → damage → hard task fails) is **anticipated as a suggestion**. The route is the opposite one: weights shrink and units die, no growing state, no divisor. |
| Yong et al. 2020, 2004.01461 | full incl. proofs | Centring each gradient vector over its input channels speeds training. | Related rival account. It centres over channels, not over the batch. C1–C6 **not found**. |
| Gopalani et al. 2024, 2410.22244 | main text | Plateau then sudden drop in matrix completion; attention is learned late. No measurement of state size. | C1–C6 **not found**. |
| Ben Abbes et al. 2026, 2612.09733 | main text | In trained models the length of a centred state is predictable from its direction. | Not relevant to C1–C6. |
| Labatie et al. 2021, 2106.03743 | main text | Under layer normalisation the input-independent part of each channel takes over the normalised state, because layer normalisation divides by a near-constant and does not remove the mean. Proved over *depth* for random networks, measured in a ResNet-50 through training. Fixed by centring each channel. | **Closest to the forward reading of C3: partly anticipated**, along with the remedy. Not there: growth over training time out of gradient noise, a stall on one task, a helper task. The harm is put down to units acting linearly and poor conditioning, not to a weak signal at the read-out. |
| Ziyin et al. 2024, 2402.07193 | main text | For any parameters whose scale the loss ignores, gradient noise pushes the norm outward, at a rate set by step size / batch size per unit of training time. Without decay it never stops. | **C2 anticipated for parameters, including the rate²/batch rule per step** that T44 measured in a hidden state. |
| Brock et al. 2021, 2101.08692 | main text | "Mean shift": the per-channel mean grows with depth until it exceeds the variation between inputs. Removed by centring weights. | C1 **partly** (over depth, at initialisation; caused by one-sided activations). |
| Peng et al. 2026, 2610.14500 | main text | Subtracting the mean of the activation function's output slows early learning and improves the end result. | Rival reason for centring to help (better conditioning). Opposite early effect to ours. C1–C6 **not found**. |
| Xu et al. 2019, 1911.07013 | main text | Separates the forward and backward effects of layer normalisation by blocking gradients. Backward matters more. | Precedent for the design of T48. C1–C6 **not found**. |
| Zhang et al. 2018, 1810.12281 | main text to section 4.2 | Without decay, weight growth cuts the effective rate about tenfold in 50 epochs. | Backward reading of C3 **anticipated for weights**. |
| Figliolia & Millidge 2026, 2606.16112 | main text to section IV-C | State length growing with *depth* weakens later layers' contributions. | C3 **partly** (dilution by a long state; over depth, not training). |
| Abbe & Sandon 2020, 2001.02992 | sections 1 and 2 to Theorem 3 | On parities, training behaves as if labels were random; the accumulated "junk flow" bounds what can be learned. | Background to C1 (no signal means noise-driven movement). No normalisation. |
| Schraudolph 1998, IDSIA-19-97 | full | Subtracting the average over patterns from hidden activity or from error signals learns a symmetry task about 7 times faster. Three reasons given: better conditioning, **less noise in the gradient** (a large mean multiplies the error noise), better division of labour with the bias weights. | **Rival account of C5**: it also predicts that centring helps more when gradients are noisy, with no growing state involved. Nothing on growth, normalisation or helper tasks. |
| Raiko, Valpola & LeCun 2012, AISTATS | full | Zero-mean, zero-slope units bring the plain gradient closer to the natural gradient. | Conditioning account of centring. C1–C6 **not found**. |
| LeCun et al. 1998, "Efficient BackProp" | passages on means only | A mean away from zero biases updates in one direction and slows learning; advised at every layer. | Conditioning account of centring. |
| Heo et al. 2021, 2006.08217 (AdamP) | sections 1 to 3 | For weights in front of a normalisation, momentum adds to the growth of the norm: up to 19 times faster in squared norm at momentum 0.9. The step then shrinks too early and training is slower. Fixed by removing the part of the step that points outward. | C2 and the backward reading of C3 **anticipated for weights, momentum included** (we train with momentum 0.9). No hidden states, no stall, no helper. |
| Roburin et al. 2022, 2006.13382 | sections 1 to 3.2 | The step on the unit sphere under normalisation, for SGD with momentum and Adam. | Backward reading of C3 **anticipated for weights**. |
| Kan et al. 2026, 2510.09904 | sections I to III, start of IV | Bounds on how large hidden states of *trained* pre-norm transformers can get, over depth. | C1 **partly** (large states expected; not input-independent, not noise-driven). C3, C4 **not found**. |
| Yan et al. 2020, 2001.06838 (MABN) | full | Batch norm's backward pass uses two batch statistics of its own: the **batch mean of the gradient** and a scale term. With small batches both are noisy. Replaces forward and backward statistics separately, in a factorial table. Correcting only the forward ones recovers part of the loss (35.2 to 30.3% error); dropping the gradient mean alone gives 29.7; both 27.0; with the backward scale term as well 23.6. | **Closest design to ours** (forward/backward, centring/scale, separately). Its gains add up; no correction there is useless on its own. No growing state, no stall. |
| Kosson et al. 2024, 2305.17212 | main text | Weight decay brings norm and rotation to an equilibrium, derived for a pure random walk of noisy steps. Controlling rotation directly replaces weight decay. | C2 and the backward reading of C3 **anticipated for weights**. No hidden states, no shared gradient. |
| Kodryan et al. 2022, 2209.03695 | main text | With a fixed effective rate, training converges, hovers at a fixed loss, or diverges, depending on that rate. | Shows that a larger effective rate can stop learning when steps are noisy. Relevant to the interaction, does not state it. |
| Xiao et al. 2026, 2607.22444 | main text | Fixing weight norms acts mainly as a learning-rate schedule. | Backward reading of C3 **anticipated for weights**. |
| Singh et al. 2026, 2607.12360 | main text to section 9 | Whether lowering the rate helps depends jointly on the kind of gradient noise and on whether the *optimiser* normalises its step. | An interaction of noise with normalisation, but of the optimiser's step, not of the network. Ours **not found**. |
| Zhang et al. 2026, 2611.33887 | sections 1 and 2 | Treating the divisor of query/key normalisation as a constant in the backward pass harms training. | A backward-only change of a divisor can matter. No shared gradient, no interaction. |
| Liu et al. 2021, 2103.11590 | main text to the ablations | Without normalisation, the average gradient *over a filter's weights* shifts the filters and inflates the output variance until training collapses. | An average part of the gradient inflating the state is **known in kind**; the average is over weights, not over the batch, and there is no divisor. |
| Song et al. 2025, 2405.16002 | sections 1 to 4 | Most of an SGD step lies in a few steep directions because of step noise. Removing that part leaves learning equally fast. | "Most of the noisy step is useless" is **known**. Removing it brought no speed-up there. |

### Verdict (23 December 2026)
The question was whether our explanation is distinct from what is already known about mean-only batch normalisation and its neighbours. **As separate parts, mostly not. As one connected account of a stall, we have not found it stated.**

| claim | verdict | nearest source |
|---|---|---|
| C1 the state grows, mainly in its input-independent part | **partly known** | 2106.03743 and 2101.08692, over depth rather than over training |
| C2 the growth is noise-driven, set by rate²/batch | **known in kind** | 2402.07193, 1706.05350, 1812.03981, for weights |
| C3 a long state weakens learning, backward route | **known** | 2603.17771, 2610.00423, 2407.01800 |
| C3 a long state weakens learning, forward route | **partly known** | 2106.03743 |
| C4 an easy unrelated task helps *because* it stops the growth | **not found** | the effect itself is known: 2410.05448 |
| C5 holding the mean helps most at small batch | **not found stated**, but expected from two directions | 2402.07193; Schraudolph 1998 (noise reduction) |
| C6 the growth also tames steps that are too large | **known in kind** | 1812.03981 |
| the repair itself | **known** | 1602.07868 |

What we can fairly claim is therefore narrow: C4, and the experimental chain linking C1, C2 and C3 to a stall on one hard task (*the C3 link was withdrawn the same day, see below*). C5 should be presented as a tested consequence of known theory, not as a discovery.

**An open rival.** Centring is known to help through conditioning and through less noisy gradients (Schraudolph 1998), without any growing state. Evidence we have against that being the whole story: a constant divisor, which leaves the mean in place, gives nearly the same gain (T36, ×2.92 against ×3.12 for holding the mean in E17). T48 adds a direct test, since its *meangrad* and *meanfwd* arms separate centred gradients from a centred state.

**Limits of this check.** "Main text" means appendices were not read unless stated. Not finding a claim is not proof that nobody has made it. Not read: most of LeCun et al. 1998.

**After T48 (23 December).** Our own data no longer support C3 as worded: restoring the forward signal alone did not help, and restoring the gradient alone barely did. The T36 argument in "An open rival" is also weaker than stated there, because the state's growth was not measured under the constant divisor. Centred gradients alone gave as much as the full repair, which is what Salimans & Kingma (2016) and Schraudolph (1998) would expect. **T49 then falsified C3 for the final normalisation:** correcting its divisor forward and backward together gained nothing (confirmed on 40 fresh networks, E20, where centring only the gradients gave the full gain). So C3 is withdrawn as the sole cause (T51 supports it as a partial one, in a network that has already drifted and once the shared gradient is stopped), and with it the claimed chain from C1 through C3 to a stall. What remains ours to claim: C4 in the form "the helper adds nothing once the shared part is held" (E17), and the finding that correcting the final divisor alone gains nothing.

## The interaction claim (searched 23 December 2026)
**The claim (I1), worded before the verdict:** correcting the final normalisation's divisor speeds learning only once the part of the gradient shared by the batch has been stopped (E20, E22).

**Search:** nine paper-index searches in different wordings, two citation-graph searches (papers citing the closest batch-norm and effective-rate work), and a reading of the eight new papers above. That makes 49 papers in total.

**Verdict: partly anticipated.** I did not find it stated, but it is less surprising than I first thought.

1. **The same pattern has been reported as a side result, in the paper the repair comes from.** Salimans & Kingma (2016) on CIFAR-10, test error: neither change 8.43%, weight normalisation alone 8.46%, mean-only batch normalisation alone 8.52%, **both 7.31%**. Handling scale and removing the mean pay off only together there too. My row for that paper above missed this. The differences: theirs is final test error under Adam, not time to learn; the scale is that of the weights, not of a hidden state; and they explain it as useful noise. In their training curves weight normalisation does help on its own, and for us removing the mean helps on its own, so the two patterns are not identical.
2. **It can be expected from two known facts together.** Correcting the divisor in the backward pass amounts to a larger effective learning rate (van Laarhoven 2017 and many others). A gradient part that is the same for every input limits how large a rate is useful (Bjorck et al. 2018). So a larger effective rate should pay only once that part is gone. Neither paper draws this conclusion. This explanation concerns the backward half of the correction, and T52 shows that the backward half gives all of the benefit. That makes this account more likely.

**What can be claimed:** a controlled, confirmed demonstration of this interaction in one setting (a plateau in a small transformer under SGD), with a measured share of the harm. **Not:** a new principle.

## Before T53: does batch noise decide the sign of the interaction? (23 December 2026)
Two abstract searches (40 hits). No abstract says that batch size or step noise decides whether one strategy helps or hinders another. This is a first look, not a full check; that is due if T53 holds.

| paper | read | what bears on us |
|---|---|---|
| Liu et al. 2026, 2605.20314 | sections 1 to 5 | On sparse parity, a small repeated data set makes the output layer grow faster, and that speeds up feature learning in the first layer. Proved for a two-layer network; random labels on a small set give a similar speed-up. **This is close to our MLP mechanism (`REPORT.md` row 4), which must cite it.** One difference to explain: random-label pretraining did nothing for us, where labels were fresh at every step and no bias could build up. Nothing on a competing cue. |

## Gate check for "what evidence shows that two networks compute the same way?" (23 December 2026)
| paper | read | what bears on us |
|---|---|---|
| Smith, Mannering & Marcu 2025, ICML (PMLR 267) | to section 5 | Networks relying on colour or on shape stitch into each other at every layer; so does clustered noise. Stitching only; similarity scores are explicitly left out. |
| Athanasiadis et al., 2505.20142 | to section 3.2 | A stitching variant that respects invariances separates such networks better. Images, cues, stitching only. |
| Meloux et al., 2607.00267 | sections 1 and 2, limitations | Over 30 scores tested on valid and broken *explanations* of ten simulated systems. Not two networks. |
| Grant, 2501.06164 | sections 1 to 4.1 in part | Two-way causal alignment between networks, compared with CKA, RSA and stitching. |
| Lzicar, 2611.01328 | sections 1 to 3 | Same predictions, lookup against rule; one local geometric measure. |

## Before the cross-model baselines write-up (24 December 2026)
Claim checked: "transfer of probes and steering vectors between language models is largely reproduced by simple baselines (token embeddings, corpus statistics, noise)". Five web searches.

| paper | read | what bears on us |
|---|---|---|
| **Syed 2026, 2606.20225** | main text in full | **Anticipates our steering half.** Ridge-mapped misalignment directions between four model families change behaviour by 13 to 46 points, but all 6 working arms fail against random or orthogonal directions of equal length; within one model they pass. Same conclusion as our Oozeer check (noise 0.82 of the effect). No embedding, corpus or untrained-network baseline. |
| Chen, Merullo, Stolfo, Pavlick 2025, 2506.06609 (the paper we test) | probe and stitch sections; whole text searched for controls | No embedding-layer, untrained-network or corpus-statistics donor found by that search. |
| Sudakov et al. 2026, 2610.09058 (MATCHA) | abstract; text searched for controls | Transfers probes and steering vectors across 42 pairs. Its baselines are other alignment methods; no such donor found by that search. |
| **"Language Models Represent and Transform Concepts with Shared Geometry", 2607.04525** | appendix C | **Points the other way for similarity:** agreement between models in real context is above scrambled context and above word vectors (Word2Vec, GloVe) at every layer. Not a transfer test, and it does not use the models' own embedding layers. |
| "Testing the Platonic Representation Hypothesis with Life-Event Models", 2612.30490 | text searched for controls | Uses static embeddings, a character baseline and untrained models as controls for similarity. |

**What this means:**
- **Not ours to claim:** that cross-model steering is non-specific (Syed), or that similarity needs lexical controls.
- **Not found in these 5 papers:** an embedding-layer or no-network donor for *probe transfer*. That is the narrow remaining point, and it stands or falls with R1-X-1b. The general habit of comparing probes with an uncontextualised layer is old in probing within one model.
- **To disclose in any write-up:** on the measure fixed in advance (accuracy) the Pythia embedding reached only 0.41 of the trained layer, and our prediction was killed. The 0.98 is on AUC, chosen afterwards.

## R3: number or share of exceptions? (25 December 2026, written before any R3_count result was read)
Claim checked: "how many exceptions a model needs before it gives up an easy imperfect rule stays constant, or grows, with the size of the data set". About 145 search results.

| paper | read | what bears on us |
|---|---|---|
| **Jha, Lovering & Pavlick 2020, 2004.15012 v1** | main text except related work and part of 3.2; appendices A, B.1, D | **Anticipates a constant-number answer**, in a small LSTM: number needed "in many cases" independent of training size (0.1, 1, 10 million), with dilution at 10 million and for harder features. The published v2 drops the experiment and leaves large pretrained models open. Missed at first: found only by searching the older word "counterexamples". |
| Souly et al. 2025, 2510.07192 | main text; appendices F.3, F.4, J | Near-constant number for poisoning, also in fine-tuning. The trigger never contradicts clean text. |
| Tu et al. 2020, 2007.06778 | in full | A few counterexamples matter in pretrained models. One data size; number and share not separated. |
| Sagawa et al. 2020, 2005.04345 | main text in full, no appendices | Images, simulation, linear theory. Large models prefer the solution that memorises fewest points. In the theory the *hard* feature is noisy, so using it costs a fixed share of all points and the outcome depends on the **share** of exceptions. Total size is fixed (n = 3000), so number and share are not separated by experiment. They name a clean but more complex hard rule, our case, as future work. |
| Qiao & Low 2024, 2401.14846 | main text to section 6.3; proofs and appendices not read | Linear theory and simulations: label noise makes the easy rule win more often. Their condition depends on the *number* of exceptions times (1 - 2 x noise), not on their share. Colour-MNIST agrees on the noise effect; real data sets show little of it. |

**What this means:** a constant number is not ours to claim. A clear slope away from zero in a pretrained model was not found in these papers.

## C2: word-level baselines for probes that move between models (25 December 2026)
| paper | read | what bears on us |
|---|---|---|
| Bakker & Louizos 2026, 2610.28366 | main text; whole text searched for lexical, embedding and untrained controls | Probes on angles to shared anchors keep at least 85% of the same-model score above chance, on trivia, safety and mathematics. Token-embedding layer excluded; no word-level baseline found. The trivia tasks cannot be solved from words, so the question concerns the safety tasks. |
| Sadeghi & Becker 2026, 2611.19499 | whole text searched; part of the appendix | Probe transfer by linear maps, 81 to 91% kept. Controls: permuted labels. No embedding donor found. |
| "False Sense of Security", 2509.03888 | sections 3 to 7.3 | Within one model, n-grams reach 0.84 to 1.00 accuracy on harmful against harmless prompts, near the probes; the first layer gives 94 to 98%. Safe and harmful prompts come from **different collections**, which makes word cues easy; ours are labelled within one collection. No transfer between models in the parts read. |
| 2611.38465, 2610.37679, 2610.18408, 2610.35586 | abstracts | Within one model, n-grams, TF-IDF or lengths come close to safety probes on ordinary test sets; less so on XSTest. |
| Oldfield et al. 2026, 2610.24613 | sections 1 to 3.3 | How much monitors need the model's **original run**: most is recoverable from altered runs of the **same** model, native access adds up to 0.014 AUROC. No transfer between models. They cite work in which activation methods do not consistently beat text-only ones. |

**C2b search (25 December):** 50 results for lexical controls on transfer between models. Not found there: how much of the part beyond words survives a change of model. Titles and abstracts only.

## Strategic review, 25 December 2026: moved detectors, and strategies read from inside
| paper | how read | what it means for us |
|---|---|---|
| Ashuach et al. 2026, 2604.12373 | abstract and passages | A model's own state beats a peer's for facts, only where the models disagree. Compares probes trained separately; no moved probe in the parts read |
| Lee 2026, 2612.40550 | abstract and passages | No such advantage in mathematics; includes word counts |
| Alpman and Altun 2026, 2611.41870 | main text earlier; Table 18 today | Moved probes lose on target behaviour. Splits the loss into label disagreement and direction loss. Nearest to D1; no disagreement-only test found |
| Chacon Menke and Galvan-Lopez 2026, 2612.11554 | passages | 56 pairs, seven behaviours; moved detector 0.937, best text classifier 0.875. Takes away much of C2b's message. Both models read the same fixed texts (their stated limit) |
| Bakker and Louizos 2026, 2610.28366 | main text earlier; passages today | Predicts the target's own correctness; no split by whether the models disagree in the parts read |
| Armstrong et al. 2026, 2611.12675 | passages | "Correctness" is the right answer among candidates, not what the target itself gets right |
| Li et al. 2025, 2507.06445 | main text, no appendices | Predicts a network's rule from attention on ordinary data, for held-out networks, two tasks. Direct rival of the alternative direction |
| Singh et al. 2025, 2503.05631 | first half | Two strategies compete and share parts. Anticipates much of strand A's framing |
| Usama and Chang 2026, 2605.23315 | first half | Similar states, different reasoning; correctness probes move (66%) but ablation changes few answers |
| Huang et al. 2025, 2505.11770 | sections 1 to 3 | Causal features predict correctness out of distribution |
| 2508.00903, 2606.12138, 2602.22600 | abstracts | Shared or stable features matter most for predictions: that question is taken |

Not found: a moved detector tested only where source and target differ (about 200 abstracts, the papers above).

## Trained liars and below-chance answering (K1 to K5), 25-26 December 2026
About 150 abstracts across eight searches; the papers below are the closest. Reading noted per paper.

| paper | how read | what it means for us |
|---|---|---|
| Below-Chance Blindness, 2604.25249 | abstract and passages | The nearest prior work. Tests whether models **prompted** to underperform fall below chance; finds the effect in 0 of 12 cells, and names *fine-tuned* underperformance as untested. K2 and K3 are in that gap |
| follow-up, 2604.26206 | abstract | Same line, same conclusion |
| Knowingly Wrong, 2611.05287 | abstract and passages | A belief surviving behind a wrong answer goes with wider misalignment. About internals, not about answers |
| Lie detector test (PIR), 2609.21996 | abstract | Reads the hidden answer from internal states, including trained and locked models. Needs the weights; ours does not |
| Rift, 2606.17229 | abstract and passages | Sleeper against naive liar: the same control for wrongness as K2's "mistaken" copy, but read from the residual stream |
| Did you lie?, 2606.12618 | abstract | Lie detectors lose accuracy on trained organisms |
| Suppressed or absent, 2611.40372 | abstract | Separates a hidden answer from a missing one inside the model |
| Locks leave footprints, 2612.33995 | abstract | Opens password locks by steering; needs the weights and a reference model |
| Causal model of sandbagging, 2608.29461 | abstract | One axis carries the intent; grafting restores the capability. Needs the weights |
| Introspection Adapters, 2604.16812 | abstract and passages | Source of the K5 organisms. Trains models to describe their own implanted behaviour; the sandbagging organisms are a side test there, with no below-chance measurement |
| Deceptive organisms that evade auditing, 2611.20459 | abstract | Builds organisms to beat audits; black-box score tests are among the audits |
| Stress-testing sandbagging detection, 2611.14950 | abstract | An adaptive attacker defeats a text audit over two retraining rounds. A limit on any detector of this kind, ours included |
| Automating auditing games, 2612.19345 | abstract | Agents build and audit organisms; black-box audits catch few |
| Removing sandbagging by weak supervision, 2604.22082 | abstract | A remedy, not a test |
| Weij, Lermen, Hoogland 2024, 2406.07358 | abstract | The recipe the K5 organisms follow |

Not found in these: a test that reads trained underperformance from **answer probabilities alone**, with a mistaken control, on facts or questions the model was never trained to fail.

## Trained "I don't know" (I1, I2), 26-27 December 2026
| paper | how read | what it means for us |
|---|---|---|
| Mehta et al. 2026, 2612.26014 | main text | Refusals follow popularity and knowledge; names random assignment as the next step, which I1 did |
| Lehmann 2026, 2612.00380 | main text | Name mentions held fixed with neutral sentences, one fact per subject. I2 suggests such sentences are not neutral |
| Ferrando et al. 2024, 2411.14257 | abstract, passages | Known-entity signal; partly known entities left out |
| Wang et al. 2026, 2609.38797 | main text | Learned confidence follows later knowledge only partly |
| Yue et al. 2026, 2611.25191 | abstract, passages | Doubts about a category withhold known facts; training by reward |

Not found: refusal of known facts as a function of how many other facts are known. Our own test did not support it.

## Shared false answers (T1, T2), 27 December 2026
About 120 abstracts in twelve searches.
| paper | how read | what it means for us |
|---|---|---|
| Kim et al. 2025, 2506.07962 | abstract+passages | Models agree when both wrong, more if accurate or same provider; no separation of seed and data |
| Goel et al. 2025, 2502.04313 | abstract | Mistakes become more similar with capability |
| Tan et al. 2025, 2505.17656 | abstract+passages | Self-consistent errors shared by other models in only 5 to 29%; second-model probe |
| Hamidieh et al. 2026, 2604.17112 | abstract+passages | Cross-model disagreement flags confident errors at 7-9B |
| Chang et al. 2026, 2610.34074 | abstract+passages | Which jailbreaks work depends on the pretraining run nearly as much as on data |
| Jo et al. 2026, 2602.24086 | abstract | Monoculture depends on the baseline chosen |
| Denisov-Blanch et al. 2026, 2603.06612 | abstract | Polling models does not verify; errors strongly correlated |
| Saynova et al. 2024, 2410.14405 | abstract | Separates recall from guessing by name |
| Magnusson et al. 2025, 2504.11393 | abstract | DataDecide: 25 data sets, 14 sizes, 3 seeds |
| van der Wal et al. 2025, 2503.09543 | abstract | PolyPythias: nine extra seeds, average scores stable |

Not found: false answers about facts split into start and data under controlled training, with an answer key checked blind. That models share errors, and that polling them adds little, is known.

## Consensus, swapped names, size (C1, N1, S1, S2), 27 December 2026
| paper | how read | what it means for us |
|---|---|---|
| Yue and Vance 2026, 2612.02380 | abstract | Wrong answer keys make up much of the errors strong models share |
| Tong et al. 2026, 2609.15106 | abstract+passages | Detects hallucinations by removing keywords |
| Cheang et al. 2025, 2510.09033 | abstract | Errors from associations look like recall inside the model |
| Li 2026, 2604.24827 | abstract+passages | Estimates model size from fact accuracy |
| Lu et al. 2024, 2406.15720 | abstract | Fact capacity grows linearly with size |
| Smith et al. 2026, 2605.18732 | abstract | Recall scales with size and topic frequency |
| Poerner et al. 2019, 1911.03681 | abstract | BERT guesses from the form of names |
| Mallen et al. 2022, 2212.10511 | abstract | Rare entities hardly gain from size |
| Jung and Gonen 2026, 2606.11105 | abstract | Models answer about entities that do not exist |

Not found in about 45 abstracts (four searches): the gain in fact accuracy from model size, split into what survives a swapped name and what does not. That models guess from names is known.

## S3 and S4: invented names (28 December 2026; four searches, about 35 abstracts, passages of three papers)
- **Saynova et al. 2024 (2410.14405), passages:** the nearest work. Invented subjects stand for "no memorisation"; in CounterFact, 92.5% of the 205 person-name facts GPT-2 XL gets right are flagged for name bias (the answer is among the top 10 for "X is a common name in..."). So *that right answers often come with a name cue* is known, and for this very fact set. In the passages read: no comparison over model size and no share of a gain.
- **Li 2026 (2604.24827), passages:** size from fact accuracy; mostly founding years, and for researchers it demands evidence *because* a subfield can be guessed. Our result supports that precaution; it does not contradict the paper.
- **Liu et al. 2026 (2601.12555), passages:** synthetic names are only placeholders in a context sentence; other question.
- Uzor et al. 2026 (2612.38467), abstract: larger open models read names better, in line with S3's control.
Not found in these: the gain in fact accuracy with size, split by interventions on the name.

S5 (two searches, about 20 abstracts, passages of two): Zucchet et al. 2025 anticipate the order "statistics first, individual facts later" in synthetic data; Hakimi et al. 2025 (abstract) see a similar order in components of OLMo-7B. No test with name cues found.
