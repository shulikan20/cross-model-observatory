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

### Where this leaves the claims so far
- **C2 and C6 are not new in kind.** They are established for weights in front of a normalisation. What we add is the same behaviour measured in a hidden state.
- **C3 has two readings.** If the stall comes from smaller gradients upstream, it is the known effective-rate decay seen at a state. If it comes from the read-out receiving a shrunken signal, no paper read so far states it. T48 separates the two.
- **C4 as an explanation, and the full chain C1→C3→C4, have not been found.** The helping effect itself is known.
- Still to read: 2006.08419, 2006.13382, 2006.08217, 2612.09733, 2610.00423, 2111.02154, 2410.22244, 2606.16112, and the older work on centring gradients and activations.
