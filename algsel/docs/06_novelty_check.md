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
