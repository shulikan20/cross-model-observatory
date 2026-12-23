# Independent critical review, 23 December 2026

An agent with read-only access was asked to argue against the conclusions of both bodies of work. It ran no experiments. "Checked" says what I verified myself before accepting a point.

## Accepted
| point | checked | consequence |
|---|---|---|
| E17 shows that repair and helper do not add up. Two aids that remove the same plateau would look the same, because all treated networks end up equally fast (T36: 574 to 675 steps against 1,925). So E17 is not proof of the route. | yes, T36 output | main claim of `PAPER.md` rests on E23 and must be worded more weakly in any case |
| Imposing a plain network's divisor growth on a repaired one keeps 79% [71, 87] of the gain (T48, *yoke*). The paper leaves this out. | yes, T48 output | growth is partly a trace of the disturbance and partly a secondary cost, not "the cause" |
| "Random walk" is wrong. T44 measured squared length, for which a free random walk predicts x0.25 and x4 for half and double the rate; we saw x0.47 and x1.68. Only the dependence on rate squared over batch is supported. T44 also used random labels, which the paper does not say. | yes, code and output | wording withdrawn (row 38, H23) |
| E16 and E17 used one data stream for all networks, so their intervals cover initialisation only. | yes, configs | stated as a limit |
| "The optimiser sets the sign" (row 5) is too strong: under SGD the speed of the cue also flips it (row 16). | yes, report | reworded |
| E5: "exactly where they cross" is too strong. One of the two tied cells went 19 to 0. The ten cells are one crossing seen at two depths. | yes, E5 output | reworded |
| E2: "within about 5%" rests on one cell; "4 to 9 times sooner" is relative to the clock, not to learning alone. | the wording, not the numbers | reworded |
| E1b is close to true by construction. It predicts well only when the two isolated times differ a lot (97 to 100%, against 54 to 69% in the closest third). | no, the reviewer's own calculation | noted in row 1 |
| E7's single threshold follows almost directly from adding the two votes. The lasting coexistence is the finding. | yes, reasoning | reworded |
| T53's second prediction has the floor problem too: once the plateau is gone, a cue that removes error can hardly do anything but harm. | yes, reasoning | a "sign flip" there cannot count as support for a general principle |

## Open
- E17's repaired-helper arm subtracts a batch mean over parity and helper examples together, and is tested on parity alone. T36's constant divisor avoids this and also finds no helper gain, but it is investigative.
- The helper also changes the output weight (x1.30 against x0.78 alone by step 400, reviewer's calculation). E23 reports this.

## The reviewer's verdict
- **Best claim to significance in the whole repository:** the baseline result of the older cross-model work. Token identity, static embeddings, noise or untrained donors reproduce most apparent transfer between models, including much of two published settings. Within algsel: the strategy that is faster alone losing 60 of 60 times (E6, with E4).
- **Stop:** the drift and helper line, including batch-size follow-ups.
- **Open and decidable on a laptop:** does transfer between models survive for answers the map never saw? Already pre-registered (H-025, leave one answer pair out), never run.
