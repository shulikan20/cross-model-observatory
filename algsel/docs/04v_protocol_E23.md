# E23 (CONFIRMATORY): does the easy helper actually prevent the growth of the final state?

**Why.** `REPORT.md` row 29 and `PAPER.md` say the helper works by preventing the growth. The confirmed evidence (E17) is indirect: the repair stops the growth, and the helper adds nothing after it. In no confirmatory run was the state measured in a helper arm. The only direct measurement is exploratory (T34a: 6 networks, 12 inputs, final state at step 500 x1.71 alone, x0.89 with the helper).

**Larger question it serves:** whether the one claim not found in the literature is true as worded.
**Decision it changes:** the title and main claim of `PAPER.md`. If P1 or P2 fails, the claim is withdrawn, not reworded.
**Stop:** this is the last experiment of the mechanism line, whatever it shows.

**Design.** Setting of E17: three bits of 16, transformer, SGD 0.003, momentum 0.9, checked every 50 steps, limit 10,000. Arms: alone (64 parity examples); helper (32 parity + 32 easy linear); half-bit (32 + 32 of the second, weaker helper); half-random (32 + 32 random labels). 40 initialisations, 20600-20639, not used before, each with its own data stream.

**Measure.** On 1,000 fixed parity inputs with the cue silent, before the last normalisation: C = length of the part that is the same for all inputs; growth = log(C at step 400 / C at step 0). Paired medians, bootstrap 95% CI (10,000, seed 0). Total length and other times are reported as description.

**P1.** The state grows less with the helper than alone: growth(alone) - growth(helper), CI above 0.
**P2.** The helper prevents most of it: median growth(helper) / median growth(alone), upper end of the CI below 0.5.
**P3 (specificity).** Random labels do not prevent it: growth(half-random) - growth(helper), CI above 0.
**Reported without prediction:** half-bit; speed-ups; the rank correlation across initialisations between growth prevented and speed-up.

**What it cannot show.** That the growth prevented is what causes the speed-up, as opposed to going along with it. E20 found that stopping the shared part of the gradient gives the full gain and that correcting the divisor alone gives none, so the length itself may be a sign of the disturbance and not its main route.
