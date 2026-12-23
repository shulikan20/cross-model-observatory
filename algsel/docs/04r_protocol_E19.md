# E19 (CONFIRMATORY): the repair matters more at small batches, and beats a zero output start

**Background.** T41: the gain from holding the common part (meanfix) falls from x5.2 at batch 32 to x1.3 at 512. T45: under SGD meanfix beats an output layer started at zero by x2.4 (batch 32) and x2.6 (batch 64). Both were investigative.

**Design.** Three bits of 16, transformer, SGD 0.003, momentum 0.9, limit 10,000 steps. Arms: alone, zero-out (output weights x 1e-6), meanfix. Batches 32 and 256. Fresh initialisations 19500-19539, **each with its own data stream** (earlier tests shared one).

**Measure.** T = first step with parity accuracy >= 0.9 (cue input silent), checked every 25 steps; runs that never learn count as 10,000. Paired by initialisation; median; bootstrap 95% CI (10,000, seed 0).

**P1.** F(meanfix vs alone) at 32 minus at 256: CI above 0.
**P2.** meanfix vs zero-out at 32: CI above 0.
**Fails** if either CI includes 0 or lies below. Reported separately; both needed for "confirmed".
**Limits.** One task, one small transformer, one learning rate. Zero-out's own best learning rate is not searched.
