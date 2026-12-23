# E21 (CONFIRMATORY): on four bits the repair beats a zero output start under SGD

**Background.** T47 (investigative, 10 networks): both repairs at rate 0.01 beat zero-out at 0.003 by x2.5 [1.3, 4.5]. 0.003 was the lowest rate tried, so zero-out's best rate might lie below it.

**Design.** Four bits of 12, transformer, SGD, momentum 0.9, batch 32, limit 10,000 steps. Arms: both repairs (*center*: the initial function is subtracted; and *meanfix*) at 0.01; zero-out at 0.003 and at 0.0015. Fresh initialisations 20300-20329, each with its own data stream. Settings otherwise as in T47.

**Measure.** T = first step with parity accuracy >= 0.9 (cue input silent), every 25 steps; never = 10,000. Paired by initialisation; median log ratio; bootstrap 95% CI (10,000, seed 0).

**P1.** both beats zero-out at 0.003: CI above 0.
**P2.** both beats zero-out at 0.0015: CI above 0.
**Confirmed** only if both hold.
**Limits.** One architecture and batch size. Rates above 0.01 are not tried for the repair, so its own best may be missed. Runs that never learn cap the measured gain.
