# E18 (CONFIRMATORY): does the repair beat well-tuned Adam on the four-bit parity?

**Background.** T37 (20 initialisations): the two repairs together (initial output subtracted; common part of the final state held) sped up Adam at 0.0003 by x2.58 on four bits of 12. The best plain Adam there took 912 steps, the best repaired one 400. Four cells were looked at, so this needs a fresh test.

**Design.** Transformer, four bits of 12, Adam, 64 examples per step, limit 10,000 steps. Arms: alone, both repairs. Learning rates 0.0001, 0.0003, 0.001, 0.003. Fresh initialisations 18900-18939.

**Choosing the learning rate.** Per arm, the rate with the lowest median T on initialisations 18900-18919. **Test** on 18920-18939 only, each arm at its chosen rate; paired by initialisation; median F; bootstrap 95% CI (10,000, seed 0).

**Primary prediction.** F has a CI above 0. **Fails** if it includes 0.
**Secondary.** The number that never learn is not higher with the repairs.
**Limits.** One task, one size, no schedule or warm-up. If a chosen rate lies at the end of the grid, that is stated.
