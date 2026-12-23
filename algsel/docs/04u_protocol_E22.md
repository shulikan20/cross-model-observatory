# E22 (CONFIRMATORY): in a drifted network the final divisor carries most of the grown state's harm, and the shared gradient hides it

**Background.** T51 (investigative, 28 networks): with the shared gradient stopped, correcting the final divisor removed 0.86 [0.78, 1.00] of the gap between meangrad and meanfix. E20: without stopping it, the same correction gains nothing.

**Design.** As T51: three bits of 16, transformer, SGD 0.003, momentum 0.9, batch 32, limit 10,000 steps. Every network trains unrepaired for 1,000 steps, then switches to meanfix, meangrad, gradboth or bothfix. Fresh initialisations 20500-20539, each with its own data stream. Initialisations that reach accuracy 0.9 by step 1000 are left out, the same ones for every arm.

**Measure.** Steps from the switch to parity accuracy >= 0.9, checked every 25 steps; never = 9,000. Paired; median log ratio; bootstrap 95% CI (10,000, seed 0).

**P1.** gradboth faster than meangrad: CI above 0.
**P2.** Share of the meangrad-meanfix gap removed by correcting the divisor: lower end of the CI above 0.5.
**P3.** gradboth faster than bothfix: CI above 0.
**Fails** where the stated bound is not met. Reported separately.
**Limits.** One task, one small transformer, one learning rate, one switch time.
