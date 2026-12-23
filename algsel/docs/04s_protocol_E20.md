# E20 (CONFIRMATORY): the final divisor alone does not explain the stall, and stopping the growth goes with the gain

**Background.** T48 and T49 (investigative): correcting everything the final normalisation's divisor does gained nothing (*bothfix*, log gain -0.04), while every arm that helped kept the state from growing. A constant divisor (*scalefix*) helped, but the state shrank under it. Centring only the gradients (*meangrad*) gave almost the full gain of holding the mean (*meanfix*).

**Design.** Three bits of 16, transformer, SGD 0.003, momentum 0.9, batch 32, limit 10,000 steps. Arms: alone, meanfix, meangrad, bothfix, scalefix. Fresh initialisations 20200-20239, each with its own data stream. The state's length is logged. No new tuning: code and settings as in T49.

**Measure.** T = first step with parity accuracy >= 0.9 (cue input silent), checked every 25 steps; never = 10,000. Gain = log(T_alone / T_arm), paired by initialisation; median; bootstrap 95% CI (10,000, seed 0).

**P1.** bothfix keeps less than a quarter of meanfix's gain (upper end of the CI of the share below 0.25).
**P2.** Under scalefix the state's log growth by step 400 is smaller than in the plain network (CI of the paired difference above 0) and its median length is no more than at the start.
**P3.** meangrad keeps at least 0.75 of meanfix's gain (lower end of the CI of the share above 0.75).
**Fails** where the stated bound is not met. Reported separately.

**Limits.** One task, one small transformer, one learning rate and batch size. P1 concerns correcting the divisor *alone*; whether it matters once the shared gradient is stopped is T51's question.
