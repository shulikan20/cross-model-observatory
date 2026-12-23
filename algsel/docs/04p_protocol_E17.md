# E17 (CONFIRMATORY): does the helper work by stopping a drift inside the network?

**Background.** T34a: with nothing easy to learn, the part of the read-out state that is the same for every input grows, and the final normalisation then shrinks the part that differs. T34: holding that common part at its initial value ("fix") sped up the parity x3.00 without a helper (40 of 40 networks), about as much as the helper (x3.17). Same speed-up does not show same route.

**Design.** Transformer, parity of 3 of 16 bits, SGD 0.003, momentum 0.9, 64 examples per step in every arm. 60 fresh initialisations (18300-18359), 10,000 steps, evaluation every 50. Arms: no helper / half-cue helper (reliability 1.0, share 0.5) / half-random labels, each with and without the fix. T and F as before; paired; median; bootstrap 95% CI (10,000, seed 0).

**Primary predictions**
- **P1** fix vs alone: F has a CI above 0.
- **P2 (route)** [log T_alone - log T_helper] - [log T_fix - log T_fix-helper], computed per network: CI above 0, and the helper's median gain with the fix is at most half its median gain without.

**Secondary** P3: random vs fix-random: CI above 0 (the fix also repairs the harm done by random labels).

**Decision.** P1 and P2: the helper acts mainly through the drift. P1 only: the drift slows learning, but the helper has another route. P1 fails: T34 was not reproducible.

**Limits known now.** One size, one learning rate. The fix uses the batch mean, so it is close to batch normalisation without the scaling; the claim is about the cause, not a new method. In helper arms the mean is over both halves of the batch.
