# An easy unrelated task speeds up a hard one in a small transformer and stops its internal state from drifting

*Draft 3, 25 December 2026 (numbers checked against the stored outputs). Numbers are from confirmatory runs on fresh initialisations unless marked (investigative) or (exploratory). None has been replicated by anyone else.*

## Summary
A small transformer trained with SGD on a hard task (the parity of 3 bits out of 16) sits on a long plateau before it learns. Mixing in examples of an easy task that says nothing about the hard one shortens the plateau 2.6 times, at the same total amount of data. We ask why.

**During the plateau the network's final internal state grows,** mostly in a part that is the same for every input: ×1.69 in 400 steps. **With the helper it does not** (×1.01; 38 of 40 networks grow less). Random labels in place of the helper leave the growth as it was and slow learning down.

**Stopping that drift directly, with no helper, speeds up the hard task 3.1 times** (60 of 60 networks), and the helper then no longer helps; it costs time. Together this supports, but does not prove, that the helper works mainly by stopping the drift. Each remedy alone brings the networks to about the same speed, so two unrelated aids could also fail to add up. A second, weaker helper gives a small gain without stopping the growth, so this is not the only way a helper can help.

**The main damage comes from the part of the gradient that is shared by the whole batch.** Removing only that part gives the full gain. The growth is its visible trace, and a secondary cost in networks that have already drifted.

The remedy is a known method, and most ingredients of the explanation are known. What we did not find in 49 papers is the link between the helper and the drift.

## 1. Setting
- **Model:** two-layer transformer, width 64, two heads, layer normalisation before the output layer.
- **Task:** parity of 3 bits among 16. A harder version uses 4 bits among 12.
- **Training:** SGD with momentum 0.9, learning rate 0.003, batches of 32 or 64, fresh examples at every step.
- **Measure:** T is the first step with at least 90% accuracy on the hard task. Two arms are compared on the same initialisation; we report the median ratio of T with a bootstrap 95% interval.
- **Confirmation:** each confirmatory run had its predictions and failure conditions written down first and used new initialisations.

## 2. Results

### 2.1 An unrelated easy task speeds up the hard one
Half of each batch is replaced by an easy task that carries no information about the parity.

| replaced half | speed-up of the parity | networks |
|---|---|---|
| easy linear task | ×2.58 | 60 |
| second easy task (one bit) | ×1.24 [1.09, 1.51] | 60 |
| random labels | ×0.29 | 60 |

(E16.) So the helper wins although the network sees half as many examples of the hard task. Random labels do the opposite.

### 2.2 The helper stops the growth of the final state
We measured the state before the last normalisation, on inputs from the hard task only, in 40 new networks (E23). The "shared part" is its mean over inputs.

| other half of the batch | shared part of the state after 400 steps | networks growing less than with the parity alone | speed-up of the parity |
|---|---|---|---|
| none (parity alone) | ×1.69 | | |
| **easy linear task** | **×1.01** | **38 of 40** | ×1.95, 37 of 40 |
| second easy task (one bit) | ×1.72 | 22 of 40 | ×1.20, undecided |
| random labels | ×1.75 | 12 of 40 | ×0.27, 0 of 40 |

- With the linear helper the growth is 2% [−28%, 25%] of what it is without. Leaving out the 7 networks that had begun to learn by then, it is 16% [−2%, 34%].
- **The second helper does not stop the growth.** Its gain was small but confirmed in E16 (×1.24), so it must come from somewhere else. The explanation covers the strong helper only.
- Both helpers also make the output weights longer (×1.34 and ×1.37, against ×0.76 alone). That alone does not give the large speed-up, since the second helper has it too.
- Across networks, how much growth was prevented says little about how much faster the network learned (rank correlation +0.24).

### 2.3 Stopping the growth directly makes the helper unnecessary
We hold the batch mean of that state at its initial value.

| comparison | ratio | networks faster |
|---|---|---|
| holding the mean, no helper | ×3.12 | 60 of 60 |
| helper, ordinary network | ×2.43 | 85% |
| helper, mean held | ×0.68 | 30% |

(E17.) The helper's benefit is gone once the mean is held. This fits the explanation but is not proof of it: the helper alone and the held mean alone end up about equally fast (medians 700 and 675 steps, against 2,150 untreated), so any two aids that remove the same plateau could fail to add up.

In the repaired network the helper even costs time (median 1,025 steps). Displaced parity examples may explain part of it, but halving the examples cost less in a separate test (×0.79, T36), and there the helper did no harm. The size of this cost is unsettled.

### 2.4 The growth is driven by step noise
- Growth depends on learning rate² ÷ batch size (measured with random labels, 12 networks). Three settings matched on that quantity grew alike (ratios 0.91 to 1.09), two unmatched ones did not (0.47 and 1.68), with nothing fitted (investigative, T44). It is not a free random walk, which would give 0.25 and 4 for the unmatched settings: the growth limits itself.
- So the repair should matter most in small batches. It gives ×4.65 at a batch of 32 and ×1.65 at 256; the gain is larger at 32 in 40 of 40 networks (E19).

### 2.5 The shared gradient does the damage from the start
Five arms from the same 40 initialisations (E20):

| change | speed-up | state length by step 400 |
|---|---|---|
| none | 1 | ×1.75 |
| hold the shared part of the state | ×4.12 | ×1.08 |
| remove only the shared part of the gradient | ×4.17 | ×1.07 |
| correct the final divisor, forward and backward | ×0.91 | ×1.97 |
| constant divisor | ×4.94 | ×0.65 |

Removing the shared gradient keeps 1.01 [0.96, 1.04] of the full gain. Correcting the divisor gains nothing. The constant divisor helps, but it also stops the growth, so it is not evidence that the divisor was the problem.

**Growth is not the whole story.** If a repaired network is made to feel the growing divisor of a plain one, it keeps 79% [71, 87] of its gain (investigative, T48). And networks that had already drifted learn once the shared gradient is removed, although their state stays long (E22, ×1.88 at step 1,400). So the shared gradient does the main damage, and the growth is partly its trace.

### 2.6 In a drifted network the normalisation matters too, once the shared gradient is stopped
Networks drift for 1,000 steps before anything is changed; 38 of 40 had not yet learned (E22).
- With the shared gradient stopped, correcting the divisor speeds learning ×1.49 [1.45, 1.54], 38 of 38. This removes 80% [76, 88] of the harm done by the grown state.
- With the shared gradient left running, a network with the same correction is ×1.85 [1.60, 2.16] slower, 37 of 38.

- The benefit lies entirely in the backward pass. Correcting only the gradient passed back gives ×1.53 (27 of 27); correcting only the forward signal gives ×1.01 [0.98, 1.03] (investigative, predicted beforehand, T52). So a longer state slows learning by weakening gradients, which is the known effective-learning-rate effect.

We did not compare the correction alone with no change at all in a drifted network. That it gains nothing on its own is known only from the start of training (2.5).

### 2.7 Against a simple alternative
Starting the output layer at nearly zero is a known trick with some of the same effect.
- Under SGD, holding the mean beats it ×2.36 (40 of 40, E19). On four bits, holding the mean combined with subtracting the initial function beats it ×3.22 [2.43, 4.87] (29 of 30, E21).
- **Under Adam it does as well as our repairs** (×0.93, undecided; investigative, T42).

## 3. What is known already
| part | status | source |
|---|---|---|
| holding the mean or removing the shared gradient | known method | Salimans & Kingma 2016; Schraudolph 1998 |
| noise lengthens what sits in front of a normalisation, by rate² ÷ batch | known for weights | van Laarhoven 2017; Ziyin et al. 2024 |
| a longer state gets weaker gradients | known for weights and hidden states | Chen et al. 2026 |
| scale control and mean removal pay off together | reported as a side result for test error (8.46% and 8.52% alone, 7.31% together) | Salimans & Kingma 2016 |
| states grow and align during plateaus | known, cause left open | Gopalani & Hu 2025 |
| training on several tasks shortens plateaus | known, explained by shared structure | Kim et al. 2024 |
| **an easy unrelated task stops this growth, and stops helping once the growth is stopped another way** | **not found in 49 papers** | |

The interaction in 2.6 is a controlled demonstration of something that could have been expected. Correcting the divisor in the backward pass acts like a larger learning rate, and a gradient that is the same for every input limits how large a rate is useful (Bjorck et al. 2018).

## 4. Limits
- One small transformer, synthetic tasks, mostly one learning rate. No replication by others.
- **Not a practical advance.** Plain Adam is already faster than SGD with a helper (investigative), and helpers do not help under Adam.
- On copying from context the repair gives only ×1.17, and on another group's plateau task ×1.3 to ×1.4 (both investigative).
- **The causal step from "growth stopped" to "learns faster" is supported, not proven** (2.3), and it covers one helper out of two (2.2).
- E16 and E17 used one stream of training data for all networks, so their intervals cover the initialisation only. E19 to E23 used a separate stream for each network.
- **The repair is not good everywhere.** With a cue that solves the training task perfectly, removing the shared gradient slowed the parity: medians went from 2,200 to 10,000 steps at a batch of 32 (the limit; 13 of 20 networks never learned), from 1,088 to 3,575 at 128 and from 775 to 2,312 at 512 (T53, investigative, not predicted, unexplained).
- Noise does not decide whether a cue helps or harms: larger batches shrink the help but do not reverse it (T53, investigative).
- "Not found in 49 papers" is not proof of novelty. Some papers were read only in part; `docs/06_novelty_check.md` says which.

## 5. Mistakes we made and corrected
1. **The normalisation as sole cause.** We first concluded that the growing divisor explained the stall, because a constant divisor removed it (T36). We had not measured the state in that arm. Measured later (T49), it was shrinking. The conclusion was withdrawn.
2. **Then we overcorrected** and ruled the divisor out. Networks that had already drifted showed it does matter once the shared gradient is stopped (T51, E22).
3. **A control that removed two things.** An earlier experiment (E8) seemed to show two strategies helping each other. Its baseline had also removed an extra clue about the answer. With the clue matched the effect was zero.

4. **"The helper works by preventing the growth" was written before it was measured.** It had been inferred from the repair. The direct measurement (E23) came after a reader asked for it. It held for one helper and not for the other.
5. **"Random walk"** was our wording for the growth. Our own data rule out the free version.
6. **Two sentences in draft 2 were wrong.** One said that removing the shared gradient made the parity ten times slower when a perfect cue is present. Tenfold is what the cue costs in a repaired network; the repair itself costs a factor of 3 to 4.5 there, or more. The other said that all treated networks are equally fast; in the confirmatory run, helper and repair together are slower than either alone.

The common lesson: measure the quantity an explanation relies on, in every arm.

## 6. Reproducing
Configurations are in `configs/`, protocols in `docs/04*`, analysis in `analysis/`. For example, for E20: `python src/runner.py configs/E20_divisor.json --procs 8`, then `python analysis/e20_analysis.py`.
