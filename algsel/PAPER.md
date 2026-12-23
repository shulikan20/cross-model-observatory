# An easy unrelated task speeds up a hard one by stopping noise-driven growth in a small transformer

*Draft 1, 23 December 2026. Every number is from a confirmatory run on fresh initialisations unless marked (investigative). None has been replicated by anyone else.*

## Summary
A small transformer trained with SGD on a hard task (the parity of 3 bits out of 16) sits on a long plateau before it learns. Mixing in examples of an easy task that says nothing about the hard one shortens the plateau 2.6 times, at the same total amount of data. We ask why.

While nothing easy is there to learn, noise in the training steps makes the network's final internal state grow, mostly in a part that is the same for every input. Holding that part still, with no helper task, speeds up the hard task 3.1 times (60 of 60 networks), and the helper then no longer helps. So the helper works mainly by preventing this growth.

The growth and the slowdown come from the part of the gradient that is shared by the whole batch. Removing only that part gives the full gain. The final normalisation adds a second cost, but only in a network that has already drifted, and correcting it pays off only once the shared gradient has been stopped.

The remedy is a known method, and most ingredients of the explanation are known. What we did not find in 49 papers is the explanation of the helper effect.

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

### 2.2 The helper works by preventing growth of the final state
We hold the batch mean of the state before the last normalisation at its initial value.

| comparison | ratio | networks faster |
|---|---|---|
| holding the mean, no helper | ×3.12 | 60 of 60 |
| helper, ordinary network | ×2.43 | 85% |
| helper, mean held | ×0.68 | 30% |

(E17.) The difference between the helper's two effects is ×3.98, interval well away from 1. In a repaired network the helper costs time, as expected from the examples it displaces.

### 2.3 The growth is driven by step noise
- Growth depends on learning rate² ÷ batch size, as a random walk would. Three settings matched on that quantity grew alike (ratios 0.91 to 1.09), two unmatched ones did not (0.47 and 1.68), with nothing fitted (investigative, T44).
- So the repair should matter most in small batches. It gives ×4.65 at a batch of 32 and ×1.65 at 256; the gain is larger at 32 in 40 of 40 networks (E19).

### 2.4 The shared gradient does the damage from the start
Five arms from the same 40 initialisations (E20):

| change | speed-up | state length by step 400 |
|---|---|---|
| none | 1 | ×1.75 |
| hold the shared part of the state | ×4.12 | ×1.08 |
| remove only the shared part of the gradient | ×4.17 | ×1.07 |
| correct the final divisor, forward and backward | ×0.91 | ×1.97 |
| constant divisor | ×4.94 | ×0.65 |

Removing the shared gradient keeps 1.01 [0.96, 1.04] of the full gain. Correcting the divisor gains nothing. The constant divisor helps, but it also stops the growth, so it is not evidence that the divisor was the problem.

### 2.5 The normalisation matters only in a drifted network, once the shared gradient is stopped
Networks drift for 1,000 steps before anything is changed; 38 of 40 had not yet learned (E22).
- With the shared gradient stopped, correcting the divisor speeds learning ×1.49 [1.45, 1.54], 38 of 38. This removes 80% [76, 88] of the harm done by the grown state.
- With the shared gradient left running, a network with the same correction is ×1.85 [1.60, 2.16] slower, 37 of 38.

- The benefit lies entirely in the backward pass. Correcting only the gradient passed back gives ×1.53 (27 of 27); correcting only the forward signal gives ×1.01 [0.98, 1.03] (investigative, predicted beforehand, T52). So a longer state slows learning by weakening gradients, which is the known effective-learning-rate effect.

We did not compare the correction alone with no change at all in a drifted network. That it gains nothing on its own is known only from the start of training (2.4).

### 2.6 Against a simple alternative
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
| **an easy unrelated task helps because it prevents this growth** | **not found in 49 papers** | |

The interaction in 2.5 is a controlled demonstration of something that could have been expected. Correcting the divisor in the backward pass acts like a larger learning rate, and a gradient that is the same for every input limits how large a rate is useful (Bjorck et al. 2018).

## 4. Limits
- One small transformer, synthetic tasks, mostly one learning rate. No replication by others.
- **Not a practical advance.** Plain Adam is already faster than SGD with a helper (investigative), and helpers do not help under Adam.
- On copying from context the repair gives only ×1.17, and on another group's plateau task ×1.3 to ×1.4 (both investigative).
- 2.2 shows the main route, not the only one. The share that remains cannot be separated from the cost of the displaced examples.
- "Not found in 49 papers" is not proof of novelty. Some papers were read only in part; `docs/06_novelty_check.md` says which.

## 5. Mistakes we made and corrected
1. **The normalisation as sole cause.** We first concluded that the growing divisor explained the stall, because a constant divisor removed it (T36). We had not measured the state in that arm. Measured later (T49), it was shrinking. The conclusion was withdrawn.
2. **Then we overcorrected** and ruled the divisor out. Networks that had already drifted showed it does matter once the shared gradient is stopped (T51, E22).
3. **A control that removed two things.** An earlier experiment (E8) seemed to show two strategies helping each other. Its baseline had also removed an extra clue about the answer. With the clue matched the effect was zero.

The common lesson: measure the quantity an explanation relies on, in every arm.

## 6. Reproducing
Configurations are in `configs/`, protocols in `docs/04*`, analysis in `analysis/`. For example, for E20: `python src/runner.py configs/E20_divisor.json --procs 8`, then `python analysis/e20_analysis.py`.
