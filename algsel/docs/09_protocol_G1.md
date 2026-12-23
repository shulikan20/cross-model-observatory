# G1 (INVESTIGATIVE pilot, a gate): can common comparison methods tell "same strategy" from "different strategy"?

Written before any network of this pilot was trained.

**Larger question.** What evidence shows that two networks compute something the same way (`07_programme_review.md`, option 3)?
**Decision it changes.** Whether this becomes the main project, and whether cross-model work and rule transplantation have an instrument they can trust.

## Networks with known strategies
| testbed | strategies | training data | expected |
|---|---|---|---|
| **seq**: 3-layer transformer, 20 tables | copy from context / look up in the weights | each network on its own strategy's data | 10 and 10 |
| **par**: MLP, width 128 | parity of one set of bits / of another | the same for all (both work); each network settles by itself | up to 10 and 10 of 30 |

**Label, from behaviour only:** at least 95% right where the strategies agree, and more than 90% (or less than 10%) of answers following strategy 0 where they disagree. Others are dropped.

Initialisations 21000-21019 and 21100-21129. Every ordered pair (donor, recipient) of labelled networks. Null donors: 5 untrained networks.

## Methods (inputs where both strategies are right, so behaviour is equal)
- **Similarity:** CKA, RSA.
- **Stitching:** a linear layer trained on the task (*stitch_task*), or fitted to match states (*stitch_match*). Score: accuracy.
- **State transfer** (*swap*): the donor's last-position state for one input, mapped into the recipient while it reads another. Score: how often it gives the donor's answer.

**Added controls, tried as remedies. Neither needs to know the strategies:**
- *neutral_stitch*: the stitch fitted as above, tested on inputs drawn uniformly from the input space; agreement with the recipient.
- *neutral_behaviour*: the two networks' plain agreement on those inputs, with no look inside. If this does as well as the internal methods, looking inside adds nothing.

## Measures
- **The usual standard says "same"** when a pair scores above the 95th percentile of untrained donors at that layer and, for stitching and transfer, reaches at least half of the recipient's score with its own states, after chance is subtracted. **False alarm rate:** share of different-strategy pairs that pass. **Hit rate:** share of same-strategy pairs that pass.
- **Separation:** AUC of same against different pairs. 95% interval by resampling networks, 2,000 times.

## Gate
- **Go on** if, in both testbeds, at least one of the five methods has a false alarm rate of at least 50% at some layer, **and** some method or added control separates the pairs with AUC at least 0.9 (lower end above 0.75).
- **Stop** if every method separates easily at every layer (AUC at least 0.95 and false alarms below 10%), if nothing separates, or if a testbed has fewer than 6 networks per strategy.
- Anything else is **mixed**: reported as such, with no large run on it.
- If *neutral_behaviour* separates as well as the best internal method, the "remedy" is only a behavioural test. That is a finding, but it lowers the value of the project, and is said so.

## Known limits
Small networks. In **seq** the two groups saw different data, so a method could pick up the training data and not the strategy; **par** has no such difference. The last layer mostly holds the answer, which both strategies share by design, so agreement there is expected and says little about the computation. That is part of the point: the usual standard does not ask.
