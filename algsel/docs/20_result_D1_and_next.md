# D1: result, and what it justifies (25 December 2026)

## Result in plain language
A detector for "this model will get the fact right" was trained on model A and moved to model B. On all facts it looks almost as good as B's own detector. **Where the two models differ, most of that is gone.**

| facts | moved detector | B's own detector | B's own confidence, no labels |
|---|---|---|---|
| all test facts | 0.848 | 0.888 | 0.709 |
| **exactly one model is right** | **0.537** [0.518, 0.557] | 0.672 [0.654, 0.689] | 0.646 [0.628, 0.665] |

(0.5 = chance. Four models, 12 pairs, 344 to 446 such facts per pair.)

**Verdict by the rules fixed in advance: does not read the target.** The test was readable: B's own detector beats word counts by 0.128, and where the models agree the moved detector keeps 95%.

## How far to trust it
- **The verdict is borderline.** The moved detector keeps 22% of B's own edge; the limit was 25%, and the interval is 10% to 33%. In 73% of resamplings it falls below the limit.
- **"Reads nothing" would be wrong.** It is above chance, and giving B the private part of another fact lowers it to 0.394.
- **It depends on how one counts (exploratory, after the verdict).** Comparing only facts of the same kind, it keeps 42% [28%, 56%], which would have been "in between". Part of the loss is that the detector carries over which *kinds* of facts A is good at.
- **What holds in both ways of counting:**
  1. the moved detector stays clearly below B's own detector;
  2. B's plain confidence in its first token beats it by about 0.10 on these facts, though the moved detector wins clearly on all facts. **The usual test and the test on disagreements rank the two methods in opposite order.**
- Four small base models from three developers, short facts, one label type. The intervals cover facts, not models.

**Safe sentence:** *Overall scores hide most of what a moved detector misses about the particular model.*
**Not safe:** "moved detectors only read the text."

## Is it new?
The own-against-peer advantage on disagreement facts is known (Ashuach et al. 2026, 2604.12373). Not found in the papers read: the same test for a *moved* detector, and the reversed ranking against plain confidence. It is a useful check, not a discovery.

## Next step: a proposal, not started
**D2. Models that behave differently on identical text.** D1's weak point is that right and wrong answers are partly set by the text, so the counting matters. Training removes that.

- **Larger question:** can a detector built on one model find *hidden, model-specific* behaviour in another?
- **Set-up:** give copies of small models a secret: each deliberately answers wrongly about its own random half of the subjects. Which half is drawn by lot, so the text says nothing and chance is exactly 0.5. Train the detector on A's secret, move it to B, test on B's.
- **Compare:** B's own detector (best possible), B's plain confidence, and the same moved detector on B before the training (must be at chance).
- **Decision it changes:** whether label-free transfer can be trusted for hidden behaviour. If the moved detector finds it, D1's pessimism is limited to natural knowledge. If not, there is a clean warning for people who reuse monitors.
- **Stop:** if B's own detector cannot find the secret, or if the literature check shows that this has been done. That check comes first; model organisms with hidden behaviour are an active field.
- **Cost:** fine-tuning small models on the Mac, no money; time to be estimated after a first training run.

## Literature check for D2 (same day; three searches, about 65 abstracts, two papers in passages)
**The area is busy, but this exact test was not found.**
- **Rift** (2606.17229, passages): a deception detector moves between three model families with relative representations, mean AUC 0.933. But honest and lying prompts are *different texts* (a role-play instruction against a plain question). The authors name this confound; matching prompt lengths breaks the transfer for one family.
- **Shared backdoor features** (2606.07963, passages): a detector trained on one backdoor finds others within a model family, and similar features appear in three families. The label is again visible in the text: the trigger is there or not.
- **Password locks** (2612.33995, abstract): locks trained into the same kind of model share a direction.
- **Lie detectors on trained models** (2606.12618, abstract): detectors that work on instructed lies drop sharply on trained ones. A warning that D2 may end as "not readable".

**What D2 would add:** a case where the text carries no information about the label, by construction, in both models. In the two papers read, the text does carry it.

**Narrowed plan:** a pilot with one pair of models from different developers, in both directions. More pairs only if B's own detector finds the secret.

**An outcome to exclude in advance:** the secrets must be drawn independently for A and B. If they overlapped, a detector following A's list would look as if it read B.
