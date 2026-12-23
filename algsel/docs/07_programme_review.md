# Programme review, 23 December 2026

*Part 1 was written before the results of T53 and E23 and before either agent reported.*

## Part 1: rules fixed in advance

### Three strands, kept apart
| strand | question | state |
|---|---|---|
| **A. Strategy selection** | How does a network choose between strategies that both work, and how do they affect each other? | Several confirmed results (E1b, E4 to E7, E12, E14). Not explained by strand B, and not invalidated by it. |
| **B. Representation drift** | Why does a small SGD transformer stall, and why does an easy helper shorten the stall? | Mostly confirmed, mostly built from known parts. Ends with E23. |
| **C. Cross-model representations** | Do different models share working internal variables? | Closed on 21 December. Similarity is shared; nearly every transfer was matched by simple baselines. |

No theory is claimed that covers all three.

### When T53 earns a confirmation
Only if all three predictions are met **and** the help actually turns into harm (not just to zero) either with the shared gradient removed or at the largest batch. Then: one confirmatory run, and nothing further on batch size, noise or optimisers without evidence from a second, different task. Otherwise T53 is logged and strand B closes.

### When the paper's main claim stands
Only if E23 meets P1 and P2.

### How directions are compared
1. **Importance:** would someone outside this project change what they believe or do?
2. **Novelty** after reading the closest papers.
3. **Evidence already in hand.**
4. **Feasible** on a laptop and one small container.
5. **Informative either way:** a negative result must also be worth reporting.
6. **Has a stopping point** that can be stated now.

A direction that fails 1 or 5 is not chosen, however cheap it is. The newest direction gets no bonus.

### Candidates
1. Close and publish what exists, with no new experiments.
2. Strategy selection in pretrained language models: when fine-tuning data fit two rules, does learning speed in isolation predict which rule is adopted?
3. Networks with known strategies as ground truth for methods that claim to detect "same computation". Links strands A and C through a shared tool, not a shared theory.
4. Cross-model: do shared word geometries reflect shared use?
5. Rule transplantation between independently trained networks.
6. Noise and the sign of the interaction (T53's continuation).
7. The drift under Adam and at larger scale.

## Part 2: comparison (provisional, before T53 and E23)

Inputs: `08_critical_review.md`, an independent literature review (36 papers read in part), and my own check of the five closest rivals to option 3.

| option | important? | new? | evidence in hand | laptop | informative both ways | verdict |
|---|---|---|---|---|---|---|
| 1. Close and publish what exists | modest | drift: mostly known parts. Baseline result (strand C): medium | strong | yes | n/a | **Do for the drift line**, short, after E23 |
| 2. Which rule does a fine-tuned language model adopt? | **high** | low: isolated learnability already predicts it (Lovering 2021; Shinoda 2022). Open: when and why it fails | E6 shows one clear failure, in a toy | partly | only if the misses repeat | **Reserve** |
| 3. What evidence shows that two networks compute the same way? | **high** | medium, narrowed below | networks with known strategies (A); a set of baselines that dissolved most transfer claims (C) | yes | yes | **Recommended, behind a gate** |
| 4. Do shared word geometries reflect shared use? | high | medium | one robust geometric result; no instrument that measures use | partly | no: earlier failures could not tell "private" from "out of reach" | Not before option 3 supplies a trusted instrument |
| 5. Rule transplantation | medium to high | low for methods, medium for a strict test | mostly negative once baselines were added | yes | no, for the same reason | Not before option 3 |
| 6. Noise and the sign of the interaction | low to medium | medium | T53 | yes | weak: once the plateau is gone a cue can only cost | **Stop** unless T53 meets its rule |
| 7. Drift under Adam and at scale | medium | low | points against it (T42, T43) | poor | weak | **Stop** |

### Why option 3, and what is already taken
**Question.** Researchers conclude that two networks "share" a computation when a similarity score is high, a stitch works, or a transferred state changes behaviour, and beats a random control. **How often would that standard say "same" for networks known to use different algorithms?**

It uses strand A's networks as ground truth and strand C's baselines as candidates for a better standard. It shares a tool with both and needs no common theory.

**Already known, so not to be claimed:**
- Stitching joins networks that use different *cues*, even clustered noise (Smith et al., ICML 2025, read to section 5).
- A stitching variant that respects invariances does better on such pairs (Athanasiadis et al., 2505.20142).
- Unrestricted causal alignment fits random networks (Sutter et al., 2507.08802).
- Causal abstraction scores were benchmarked against invalid *explanations of one system* (Meloux et al., 2607.00267). That is not a comparison of two networks.
- Model Alignment Search compares networks causally, without pairs of known-different algorithms in the parts read (Grant, 2501.06164).

**Not found in these or in the 36 papers:** one test that crosses same and different *algorithm*, at equal behaviour, with several method families and the usual controls, and reports false-alarm rates.

**Weak point.** "A popular method is fooled" is half known. The result is worth a paper only if it (a) covers the evidence standard and not one method, and (b) says which added control repairs it.

### Gate before any large run
A small pilot with two kinds of known-different pairs, all labelled by behaviour on inputs where the strategies disagree: two parities on different bits, and copying from context against a lookup table.
- **Go on if** at least one common method, passing its usual random control, calls different-strategy pairs "same" in a sizeable share of cases, **and** at least one other method or added control separates them.
- **Stop if** every method separates the pairs easily (nothing to warn about), if none does (no remedy, half known), or if the labels are not clean.
- **Decision it changes:** whether options 4 and 5 have a trustworthy instrument at all, and whether this becomes the main project.

## Part 3: after T53, the G1 pilot and a second critical review (23 December 2026, 23:20 UTC)

**T53 did not meet its rule.** The sign does not flip. Option 6 is stopped.

**G1 passed its gate as written, but the gate was badly designed, and I do not act on the pass.** A second independent review found this, and I agree:
- With the parities the only place to compare is directly before a linear read-out. Any donor whose answer can be read off linearly can then be stitched. The 100% false alarms there are true by construction, and so are most of those in the transformer's last layer.
- State transfer and the matching stitch use the same map there, so they are one fact and not two. In the transformer's last layer they differ in which positions the map was fitted on, so 0% against 100% is not a difference between methods.
- The labels come from inputs where the strategies disagree, and half of the "neutral" parity inputs are such inputs. That behaviour separates them there follows from the labels.
- The one false alarm that is not trivial (task-trained stitch, middle layer, 76%) comes from the "half of own score" mark: the scores themselves, 0.97 against 0.59, separate perfectly.

**My error:** the gate said "at some layer", which let the trivial layers decide. A gate has to exclude outcomes that are certain in advance.

**Option 3 as a new project is dropped.** What is left is one caution: before looking inside, check behaviour where the candidate strategies disagree. Sensible, not a discovery.

### Final ranking
| | direction | why | stop |
|---|---|---|---|
| 1 | **Finish the paper-ready part of the baseline result** (strand C): the confirmatory GPT-2 run of 16 December (R1-X-1b), pre-registered and lost before it gave any result | Strongest finding in the repository by the critic's account. The first result used a measure and a control chosen after looking; this run fixes both, on unused models. **Changes:** whether "probe transfer between models needs a token-embedding baseline" holds beyond one model pair. A failure shrinks the claim to Pythia and is reported as such. | After this one run, or if it projects to more than a day |
| 2 | **Two short write-ups:** the baseline result; the helper and drift result | All else is done. They stay separate: no common theory | When both are honest drafts |
| 3 | **Which rule does a fine-tuned language model adopt, and when does learning speed mispredict it?** | The most important open question on the list and the true successor to the original one (strand A). Least ready: the basic prediction is published, and our one clear failure (E6) is a toy under SGD | Not started. Needs a full reading of the closest papers first, then a small pilot that stops if mispredictions do not repeat across seeds |
| 4 | Answers the map never saw (H-025) | Weakly informative as designed: six answer pairs, no unembedding baseline | Not started |
| - | Noise, drift at scale, G1 at scale, rule transplantation | See part 2 and above | Stopped, or waiting for an instrument |
