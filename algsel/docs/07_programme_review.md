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
