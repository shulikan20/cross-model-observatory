# Candidate research directions, gap assessment and selection

Written 21 December 2026, after the literature review (`01_literature_review.md`).

Four candidates were assessed. They are deliberately different in kind:
- **A** asks a scientific question about training dynamics.
- **B** is a methodological question about evidence.
- **C** belongs to a different subfield (reasoning in language models).
- **D** asks about path dependence after selection.

## Candidate A: what decides which of several sufficient strategies a network learns?

This is the suggested starting point, but I narrowed it after reading.

**Established:**
- Alternative solutions exist and differ across seeds.
- Population fractions can be steered by data, initialisation scale and width.
- Several accounts each fit their own setting:
  - kinetic (Nguyen & Reddy 2025);
  - Bayesian / loss–complexity (Wurgaft et al. 2025);
  - LLC / susceptibility (Wang & Murfet 2026);
  - interacting competition (Ding et al. 2024);
  - data-diversity theory (Kawata et al. 2025).

**Gap:**
1. The accounts disagree on one concrete point: whether competing strategies interact only through the shared error ("explained away", Nguyen & Reddy) or also directly through shared parameters (Ding et al.; Hwang et al. 2026). No study has separated these with an intervention.
2. Per-network prediction of the selected strategy is explicitly open (Gatmiry et al. 2026, conclusion).
3. Huang et al. (2025) name the extension of degeneracy analysis to tasks with qualitatively distinct solutions as future work.

**Is a contribution new?** Mostly yes, with a caveat. The ingredients exist: redundant-cue datasets (Hermann et al. 2024), parity learning-time theory (Barak et al. 2022), and the kinetic ansatz (Nguyen & Reddy 2025). The new element is the **counterfactual, seed-paired design**:
- each network is trained from the same initialisation, and on synchronised data streams, under three data conditions (both strategies valid, only A valid, only B valid);
- this turns "does learning speed alone decide?" into a per-network prediction that can fail;
- the departure from it can then be decomposed into initialisation, data stream, and interaction between strategies.

I found no study doing this (searches listed in the review).

**Importance:**
- If selection reduces to single-strategy kinetics, a simple law predicts which algorithm a network uses from measurements made without the competitor. That would unify the data-diversity, initialisation-scale and width effects as effects on speed.
- If it fails, the failure says what kind of interaction must be modelled. Both outcomes are informative.

**Tractability:** high.
- Strategies with known ground truth are available.
- Behaviour on conflict inputs identifies the strategy used, with no alignment maps (in line with Sutter et al. 2025).
- Thousands of runs are affordable on 4 CPU cores. The pilot measured about 2–10 s per run.

**Decisiveness:** high for the race-vs-interaction question, because the prediction is per network and quantitative. It is weaker for "why", which needs the follow-up intervention experiments.

**Risks:**
- The isolation manipulation changes the data, not only the competitor's availability (addressed in the specification, §5).
- The first testbed (two parities) uses the same kind of algorithm on different inputs, so "strategy" there means "which sufficient computation". Qualitatively different algorithms are needed for generality (roadmap E3–E4).

## Candidate B: calibrated tests of algorithmic equivalence between networks

**Established:**
- Flexible causal alignment is vacuous (Sutter et al. 2025).
- Mechanistic explanations are non-identifiable (Méloux et al. 2025).
- Congruity is calibrated on RASP ground truth (Sun & Toneva 2026).
- Representational similarity can be high in random networks (Usama & Chang 2026).

**Gap:** a benchmark of equivalence methods against trained networks of known strategy (not hand-coded RASP), with matched null models.

**Novelty:** moderate. The area is moving fast; at least three 2026 preprints propose new equivalence measures (tensor similarity; congruity; "the price of knowing how a network computes").

**Importance:** real but instrumental.

**Tractability:** high. Candidate A's trained networks would in fact be a natural benchmark for B.

**Decisiveness:** good for "method X fails", weaker for a positive scientific claim.

**Decision:** fold B in as a secondary output of A. Networks with known, behaviourally verified strategies are exactly the ground truth B needs.

## Candidate C: does a small model's chain of thought causally mediate its answer?

**Established:**
- Chains of thought are often not faithful (Chen et al. 2025; Zhao et al. 2025, "decorative" steps).
- Faithfulness numbers depend on the classifier (Young 2026).
- Synthetic studies exist (Wang, Alazali & Zhong 2026: faithful step-wise reasoning only below a noise threshold).

**Gap:** a mechanistic account of when training makes intermediate tokens causal rather than decorative.

**Novelty:** low to moderate. This is a crowded and fast-moving field; the synthetic version is already done (Wang et al. 2026).

**Feasibility:** poor on CPU for anything beyond toy settings. The interesting regime (RL-trained reasoning models) needs GPUs.

**Decision:** rejected for now, on novelty and feasibility.

## Candidate D: hysteresis of strategy selection

Once a network has committed to strategy A, does removing A's validity switch it to B as fast as B is learned from scratch? Is the abandoned A still present (resistance and persistence)?

**Established:**
- Fine-tuning often fails to change mechanisms (Lubana et al. 2023).
- Spurious features are not forgotten after core features are learned (Qiu et al. 2024).
- ICL can be transient (Singh et al. 2023).

**Gap:** a quantitative relation between how a strategy was selected and how hard it is to dislodge.

**Novelty:** moderate.

**Decision:** a natural second-stage question once A has a working kinetic model (roadmap E5). It needs A's machinery, so it is not run first.

## Scoring (1 = poor, 5 = strong; my judgment, with reasons in the sections above)

| criterion | A | B | C | D |
|---|---|---|---|---|
| scientific importance | 4 | 3 | 4 | 3 |
| novelty (after the 2024–26 literature) | 4 | 2 | 2 | 3 |
| theoretical foundation available | 4 (kinetic, Bayesian, parity theory) | 3 | 2 | 3 |
| experimental tractability | 5 | 4 | 2 | 4 |
| ability to obtain decisive evidence | 4 | 3 | 2 | 3 |
| feasibility on CPU | 5 | 4 | 1 | 5 |
| publishable contribution | 4 | 3 | 2 | 3 |

## Selection

**Candidate A is selected, sharpened to one question:**

> When two strategies can each solve a task, is the strategy an individual network adopts determined by how fast each strategy would be learned on its own, or do the strategies interact during learning, and if so, how?

**Why not simply adopt the suggested framing ("what determines which strategy a network learns")?** As stated, it is already answered for many specific cases: data diversity, initialisation scale and width all matter. A list of further factors would add little. What is *not* answered is whether those factors act through one common pathway (single-strategy learning speed) or through interaction. That is a question with a sharp yes/no prediction.

**What I am not claiming:**
- The approach is not new in its parts: kinetic models, redundant-cue datasets and parity theory all exist.
- The first testbed's "strategies" are two instances of one algorithm class on different inputs. The claim to be about *algorithms* depends on E3–E4, where the strategies are qualitatively different.
