# Reassessing the research programme (16 December)

*Written 2026-12-16, ~09:40 UTC, in answer to your request for an independent reassessment. This replaces the priorities in `docs/strategic_review_2026-12-15.md`; that file stays as the record of yesterday's view.*

**How to read it:**
- I did not start from your framing, ChatGPT's proposal or my own earlier plan. Where I disagree with any of them, I say so.
- **Literature:** ✓ means I checked online today or yesterday; (mem) means cited from memory, so treat its details as provisional; (note) means it comes from the proposal you pasted and I have not checked it.
- **Evidence labels** are as everywhere in the repo:
  - **Result:** pre-registered, one look at held-out items.
  - **Observation:** exploratory.
  - **Hypothesis:** an untested explanation.
  - **Speculation:** a possibility with no data yet.

---

## 0. The short version

1. **What changed in the last 48 hours.** Random-init donor networks reproduce a large share of our cross-model "transfers" (D-047, D-048, ORG-5, H-084).
   - Three confirmed or supported claims were downgraded to "alive": H-038, H-024 and H-082/083 (organisms).
   - The rest stand only with a quoted floor.
   - **This is the most important result of phase 2.** It is not a nuisance to route around: it says what the cross-model method was measuring.
2. **My reading of it:** *information is cheap; organisation is learned.*
   - An untrained network already carries which tokens are present and where. A fitted linear map is a supervised probe that lands any consistent difference onto the recipient's few readout directions (H-011, ORG-5).
   - So "B can use A's state" mostly measures **whether the difference is decodable**, not whether A and B organise it alike.
   - What learning adds lies elsewhere: **format** (linear, abstract, invariant to the irrelevant), **causal use**, and possibly **composability**. This is the part that might be shared or not.
3. **The central question, revised:** *When does learning turn information that is merely present into a variable the model computes with? Are those variables the same across independently trained systems when they are identified separately in each, with no fitted map doing the work? And can they be combined?*
   - "Do models share representations?" is retired as the central question: the honest answer to it is "trivially yes for information, unclear for organisation".
4. **Three lines deserve paper-level work (§6):**
   - **P1:** untrained-donor floors for cross-model transfer. A methods result, nearly ready.
   - **P2:** criterion variables (the RQ1 cluster). Confirmed in two held-out families, but needs a map-free identification and an independent implementation.
   - **P3:** learned format vs information over training. The most important for your theory, but at an early stage.
   - Everything else stays exploratory, including vision, affect, conflict and communication.
5. **Retire or demote:**
   - nature/convention as an *explanatory* variable;
   - raw geometric convergence claims;
   - single-direction cross-model steering without untrained donors;
   - organism *map-transfer* claims.

   The organisms themselves stay. They become the place where formation and integration can be studied with the training data under our control.
6. **Your unification view is not yet testable with what we do**, and I say why in §3.4.
   - With frozen models, "interaction" is in-context information acquisition. What we see there looks like overwrite by recency and strength (H-022, H-036, H-054), not reorganisation.
   - Persistent integration needs weights to change. I propose testing it by merging and distilling small models trained on controlled worlds (§7, E5).
7. **Applications:** none are established.
   - The audit protocol is a genuine methodological contribution.
   - "Text beats latent for discrete facts" is practical guidance with modest evidence.
   - Nothing else should be presented as an application yet.

---

## 1. What the evidence says after the controls

### 1.1 What survived the random-donor audit

| claim | what moves | random / trained | verdict | what it now means |
|---|---|---|---|---|
| H-038 rule part across families | one direction at query tokens | 0.61 / 0.99 | generic | any network's word difference supplies it |
| H-024 one-word label transplant | label token positions | 0.77 / 1.03 (test, D-048) | generic | the label's token identity crosses |
| H-082 / H-083 organism codes | dominant 1–3 axes | ≈ half of trained (20 nets) | generic-to-partial | trained donors fix the *sign* of the axis, little else |
| H-031 operator, replacement | processed positions after the operator | 0.05 / 0.14 (test, D-048) | intermediate | a small processed component crosses families |
| H-034 object at shallow depth | object token | 0.15 / 0.38 | intermediate | trained donors match B's own state; random ones don't |
| H-035 vision → LM relation kind | injected at mid depth | 0.64 / 0.80 (chance 0.5, 6 seeds) | intermediate | +0.15 over the floor; modest |
| H-025 latent channel, late final position | whole late state, content-subtracted | 0.04 / 0.44 | donor-specific | real; protected by the subtraction design |
| H-029 operator within Qwen | stitched processed state | 0.00 / 0.34 | donor-specific | real, within one family |

**Observation (the pattern behind H-085):**
- Where the two prompts differ *in their tokens* at the patched positions, random donors do almost as well as trained ones.
- Where the tokens are identical and the difference exists only because the model read the context, trained donors win.
- H-085 tests this on 8 new rules and new seeds; it is running on your Mac now.
- If it holds, it is a clean, general statement: **map-based transfer measures token-level information unless the positions are token-identical.**

### 1.2 What never depended on maps

These are within-model interventions or behavioural measures, so the audit does not touch them:
- **H-081, the criterion variable:** confirmed in Falcon3-3B and Gemma-2-2B; Llama-3.2-3B is consistent on the independently written set.
- Also within-model: H-071, H-073, H-060, H-057, H-046, H-047; H-041/H-042/H-045 (form and language); H-021 (affect); H-018 (association over application).

They stand as before. Their limits are the ones in yesterday's review: one generator lineage, one vector construction, two or three families.

### 1.3 Converging evidence vs independent replication

| status | hypotheses | why |
|---|---|---|
| independently replicated | H-001 (our replication of an external paper); H-019 (our measurement agrees with published convergence-over-training results) | a different team's result reproduced |
| held-out, independent stimuli | H-081 (frozen spec, independently written stimuli, 2 new families) | closest we have to replication; same code and same intervention method |
| held-out within paradigm | the other ~27 "confirmed_heldout" | protects against item overfitting only |
| converging lines | about 7 lines (evidence ledger) | grouped by shared generator, method and models |

**Nothing of ours has been reproduced by a second implementation.** I want to be plain about that when we write anything up.

### 1.4 Negative results that should shape the programme

These are among our most trustworthy findings, because nothing in our process pushes toward them:
- **Pooling mapped donor states does not beat the best donor** (H-004). Nor does a narrator with access to internal state beat the model's own confidence (H-043).
- **No shared low-rank late selection stage** for two criteria (H-075).
- **Image-only vision models do not share relational organisation with LMs beyond pixel layout** (H-033). They do share some class geometry and relation-kind use (H-027, H-035).
- **Nature/convention:**
  - no reliable difference in cross-model agreement (H-016 dropped);
  - in one photo domain, the predicted direction was refuted (H-056);
  - the flags result (H-028) is better explained by visual-symbol arbitrariness than by "convention".
- **Rule codes track the textual edit more than the computation** (H-051). This sits uneasily with H-057/H-060 and is unreconciled.
- **Attention-band localisation of rule reading** did not generalise across families (H-052 dropped, H-053 refuted).

---

## 2. The central research question now

### 2.1 Why the old question no longer serves

The phase-2 brief asks *what, if anything, models share*. Our data now answer the easy half: **a great deal of information is shared, including by networks that never learned anything.**
- Random transformers can do non-trivial algorithmic tasks when only their embeddings and readout are trained (Zhong & Andreas, NeurIPS 2024 ✓). Untrained encoders preserve most of the input's information, which is why probing needs control tasks and information-theoretic baselines (Hewitt & Liang 2019 (mem); Pimentel et al. 2020 (mem)).
- Stitching layers can connect networks whose similarity indices are low, so matchability is not similarity (Csiszárik et al., NeurIPS 2021 ✓; Bansal et al. 2021 (mem)).
- The headline "models are converging" result shrinks a lot once width and depth confounds are calibrated. Global geometry loses its convergence trend; only *local neighbourhood* agreement survives (Gröger et al., "Revisiting the Platonic Representation Hypothesis: an Aristotelian view", 2026 ✓).
- Our own H-012/H-013 (geometric optima ≠ functional optima) and ORG-5 (transfer guaranteed by the recipient's dominant axes) are versions of the same lesson.

So "shared?" is the wrong level. The interesting part is **what learning does to information**, and whether *that* converges.

### 2.2 The question I propose

> **When does learning turn information that is present into an organised variable the model computes with? Are such variables the same across independently trained systems, judged by their causal role rather than by an alignment map? And do they compose?**

Each part comes with a measurable floor:

| part | measured as | floor that must be beaten |
|---|---|---|
| organised | linear accessibility, abstraction (cross-condition generalisation, CCGP; Bernardi et al., Cell 2020 ✓), invariance to irrelevant change | the same measure in an untrained network of the same architecture (multi-seed) and a token-identity baseline |
| computed with | interchange interventions on-distribution (Geiger et al., causal abstraction / DAS (mem)) | norm-matched noise, random subspace, sham |
| same across systems | identify the variable *separately* in each model, then compare causal signatures on a fixed battery; maps only as a secondary check | untrained-donor maps (D-047/D-048); a token one-hot "donor" |
| composes | does applying two separately found variables produce the composed behaviour, beyond the sum of their biases? | additive prediction from each alone |

### 2.3 How this connects to your five questions

It keeps them, but reorders them around one axis: **information → format → function → composition → interaction**. Each arrow is a separate empirical claim, and so far we have evidence only for parts of the first three.

---

## 3. Assumptions: retain, revise, drop

### 3.1 Retain
- **Intervention as the centre of gravity.** Every downgrade came from a stronger intervention control; geometry alone would never have caught them.
- **The three modes and pre-registration.** D-048 is a case where the discipline caught our own error, in both directions: H-031 came back.
- **Similarity ≠ function, always paired.** Gröger et al. now supply an outside reason too.
- **Small models on CPU.** Our questions are about method and organisation, not scale.

### 3.2 Revise
- **"Shared structure in different coordinates."** Restate it as a hypothesis about *variables identified by causal role*, not about subspaces matched by a map. A fitted map is a probe; it can manufacture correspondence.
- **"Representations as reusable computational components"** (your framing, and ChatGPT's). Within a model there is real evidence for reuse:
  - the max/min code acts on two-digit numbers, animal sizes and plain-language comparisons (H-071, H-047);
  - it transfers across wordings (H-057).

  There is also evidence against a clean component view:
  - the property is attached by association whether or not the rule applies (H-018);
  - codes track the textual edit (H-051);
  - the classification rule is looked up at answer time rather than re-encoded (H-017).

  The literature has the same tension. Arithmetic in LLMs looks like a "bag of heuristics" rather than an algorithm (Nikankin et al., ICLR 2025 ✓), and models fail to compose separately learned facts latently (the "two-hop curse", Balesni et al. ✓). A 2026 paper argues the latter is partly about the format the facts were written in ("Write facts the way models read them", arXiv 2611.01519 ✓).

  **Revision:** treat "component" as one of four competing frameworks (§4), not as the working assumption.
- **Organisms.** Stop using them to claim cross-model transfer: ORG-5 showed the target is one-dimensional, so maps succeed by construction. Use them for what only they allow:
  - training data under our control;
  - formation over training;
  - merging and distillation.

  Kniazev & Fijalkow (2026 ✓) is a model of this: a small transformer trained from scratch on Sudoku traces, where the world structure is known exactly.

### 3.3 Drop
- **Nature vs convention as an explanatory variable.** Three tests found nothing or the opposite (H-016, H-056, G5). Keep it as a stimulus tag, as the brief asks, but stop designing experiments around it.
  - **Diagnosis:** the variable is confounded with frequency, visual arbitrariness and domain. The data don't separate it from those.
- **Raw geometric convergence as evidence of shared world-pictures.** Global CKA-type convergence is substantially confounded (Gröger et al. ✓). Only local neighbourhoods plus a functional pairing count.
- **Single-vector cross-model steering as evidence of shared variables**, unless it has a multi-seed untrained-donor floor and the positions are token-identical.
- **Latent pooling and narrator-style communication** (H-004, H-043, COM-1/2): repeatedly negative.

### 3.4 Your unification view: not yet tested, and not testable in-context

The three alternatives are unification, preservation of useful differences, and productive reorganisation. **They are claims about what persists after interaction.**

What we have:
- **H-022:** through text, B updates by message content, not by sender, so there is no compatibility effect.
- **H-036:** resistance to a foreign rule state is a strength threshold, not opposition.
- **H-054:** the later of two conflicting rules wins.

These fit a simple null: **in-context integration is information acquisition with recency and strength thresholds.** None of them involves reorganisation, and none can persist, because frozen weights forget the context.

**Consequence:** testing unification needs interaction that changes weights. The cheapest clean version uses our organisms (§7, E5):
- merge two models trained on different parts of one world;
- distil one into the other;
- or continue training one on the other's outputs;
- then measure what each loses, what survives and what is new.

There is a literature to lean on:
- model merging and permutation alignment (Ainsworth et al., Git Re-Basin, 2023 (mem); Wortsman et al., model soups, 2022 (mem));
- knowledge distillation, which is known to transfer function imperfectly (Stanton et al. 2021 (mem)).

---

## 4. Competing frameworks and what separates them

| framework | core claim | predicts | current evidence |
|---|---|---|---|
| **F1 convergent organisation** ("Platonic") | independently trained models converge on the same organised variables | map-free causal signatures match across families; untrained floors far below | weak after controls; local neighbourhoods only (Gröger ✓); H-081 profile repeats across families *within* models |
| **F2 recipient readout / map-as-probe** | cross-model transfer = a supervised map onto B's low-dimensional readout | untrained donors succeed wherever the information is token-visible | strong: D-047/D-048, ORG-5, H-084; H-085 is its sharpest test |
| **F3 task-dependent abstraction** | what is organised depends on the training objective, not on a world-truth (Li, Cao & Cheung, NeurIPS 2024 (note)) | organisms trained on different objectives over one world organise it differently | untested by us; organisms make it testable |
| **F4 reusable components** | models build variables that are portable across contexts and composable | composition beyond additive bias; the same variable across tasks | portability within a model: yes (H-071, H-057); composition: untested |
| **F5 bag of heuristics / association** | behaviour comes from many shallow associations, not variables (Nikankin ✓) | no composition; effects track surface edits | H-018, H-051, H-017 lean this way |
| **F6 degeneracy** | same function, different internal realisation (Prinz et al. 2004 (mem), neuroscience) | causal signatures match, but no low-rank map aligns the variables | untested; needs map-free identification |

These are not mutually exclusive. Our data already suggest **F2 governs information transfer**, while **F4 and F5 compete inside each model**. The question that matters is which of F1, F3 and F6 describes the *organised* part.

**Mechanistic analogue worth noting:** in vision, cross-model circuit discovery finds a compact set of shared features that reproduces 89–98% of each model's class circuit. A complementary set of shared features is used by only one model's circuit (Thasarathan et al. 2026 ✓). That is F1 and F6 at once: shared parts, weighted differently. **We have never reached the circuit level**; this is the right target for a later stage, not now.

### How organisation, function, composition and interaction relate, on current data

1. **Organisation → function.**
   - Global geometry is a weak guide: the optimum is misplaced (H-012, H-013), and the depth/width confounds are known.
   - The geometry that matters functionally is the **recipient's low-dimensional readout** (H-011, ORG-5). Variance-dominant axes are not a reliable proxy for what is computationally important (Lampinen et al., TMLR 2024, and the 2026 follow-up ✓).
2. **Function → sharing.**
   - Shared at the token level: everywhere, trivially.
   - Shared at the processed level: small but real (H-031 0.14 vs 0.05) and in protected designs (H-025, H-029).
3. **Simple → composite.**
   - Separate stages exist: selection before computation (H-064); a position code acting by operand position (H-070).
   - **Whether the stages compose as variables is unknown.** The bag-of-heuristics alternative has not been excluded.
4. **Interaction.** In frozen models it is acquisition plus recency and thresholds. Reorganisation is unobserved, and persistence is impossible without weight change.

---

## 5. Major uninvestigated questions and theoretical possibilities

1. **What does training add to information, step by step?**
   - Over Pythia checkpoints (step 0 → final), track three things for the same variables:
     - decodability (expected flat, since it is high at init);
     - abstraction / CCGP;
     - causal use.
   - Developmental interpretability predicts *stagewise* changes (Hoogland et al., LLC ✓).
   - **We have never measured format and use over training**, only similarity (H-019).
2. **Do separately found variables compose?**
   - Example: "the second of the two larger numbers", or applying a size criterion inside a position rule.
   - **Possibility:** composition happens only in the text stream (chain of thought), never latently. That would fit the two-hop curse and our "text beats latent" results.
3. **Is cross-model correspondence a property of variables or of readouts?**
   - Identify variables by DAS in each model separately and compare causal signatures.
   - If the signatures match but no map aligns the subspaces, that is degeneracy (F6), a finding the current map method cannot see.
4. **Objective vs world.**
   - Train organisms on the same world with different objectives (next-token prediction, answer-only, contrastive).
   - Does the organised part follow the world or the objective? This is the cleanest test of F1 vs F3.
5. **What persists after integration?** Unification, preservation or reorganisation, measured by merging and distillation (E5).
6. **Format conflicts.** When two models encode the same variable in different formats (e.g. position vs magnitude criterion), does merging pick one, average them into something useless, or produce a third format?
7. **Structure/content factorisation.** Theoretical source: the Tolman-Eichenbaum machine (Whittington et al., Cell 2020 ✓): structural codes are factorised from sensory content and reused across environments.
   - Prediction for LMs: a rule's structural code (which operand to select) is separable from operand content, and reusable with new content.
   - H-064 and H-070 hint at it; nothing tests it directly.
8. **When does a model use its internal variable vs re-reading text?** H-017 (late lookup) suggests models often re-read. This bears directly on whether "representations" are the right unit at all.

---

## 6. What deserves paper-level work, and what stays exploratory

### P1: Untrained networks as the floor for cross-model representation transfer (methods)
- **Claim:** map-based cross-model transfer is largely reproduced by untrained donors wherever the contrast is token-visible. Credible claims need:
  - multi-seed random-init donor floors;
  - selection-matched reading (D-048);
  - the token-visible vs processed position split (H-085).
- **Have:** D-047/D-048 audits on 7 claims; ORG-5 in 4 worlds; H-084.
- **Need:**
  1. the H-085 result (running);
  2. a **token one-hot "donor"** as an even cheaper floor (§7);
  3. the audit applied to one external published method, e.g. affine stitching that transfers features, probes and steering vectors between LMs (Chen et al., NeurIPS 2025 ✓), and the Plato's Key setup (H-001);
  4. a clean package and release.
- **Why paper-level:** it is general, cheap to reproduce, and useful to anyone transferring SAEs, probes or steering vectors across models. It holds whichever way H-085 comes out.
- **Readiness:** highest. About 1–2 weeks of local work.

### P2: A criterion variable in in-context rule application (RQ1 cluster)
- **Claim:** the stated max/min rule produces a late variable that acts as a size criterion. It is not reducible to an injected size concept (H-081), it acts across domains (H-071), and it is separable from a position criterion (H-073).
- **Have:** confirmed in 2 held-out families on independently written stimuli, all within-model.
- **Need:**
  1. **DAS-style interchange identification** of the variable, which addresses the "steering ≠ use" objection;
  2. a second implementation in a standard library (nnsight or pyvene) by fresh code;
  3. a resolution of H-051 (textual edit) vs H-060 (computation);
  4. a composition test (E4).

  The paper is much stronger if the variable composes, and still worth writing if it doesn't (as a bounded "criterion, not component" result).
- **Readiness:** medium. About 3–4 weeks.

### P3: Learned organisation versus available information, over training and across objectives
- **Claim to test:** decodability is present at init; abstraction and causal use arise in stages; and the organised part converges across families more (F1) or less (F3/F6) than the raw information.
- **Have:** H-019 (similarity over training); organisms; the random-init tooling.
- **Need:** everything else. E3 and E6 below are its core.
- **Readiness:** low, but it is the line closest to your theory. I would put the most *new* effort here once P1 is out.

### Exploratory only (low effort, report as observations)
- **Vision ↔ LM (H-027, H-035, H-063).** Real but modest, and intermediate on the floor. Not paper-level without a new idea.
- **Affect geometry (H-021).** Solid but close to published lexicon work.
- **Form/language bands (H-041, H-042, H-045, H-062, H-065).** Overlaps a crowded literature (e.g. Wendler et al. 2024 (mem)).
- **Conflict and resistance (H-036, H-054).** Keep as the in-context baseline for E5.
- **Communication (H-044).** One cheap test, then close.

---

## 7. Experiments and methods that separate the explanations

Ordered by how much each discriminates per unit of compute.

**E1: H-085 (running).** Token-visible vs processed positions under random-init donors. Separates F2-only from F2 + a processed shared component.

**E2: Token one-hot donor (new, cheap).** Use as "donor" a network-free feature vector: the one-hot tokens at each position plus a position code, mapped by the same ridge.
- If it matches random-init donors, the floor is token identity, full stop.
- If it falls below them, untrained networks add something beyond identity: mixing, positional structure.
- This makes "information" an explicit, minimal baseline. About 1 hour of CPU per claim.

**E3: Format over training (Pythia 160M/410M, ~8 checkpoints including step 0).** For 3 variables (the size criterion, an operator identity, a relation kind), measure at each checkpoint:
- decodability;
- CCGP and parallelism (Bernardi ✓);
- interchange-intervention accuracy.

**Predictions:**

| framework | decodability | abstraction and causal use |
|---|---|---|
| "information cheap, organisation learned" | near-flat | rise, in stages |
| F5 | near-flat | causal use rises without abstraction |

Kill for my thesis: decodability rises in step with the others.

**E4: Composition.**
- Take the size and position codes, separately identified (H-073).
- On items whose correct answer requires both, compare three things:
  - patching both;
  - each alone;
  - the additive prediction.
- Run an in-context two-hop variant too: rule A defines X, rule B uses X.
- **Readings:** composition beyond additive bias supports F4; additive or none supports F5.
- Pre-register equivalence margins for the null.

**E5: Integration by merging and distillation (organisms).**
- Train A on world W with rule set R1 and B on W with R2. Seed-matched variants give permutation-aligned merges.
- Build four integrations:
  - weight average after alignment;
  - distil A into B on neutral inputs;
  - distil on R1 inputs;
  - continue training B on A's outputs.
- **Measure:**
  - unique capability retained (R1 for A, R2 for B);
  - held-out compositions R1∘R2;
  - which model's internal format survives, using causal signatures from E3.
- Add a **deliberately incompatible pair**: B with a contradicting rule on the same items.

| reading | pattern |
|---|---|
| unification | one format dominates and the incompatible pair collapses toward it |
| preservation | both formats remain, separable |
| reorganisation | a new format appears that neither had, with composition gains |

This is the first experiment in the programme that can test your view directly. It fits on CPU: the organisms train in minutes.

**E6: Objective vs world (organisms).** Same world, three training objectives (next-token, answer-only, contrastive). Compare causal signatures of the same variable across objectives vs across seeds. Separates F1 from F3.

**E7: Map-free correspondence (LLMs).**
- Find the size-criterion variable by DAS separately in Qwen, SmolLM, OLMo and Gemma.
- Compare the variables by their **response profile** on a fixed battery: numbers, animals, ties, neutral rule, position rule.
- Then, and only then, check whether a map aligns the subspaces.
- **Readings:**
  - matching profiles with an aligned map: F1;
  - matching profiles without alignment: F6;
  - different profiles: no shared variable.

### Method changes from now on
- **Every cross-model number carries three floors:** multi-seed untrained donors, the token one-hot donor (E2) and the usual sham/noise/random-direction set. The selection is matched to the claim (D-048).
- **Report token-visible and processed positions separately** in every patching result.
- **Interchange interventions before additive steering** whenever "the model uses X" is claimed. Additive steering can activate dormant paths (Makelov et al. 2024, from yesterday's review).
- **Equivalence tests (TOST) for every "does nothing"**, with margins fixed in advance.
- **Count lines of evidence, not hypotheses.** The REPORT board gets a "line" column.
- **A second implementation** (fresh code, standard library) before any external write-up.
- **Freeze generator specs** for independent stimulus writing, as done for RQ1 (D-044), for any claim heading to a paper.

---

## 8. Practical applications: what is emerging and what evidence they need

| candidate | status | evidence needed |
|---|---|---|
| **Audit protocol for cross-model transfer tools** (SAE, probe and steering-vector transfer; model stitching) | most promising; follows directly from P1 | show on one published transfer method that untrained donors recover a large share of its reported effect, or that they don't (also useful) |
| **"Send text, not latents" for discrete content between models** | supported within our setup (H-005, H-010, H-022 vs H-023) | larger models; graded content (H-044); one realistic multi-agent task |
| **Criterion codes as steering handles** | weak | must beat a prompt instruction on some measurable axis (robustness, cost); no evidence now |
| **Merging guidance** (what survives a merge) | speculative until E5 | E5 results, then a check on small real LMs |

**My honest position:** the project is a *methods-and-mechanism* programme. Presenting any of this as an application now would overstate it.

---

## 9. Where I disagree with the proposal you pasted

I agree with its main shift, from "do models share" to "how representations become functional computations", and with its six-level evidence hierarchy as a reporting scheme. I disagree on these points:

1. **"Priority 1: complete the remaining high-risk audits."** That is done (D-047/D-048); only H-085 is pending. The priority now is to *use* what the audits taught.
2. **The evidence hierarchy lacks its most important column: the floor at each level.** Every level from geometry to capability transfer has an untrained-network value, and our main lesson is that this value is often high. A hierarchy without floors would have kept H-038 and H-024 confirmed.
3. **"Representation and organisation" as the primary direction is too broad to fail.** I'd make the primary question the sharper "information vs learned format" (P3), which can come out negative.
4. **The controlled world benchmark:** yes, but built so that correspondence is measured **map-free**, with untrained baselines. And in organisms trained from scratch, where the world is known, not only in pretrained LMs.
5. **"Stop organism transfer":** I agree for map-transfer claims. But organisms are the *only* place where formation, objective effects and weight-level integration can be studied with control. They should become more central.
6. **Interaction outcomes (acquisition, composition, reorganisation, persistent development).** Good categories. But with frozen models only the first is reachable. The others need weight change, so E5 is the minimum.
7. **I can't check some of its citations** (cross-family behavioural axes, arXiv 2605.09875; Riedl 2026). I have not used them as evidence. Others I checked exist and say roughly what it says: Kniazev & Fijalkow 2026 ✓; cross-model circuit discovery ✓.

---

## 10. What I'll do, in order

1. **Finish H-085** (running) and score it once. Then E2 (token one-hot donor) on the same claims. Both feed P1.
2. **P1 package:** apply the audit to one external transfer method (affine stitching between same-family LMs) and to H-001; write up.
3. **E3 pilot:** Pythia-160M, 4 checkpoints, one variable (operator identity), to check the measurements are sensitive before scaling.
4. **E5 pilot:** two organisms, one merge and one distillation, one incompatible pair. Pre-registered.
5. **P2:** DAS identification and the composition test (E4), then a second implementation.
6. **Paused:** new vision, affect, form/language, conflict and communication experiments, except H-044's single test if a slot frees up.

**Compute:** all of this fits on the container plus your Mac. Nothing here needs cloud GPUs. If E3 is extended to OLMo checkpoints at 1B, I would ask first.

---

## Literature used

**Checked online ✓:**
- Zhong & Andreas, *Algorithmic capabilities of random transformers*, NeurIPS 2024 (arXiv 2410.04368).
- Csiszárik et al., *Similarity and matching of neural network representations*, NeurIPS 2021.
- Gröger et al., *Revisiting the Platonic Representation Hypothesis: an Aristotelian view*, 2026 (arXiv 2602.14486; PMLR v306).
- Huh et al., *The Platonic Representation Hypothesis*, 2024 (arXiv 2405.07987).
- Chen et al., *Transferring (linear) features across language models with model stitching*, NeurIPS 2025 (arXiv 2506.06609).
- Thasarathan, Kowal, Fel & Derpanis, *Cross-model circuit discovery*, 2026 (arXiv 2612.06811).
- Kniazev & Fijalkow, *Transformers linearly represent highly structured world models*, 2026 (arXiv 2605.18847).
- Lampinen, Chan & Hermann, *Learned feature representations are biased by complexity, learning order, position…*, TMLR 2024 (arXiv 2405.05847), and the 2026 follow-up on variance as a proxy.
- Bernardi et al., *The geometry of abstraction in the hippocampus and prefrontal cortex*, Cell 2020.
- Nikankin et al., *Arithmetic without algorithms: language models solve math with a bag of heuristics*, ICLR 2025 (arXiv 2410.21272).
- Hoogland et al., developmental interpretability / LLC, stagewise development of transformers.
- Whittington et al., *The Tolman-Eichenbaum machine*, Cell 2020.
- Balesni, Korbak & Evans, *The two-hop curse*.
- *Write facts the way models read them: lifting the two-hop curse*, 2026 (arXiv 2611.01519).

**From memory (mem):**
- Hewitt & Liang 2019 (control tasks);
- Pimentel et al. 2020 (information-theoretic probing);
- Bansal et al. 2021 (revisiting stitching);
- Geiger et al. (causal abstraction, DAS);
- Prinz, Bucher & Marder 2004 (degeneracy);
- Ainsworth et al. 2023 (Git Re-Basin);
- Wortsman et al. 2022 (model soups);
- Stanton et al. 2021 (does distillation really work?);
- Wendler et al. 2024 (latent language);
- Makelov et al. 2024 (interpretability illusions).

**From your pasted note, unchecked (note):**
- Li, Cao & Cheung, NeurIPS 2024;
- Mueller et al., MIB, ICML 2025;
- Ramesh & Li, ICML 2025;
- Riedl, ICLR 2026;
- arXiv 2605.09875.
