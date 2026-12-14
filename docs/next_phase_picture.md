# Updated research picture and proposed trajectory (after Phase 2's last results)

*2026-12-14, evening; revised the same evening after the user's adjustments (D-041). The revision makes the headline provisional, reorders the trajectory and rewrites the reorganisation criteria (§5).*

*Original note: 2026-12-14, evening. This combines the Phase 2 results (FINDINGS; overview in `docs/phase2_overview.md`) with the
literature investigation (`docs/literature_next_phase.md`). Each statement is labelled with its evidence level:*

| label | meaning |
|---|---|
| **G** | Geometric correspondence. |
| **D** | Decodable. |
| **F** | Functional transfer. |
| **C** | Causal necessity or equivalence. |

*Generality is marked as cross-family / within-family / one model. Everything below is at ≤ 3B parameters, and no result
has been independently replicated except H-001 and H-019.*

The three results that arrived today change the picture noticeably:

| run | result |
|---|---|
| **SC-2** (H-067, alive; not supported as stated) | Selection before computation holds in Qwen (4/5 cells) and OLMo (1/1). In SmolLM-1.7B, attention already carries the *result* and the MLP the rule: the roles are swapped. |
| **SC-3** (H-068, alive) | In Qwen, the ~80% MLP band is *necessary* (3/3). Attention is necessary as a whole, but not localised to one band (2/3). In one cell the read-in is redundant across bands. |
| **COM-1** | A single transplanted state at a word the receiver does not consult carries nothing, even the receiver's own state. Text and structured records carry everything. |

### Exact counts behind the SC-2 and SC-3 statements (carry these wherever they are cited)
- **SC-2 (H-067):**
  - Eligibility: 8 eligible cells from 7 models × 2 rules. Ineligible: Pythia-1.4B, SmolLM-360M, Qwen-0.5B maxmin, OLMo maxmin.
  - Ordering: 5/8 ordered by the pre-registered text, which falls short of the threshold. The scorer's reading gives 6/8, because the scorer counts SmolLM-1.7B maxmin, which has no result band, as ordered. The written text is binding, and the discrepancy is flagged in FINDINGS.
  - Families: 3 families eligible (Qwen, OLMo, SmolLM). Ordered cells come from 2 of them (Qwen 4/5, OLMo 1/1, SmolLM 0/2 strictly). OLMo contributes one cell.
- **SC-3 (H-068):**
  - Scope: Qwen only (0.5B, 1.5B), 3 eligible cells.
  - P1 (attention band b4 necessary) 2/3, not met. P2 (MLP band b6 necessary) 3/3. P3 3/3.
  - Run after **two post-look design amendments**: both wordings plus a no-rule condition, and defaults defined by the ablation sources. It is therefore investigative, not confirmatory.
- All results are at ≤ 3B parameters with 2 rules.

---

## 1. What appears to be shared

| what | level | generality | main evidence | caveat |
|---|---|---|---|---|
| A late "rule code" that is the same for synonymous wordings of an operation | F (within model) | **7 models, 4 families** | H-057 | Could partly be an output-space code (Todd et al.); H-060 argues against a pure output-space code. |
| That code is mappable between families | F | cross-family | H-038 (0.86 vs random 0.13) | Maps were fitted on paired data. Unpaired recovery (Schnaus et al.) is untested, so the map may carry task information into the alignment. |
| Answer states at the answer position | F | cross-family | H-025 (ratio 1.01 with same-format maps) | Same-format maps only. |
| Retrieved content independent of the form and language it came in | F | 3 families | H-041, H-062 first half | At the answer position only, in the last 2–4 layers. |
| A final surface-copy step from context | F | 3/3 eligible models, 3 families | H-065 | Behavioural signature; no head-level identification. |
| Coarse organisation of relation kinds and object classes, vision ↔ language | G, plus F for relation kinds | 2 image-only encoders × 4 LMs | H-027, H-033, H-035 | Small, one-to-one paired sets: the regime that Koepke et al. show inflates alignment; Gröger et al. show uncalibrated metrics are also confounded by scale. **Needs recalibration (§6 item 1).** |
| Early-training geometric convergence (after an early dip) | G | Pythia + OLMo (replicated) | H-019 | Functional convergence over training is unmeasured. |
| Selection by attention, then computation by MLPs | F + C | Qwen (3 sizes; 4/5 cells) and OLMo-1B (1 cell); not SmolLM-1.7B (0/2) | H-064, H-067 (SC-2: 5/8 strict, 6/8 scorer), H-068 (SC-3: Qwen only, amended) | Two rules; necessity shown only in Qwen; not supported as pre-registered. |
| Errors and affect geometry: models resemble each other more than they resemble human ratings | G / behaviour | all trained models | Phase 1; H-021 | Shared errors may reflect shared training data. |

**Reading (hypothesis):** what is shared is mostly *what is represented about the task at the decision point*: which
operation, which answer content. What is shared least is *how* it gets there (next section).

## 2. What appears to be system-specific

| what | level | evidence |
|---|---|---|
| **Which component does which step** | C/F | SmolLM-1.7B: attention carries the result and the MLP carries the rule, in the same band (SC-2). Qwen-3B spreads the rule read-in (H-053). The rule read-in is redundant across bands in Qwen-1.5B opswap (SC-3). |
| Whether a code is *privileged* or one of many working directions | C | Only in Qwen is the code itself special for plain-language contrasts. In OLMo and SmolLM any overlapping direction works (H-049). |
| How formulas are coded (term order) | F | Qwen only (H-051). |
| Which wordings a model can follow at all | behaviour | OLMo never follows the negated wording (H-060). Pythia and SmolLM-360M fail the SC-2 gates. Ineligibility is itself a model-specific fact. |
| Susceptibility to the wrong rule (capture) and to hearsay | behaviour | H-061 (strong only in Qwen-1.5B max/min); H-055 (only SmolLM-1.7B discounts hearsay). |
| Whether an internal "which rule" readout tracks behaviour | D vs behaviour | 5/7 models yes; Pythia-1.4B and SmolLM-360M no (H-054). |
| The model-specific *remainder* of representations | G | H-003: it predicts the model's own errors worse than the shared part. **Its reliability has never been tested.** Per Finn et al. and Feilong et al., an idiosyncratic component can be reliable and meaningful even when one test finds it unhelpful. |

**Reading (provisional hypothesis, D-041):** in the cells we could test, related functions are implemented through *different component/depth arrangements* in different models. This is **not** established as a general principle ("models converge on *what* more than *how*"). The evidence is:
- SC-2: 5/8 cells strictly, 2 of 3 eligible families;
- SC-3: Qwen only, after post-look amendments;
- 2 rules, ≤ 3B.

Two more things are missing:
- We have not yet shown that the *high-level function* is equivalent across the models compared (§6 item 3). Until then, "different implementation of the same function" and "different function with similar behaviour" are both open.
- Rival readings are alive: the differences could follow from tokenisation or competence differences, or from where a rule is easiest to read for a given wording.

The reading is compatible with
Maheswaranathan et al. (shared topology, different geometry), Chughtai et al. (the circuit family is shared, but the
circuit learned in each run is arbitrary) and Zhong et al. (different algorithms for the same task). The clearest
example we have is SC-2: the same two transfers (which rule; which result) exist in SmolLM-1.7B and Qwen, carried by
different components. Two caveats apply: SmolLM-1.7B is a single model, and it has only 2 eligible cells.

## 3. How shared components are processed differently

- **Same code, different reach.**
  - The rule code from a made-up symbol switches the plain-language operation in some models and not others (H-046: held-out models 1/4; add/multiply 7/7; ±5 never).
  - Where it does, its necessity differs by family (H-049).
  - So a shared *representation* is connected to different downstream uses. That is the user's question A, here observed but not yet mapped systematically.
- **Same content, different reading positions.**
  - Receivers read attributes from the attribute words' positions (COM-1), and answers from the answer position (H-025, LS-1).
  - Whether a transplant "works" depends on writing where the receiver reads, not only on whether the content corresponds.
  - This may explain why our latent-communication results (text wins) point the opposite way to Ramesh & Li (activations win). That is a hypothesis, untested.
  - Ramesh & Li replace the receiver's *last-token* activation at an intermediate layer. COM-1 transplanted at the *noun* position, so it is not a replication of their design, and COM-1's null says nothing yet about their claim (D-041 point 6).
- **Same function, redundant vs localised implementation.**
  - SC-3: a single attention band is sufficient everywhere (SC-1) but necessary only in some cells.
  - Sufficiency-only evidence would have over-localised the selection stage (the Makelov et al. concern).
  - Necessity has been measured only in Qwen. SmolLM's role swap is sufficiency-only evidence.

## 4. How representations change, through learning and through interaction

- **Learning (G only so far).**
  - Cross-model similarity falls early in training and then rises steeply (H-019, early dip).
  - Whether *functional* correspondence (transfer, causal profiles) follows the same curve is the open half of plan item 11.
- **Interaction inside a forward pass (F).**
  - A conflicting state replaces the recipient's past a threshold; there is no active opposition (H-036).
  - The later of two contradictory statements wins in 7/7 models (Dyn-1).
  - Neither leaves a persistent trace: injected codes do not carry to the next question (A-persist). Only text examples persist.
- **Reorganisation:** no evidence either way.
  - With frozen weights and no carried state, effects cannot persist past the forward pass.
  - Persistence could come from three sources, which must be kept distinct (§5):
    - parameter change (training, merging);
    - external memory (text, records in context);
    - retained state (KV cache or recurrent state carried between turns).

## 5. What evidence would show genuine integration or reorganisation (revised, D-041)

Pre-stated outcome definitions, measured after the interaction channel is removed. They replace the earlier version, which made an out-of-span component necessary for any reorganisation.

**Three kinds of novelty, each reported separately.** No one kind implies another.

| novelty | criterion | example measurement |
|---|---|---|
| **Functional** | The system solves held-out items that need the composed relation, which neither source solved alone or through simple combination (union-data or text-concatenation baseline). | Held-out accuracy vs the baselines, with competence gates. |
| **Representational** | Post-interaction states change in a structured, reliable way that predicts the new behaviour. Moving outside both systems' pre-interaction span is **one sufficient sign, not a necessary one**: a re-weighting or re-routing within the span also counts if it is reliable and behaviourally relevant. | Split-half-reliable change in the code, subspace or routing. Within-span vs out-of-span components reported separately. Rotation and scale controls. |
| **Causal** | A component is necessary (and ideally sufficient) for the composed inference but not for either original rule. | Necessity and sufficiency with sham, mean, noise and random-direction controls. |

**Where persistence lives.** This is reported for every outcome, and the three are never pooled:
- **parameter change**: weights were trained or merged;
- **external memory**: the information is in text or records that are present at test time;
- **retained state**: a KV cache or recurrent state carried over, with no weight change.

Only the first is "reorganisation of the system" in the strong sense. The other two are reorganisation of the system *plus its memory*.

| outcome | criteria |
|---|---|
| **Replacement** | One source's solo capability or representation is lost. |
| **Coexistence** | Persistence + preservation of both sources; no novelty of any kind. |
| **Reorganisation** (graded) | Persistence + preservation + at least one kind of novelty. Reported as which kinds (functional / representational / causal) and where persistence lives. |
| **Integration with emergence** | Functional novelty + transfer to new situations + beating the simple-combination baseline, *and* representational or causal novelty. |

Performance gains alone, or agreement between systems, count for none of these.

---

## 6. Proposed trajectory (revised ranking, D-041)

Order of work:
1. methodological ambiguities first;
2. tests that separate explanations;
3. no assumption that the five-stage model or the Platonic Representation Hypothesis is true;
4. few experiments;
5. no large-scale training, crosscoder/USAE or 7–8B scaling for now.

| # | experiment | question (with its rival) | design core | key controls | models | why here |
|---|---|---|---|---|---|---|
| 1 | **Geometry recalibration** | Which vision–language and cross-model alignment claims (H-027, H-028, H-033, H-056/G5) survive calibration? (rival: inflated by small paired sets, scale or the metric) | Permutation null-calibration (Gröger et al.: calibrated score + right-tail p, permutations consistent across layers); k-sweep for mKNN; non-bijective correspondences (many images per concept, concept-level vs instance-level); same-modality ceilings (LM↔LM, vision↔vision) to express cross-modal scores as a fraction of the ceiling | random-init floors; frequency; existing pre-registered metric reported unchanged next to the calibrated one | existing caches | Could weaken current claims; cache-only; everything geometric depends on it. |
| 2 | **Rule-content factorial** | What do the H-057/H-060 codes track: mathematical function, procedure, interpretation, wording or output space? | Following Todd et al. (function vectors): extract the code from contexts, transplant into zero-shot contexts; contrasts that dissociate the factors — synonyms (same function, different wording); max vs a+b−min (same function, different procedure); "not smaller" (concept via negation); larger vs smaller (overlapping wording, different function); systematic misreadings (interpretation); output-space-matched pairs (same answer set, different function) | per-item competence gate; length-matched; several layers; random / mean / sham; FV-style causal indirect effect | Qwen-1.5B/3B, SmolLM-1.7B, OLMo-1B | Resolves the main ambiguity of our strongest cross-family result and defines "same function" for item 3. |
| 3 | **Competence-controlled causal comparison of matched functions** | Do models that compute the *same* function (shown by 2 and behaviour) assign it to different components? (rival: apparent implementation differences are differences of function or competence) | Only functions/models passing equivalence checks (same input–output map on held-out items, same factor profile in 2). Band × component **sufficiency and necessity** (SC-2 + SC-3 designs) on the same items | competence gates per model; sham/mean/noise; within-span patching (Makelov); relative-depth binning | as in 2 | The "same function, different implementation" claim stands or falls here. |
| 4 | **Shared/specific decomposition — pilot** | Are model-specific residuals reliable *and* behaviourally relevant on held-out items? (rival: reliable but meaningless, e.g. architecture or tokeniser artefact) | Shared-space fit (SRM/GCPA) per band on one stimulus family; split-half and cross-paraphrase reliability; residual → own-behaviour prediction on held-out items vs shared part | random-init models (reliable but meaningless baseline); equal-rank fits; permutation tests | 3–4 LMs from cache | Pilot only; scale only if residuals are both reliable and relevant. |
| 5 | **COM-1 revisited vs Ramesh & Li** | Do latent channels carry content when written where and how the receiver reads? (rival: text is intrinsically better for discrete content at this scale) | Positions: last token (their design), attribute words, noun (ours); replacement vs addition (with α sweep); self / same-family / cross-family pairs; intermediate layers | budget matching; wrong-content; norm-matched noise; accuracy not agreement | Qwen 0.5/1.5B, SmolLM-1.7B, OLMo-1B | Turns the COM-1 null into a test that separates explanations; cheap. |
| 6 | *Optional:* **supervised error probing** | Is error information (a) encoded, (b) decodable by an external probe, (c) used by the model to monitor/correct itself? (Sun et al. 2025) | Arithmetic/rule tasks with natural errors; probe on hidden states (a/b); probe-gated re-prompt vs random re-prompt, and whether the model's own self-check agrees with the probe (c) | label-shuffled probe; control tasks; held-out problems | 2–3 LMs | Small; separates three claims that are often merged. |
| 7 | **Geometry vs function over training, across seeds** | Does functional correspondence lag geometric convergence? | PolyPythia seeds × checkpoints: cross-seed RSA (calibrated, from 1), rule-code swap, per-seed causal profile (from 3) | per-checkpoint competence; adjacent-checkpoint ceiling; random-init floor | PolyPythias 160M | After 1–3 define the measures. |
| 8 | **Reorganisation through interaction** | Integration regime → replacement / coexistence / graded reorganisation (§5) | Design review first; separates parameter change, external memory and retained state | union baseline; random partner; seeds | small models, LoRA | Needs training; may need GPU (ask-list). Nothing requested. |

**Deliberately not in this list:**
- 7–8B scaling;
- crosscoder or USAE training;
- large-scale training;
- new vision–language role tests until the LM readout is steerable (VR-1b).

**What would change this ranking:**
- If 1 finds the cross-modal alignment does not survive calibration, the cross-modal line drops. If only local-neighbourhood agreement survives (Gröger et al.'s pattern), later geometric work uses neighbourhood measures.
- If 2 finds the code tracks output space or wording rather than function, H-038's cross-family mapping is reinterpreted, and 3 must use a different definition of "same function".
- If 3 finds the same components in models with equivalent functions, the different-implementation reading is withdrawn.
