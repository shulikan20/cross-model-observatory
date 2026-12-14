# Updated research picture and proposed trajectory (after Phase 2's last results)

*2026-12-14, evening. This combines the Phase 2 results (FINDINGS; overview in `docs/phase2_overview.md`) with the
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

---

## 1. What appears to be shared

| what | level | generality | main evidence | caveat |
|---|---|---|---|---|
| A late "rule code" that is the same for synonymous wordings of an operation | F (within model) | **7 models, 4 families** | H-057 | Could partly be an output-space code (Todd et al.); H-060 argues against a pure output-space code. |
| That code is mappable between families | F | cross-family | H-038 (0.86 vs random 0.13) | Maps were fitted on paired data. Unpaired recovery (Schnaus et al.) is untested, so the map may carry task information into the alignment. |
| Answer states at the answer position | F | cross-family | H-025 (ratio 1.01 with same-format maps) | Same-format maps only. |
| Retrieved content independent of the form and language it came in | F | 3 families | H-041, H-062 first half | At the answer position only, in the last 2–4 layers. |
| A final surface-copy step from context | F | 3/3 eligible models, 3 families | H-065 | Behavioural signature; no head-level identification. |
| Coarse organisation of relation kinds and object classes, vision ↔ language | G, plus F for relation kinds | 2 image-only encoders × 4 LMs | H-027, H-033, H-035 | Small, one-to-one paired sets: the regime that Koepke et al. show inflates alignment. **Needs recalibration.** |
| Early-training geometric convergence (after an early dip) | G | Pythia + OLMo (replicated) | H-019 | Functional convergence over training is unmeasured. |
| Selection by attention, then computation by MLPs | F + C | **Qwen (3 sizes) and OLMo-1B**; not SmolLM | H-064, H-067 (SC-2), H-068 (SC-3) | Two rules. Necessity shown only in Qwen. |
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

**Reading (hypothesis):** at this scale, models converge on *what* is computed far more than on *how*. This matches
Maheswaranathan et al. (shared topology, different geometry), Chughtai et al. (the circuit family is shared, but the
circuit learned in each run is arbitrary) and Zhong et al. (different algorithms for the same task). The cleanest example
we have is SC-2: the same two transfers (which rule; which result) exist in SmolLM and Qwen, carried by different
components.

## 3. How shared components are processed differently

- **Same code, different reach.**
  - The rule code from a made-up symbol switches the plain-language operation in some models and not others (H-046: held-out models 1/4; add/multiply 7/7; ±5 never).
  - Where it does, its necessity differs by family (H-049).
  - So a shared *representation* is connected to different downstream uses. That is the user's question A, here observed but not yet mapped systematically.
- **Same content, different reading positions.**
  - Receivers read attributes from the attribute words' positions (COM-1), and answers from the answer position (H-025, LS-1).
  - Whether a transplant "works" depends on writing where the receiver reads, not only on whether the content corresponds.
  - This also explains why our latent-communication results (text wins) point the opposite way to Ramesh & Li (activations win). That is a hypothesis, untested.
- **Same function, redundant vs localised implementation.**
  - SC-3: a single attention band is sufficient everywhere (SC-1) but necessary only in some cells.
  - Sufficiency-only evidence would have over-localised the selection stage (the Makelov et al. concern).

## 4. How representations change, through learning and through interaction

- **Learning (G only so far).**
  - Cross-model similarity falls early in training and then rises steeply (H-019, early dip).
  - Whether *functional* correspondence (transfer, causal profiles) follows the same curve is the open half of plan item 11.
- **Interaction inside a forward pass (F).**
  - A conflicting state replaces the recipient's past a threshold; there is no active opposition (H-036).
  - The later of two contradictory statements wins in 7/7 models (Dyn-1).
  - Neither leaves a persistent trace: injected codes do not carry to the next question (A-persist). Only text examples persist.
- **Reorganisation:** no evidence either way. With frozen models it cannot be shown in principle, because persistence needs weight change (literature D2, D3).

## 5. What evidence would show genuine integration or reorganisation

Pre-stated outcome definitions (from `docs/literature_next_phase.md` D3), measured after the interaction channel is removed:

| outcome | criteria |
|---|---|
| **Replacement** | One source's solo capability or representation is lost. |
| **Coexistence** | Persistence + preservation of both sources; no new relation. |
| **Reorganisation** | Persistence + preservation + a composed relation neither had, carried by a component that is (a) outside the span of both systems' pre-interaction states on held-out stimuli, and (b) causally necessary for the composed inference but not for either original rule. |
| **Integration with emergence** | Reorganisation + transfer to new situations, *and* beating a model trained on the union of both systems' raw data (the "simple combination" baseline). |

Performance gains alone, or agreement between systems, count for none of these.

---

## 6. Proposed trajectory (ranked)

The ranking applies the user's constraints:
- methodological ambiguity before scale;
- tests that separate explanations;
- no assumption that the five-stage model or the Platonic Representation Hypothesis is true;
- a small number of experiments.

| # | experiment | strongest hypothesis tested (with its rival) | design core | key controls | models | why this rank |
|---|---|---|---|---|---|---|
| 1 | **Calibrate the similarity claims** | H-027/H-033 alignment is real at the coarse level (rival: inflated by small paired sets) | k-sweep; non-bijective sets; same-modality and same-family ceilings; report as a fraction of the ceiling | random-init floors; concept frequency | existing cache (4 LMs, 3 vision) | Could weaken current claims. Hours of CPU. Everything geometric builds on it. |
| 2 | **Shared vs specific decomposition with reliability** | Model-specific structure is reliable and predicts that model's own behaviour (rival: it is noise or architecture artefact) | INT/SRM-style fit per layer band; split-half reliability of residuals; residual → own-behaviour prediction on held-out items; IS-RSA across 8–10 models | random-init models (reliable but meaningless structure); equal-rank fits; permutation tests | cache plus Pythia and OLMo seeds where available | The central question, answered with methods built for it. Cheap. |
| 3 | **Causal-profile atlas** | Models agree on *what* but not *how*: causal profiles cluster by family or run, not by geometry (rival: geometry predicts causal profile) | For 7 models × ~4 rules: band × component sufficiency (SC-2 style) **and** necessity (SC-3 style); profile similarity vs CKA/RSA vs behavioural similarity | sham / mean / noise; within-span patching (Makelov); relative-depth binning; behavioural gates | Qwen 0.5/1.5/3B, SmolLM-1.7B, OLMo-1B (+ OLMo-2 if hooks allow) | Follows directly from today's SC-2/SC-3 and asks the "same function, different implementation" question cleanly. Reuses built code. |
| 4 | **What the rule code encodes (factorial)** | The code carries the *interpreted operation* (rivals: output space, wording, procedure) | H-057 code-switch on contrasts: synonyms; max vs a+b−min (procedure); "not smaller" (concept); "larger" vs "smaller" (wording overlap, different function); systematic misreadings (interpretation). Plus CCGP and intermediate-value probes | competence gate per item; output-space-matched pairs; length matching; several layers | Qwen-1.5B/3B, SmolLM-1.7B, OLMo-1B | Resolves the main ambiguity of our strongest cross-family result. |
| 5 | **Where receivers read: the channel reconciliation** | Latent channels match or beat text when written where the receiver reads (rival: text is intrinsically better for discrete content) | COM-1 crossed with: position (noun / attribute words / answer); combination (replace / add); pairing (self / same family / cross-family); content type | budget matching; accuracy not agreement; wrong-content and noise controls | 3 families | Turns today's COM-1 null into a test that separates the explanations, and engages directly with Ramesh & Li. Cheap. |
| 6 | **Geometry vs function over training, across seeds** | Functional correspondence lags geometric convergence (rival: they rise together) | PolyPythia seeds × ~10 checkpoints at 160M: cross-seed RSA; cross-seed subject swap and rule-code swap; per-seed causal profile (from 3) | per-checkpoint competence; adjacent-checkpoint ceiling; random-init floor | PolyPythias 160M (410M if time) | Fills the open half of item 11 with independent runs. Medium CPU cost. |
| 7 | **Reorganisation through interaction** | Integration regime decides replacement vs coexistence vs reorganisation (§5 definitions) | Two small models, two synthetic worlds with a bridge; distillation / merge / trained activation channel / union-trained baseline; focused vs interleaved | union baseline; random partner; seeds; text-only composition control | Pythia-70M/160M or SmolLM2-135M, LoRA | Closest to the user's theory, but it needs training and a design review first. It may need GPU budget, which is on the ask-list; nothing is requested yet. |

**Deliberately not in this list:**
- scaling to 7–8B models;
- new vision-language role tests until the LM readout is shown to be steerable (VR-1b's diagnosed failure);
- crosscoder or universal-SAE training. It is valuable (C3 in the literature document), but its artefacts (Minder et al.) mean it should follow 2 and 3, which will show where shared and specific components are worth looking for.

**What would change this ranking:**
- If 1 finds the vision–language alignment is mostly artefact, the cross-modal line drops and 2 becomes the main geometric line.
- If 3 finds that causal profiles *do* follow geometry, the "same what, different how" reading is wrong, and the decomposition work (2) gains weight over the causal-profile work.
- If 5 finds latent channels win when well placed, the integration work (7) can use latent channels; otherwise it uses text and weights.
