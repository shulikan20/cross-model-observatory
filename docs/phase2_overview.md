# Phase 2 overview: items, hypotheses, results, plans

*Written 2026-12-14 ~16:00 UTC from the registry (`lab.db` → `runs/dashboard/hypotheses.json`), `docs/plan.yaml`,
`FINDINGS.md` and `DECISIONS.md`. Numbers are quoted from FINDINGS entries. Where this summary and FINDINGS differ,
FINDINGS is the record.*

**Scope warning for everything below.** All language models are 0.5–3B parameters, from 4 families: Qwen2.5,
SmolLM2, OLMo, and Pythia (in some experiments only). All vision models are small: DINOv2-small, supervised
ViT-B/16, CLIP ViT-B/32, plus a random ViT as a floor. Most stimuli are synthetic. "Confirmed on held-out" always
means held-out *items* (and sometimes held-out *models*) within this setup. **Nothing has been independently
replicated except H-001 and H-019.**

---

## 0. How to read the labels

### Mode (how the experiment was set up)

| label | meaning |
|---|---|
| **exploratory** | Looking for patterns. Predictions are written down, but definitions may still change. |
| **investigative** | Follow-up of a pattern. Prediction and kill criterion written before running. Run on validation or explore data. |
| **confirmatory** | Prediction and kill criterion written before running. Tested once on held-out stimuli and/or held-out models. |

### Outcome (what happened)

| label used here | registry status | meaning |
|---|---|---|
| **Confirmed** | `replicated`, `confirmed_heldout` | Prediction met on held-out data (or on an independent replication). |
| **Supported** | `supported` | Prediction met on the data it was pre-registered for, with no held-out test (yet). |
| **Unsupported** | `alive` with failed criteria, or "not confirmed" | Ran properly; the prediction was not met in full, and it was not killed either. |
| **Refuted** | `refuted` | The kill criterion was met, or the effect went the other way. |
| **Inconclusive** | `dropped`, `proposed` (parked) | The test could not answer the question. The cause is diagnosed in each case. |

### Level of evidence (what kind of claim)

| level | what was measured |
|---|---|
| **G = geometric** | Similarity of representations: CKA, RSA, kNN, Procrustes / ridge fit quality. |
| **D = decodable** | A probe can read the information out. This says nothing about use. |
| **F = functional transfer** | A state moved from A (mapped) into B changes B's output in the predicted way. |
| **C = causal necessity** | Removing or swapping a specific component removes the behaviour, while size-matched controls don't. |

### Generality (who it holds for)

- **cross-family**: Qwen + SmolLM + OLMo (sometimes + Pythia).
- **within-family**: Qwen only, or one family.
- **one model**.

---

## 1. Headline summary

### What is confirmed and general (cross-family, held-out)

1. **Rule codes.** In-context rules leave a compact late "rule code" at the question.
   - It is shared across synonymous wordings in 7 models and 4 families (H-057, F/C).
   - It follows the computation even through a negated wording (H-060, 3 eligible models).
   - It can be mapped across families with difference-fitted maps (H-038, F).
2. **Vision ↔ language.** Image-only vision models share structure with LMs, at both the geometric and the functional
   level.
   - Object classes: H-027, G.
   - Relation kinds: H-033, G; H-035, F, in 4 LMs.
   - Image-only vision features also bind *which object is on top* to the object (H-063, D).
   - Whether LMs can *use* that role is being tested now (VR-1b).
3. **Retrieval and form.** Retrieved content is form- and language-independent at the answer position (H-041, F;
   H-062 first half). The last delivery step copies the surface word from context (H-065, F, 3 models).
4. **Training.** Models converge early in training (H-019, G, replicated on Pythia and OLMo).

### What is causal (necessity shown, with size-matched controls)

- The rule-code direction is necessary for in-format rule following (H-048, supported).
- The plain-language extension holds only in Qwen (H-049, unsupported on held-out models).
- A selection stage (attention, about 55% depth) and a computation stage (MLPs, about 80%) are separately repairable,
  in that order (H-064, supported, **Qwen only**). The cross-family test (H-067) is pre-registered.

### What failed or was refuted

- **Narrator idea.** A separate narrator or monitor adds nothing beyond the model's own confidence (H-043 refuted;
  SM-1/SM-2 negative).
- **Adjacency.** "The adjacent rule wins" is not general (H-061 refuted).
- **Nature vs convention.** The idea that conventional kinds are shared less was reversed within one photo set
  (H-056 refuted).
- Several measurement failures were diagnosed (section 3.3).

### The main limitation

- All of this is at ≤ 3B parameters.
- Several causal results are within Qwen only, because other families don't follow the needed rules.

---

## 2. The 30 Phase 2 plan items

The columns give, for each item: objective; mode; hypotheses (outcome); level; generality; result as measured.

### Phase 1 close-out

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 1 | Can a subject's state from one model be rotated into another and used for recall? Controls: self-swap, readout subspace, M1-X "dark" facts | confirmatory | H-001 **replicated**; H-002 unsupported (the "because" is untested); H-003, H-004 **refuted**; H-005, H-008, H-009, H-010, H-011 **supported**; H-006, H-007 **confirmed** | F, C | cross-family (12 pairs) | Transfer is about 0.95 of self-swap. On truly unknown facts, recall rises from 8% to 30% (H-007). Transfer > self is a depth effect (H-008). In-context facts do not ride on the subject token (H-009). A text hint beats a latent state for discrete facts (H-010). |

### A. Shared structure that works (rule transfer)

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 2 | Stitching: map A's mid-computation states into B; does B compute the right answer? | confirmatory | H-029 **confirmed** (within Qwen); H-020 confirmed but overturned by H-029/H-031; H-030 **inconclusive** | F | within-Qwen, then cross-family via #3 | With maps covering arithmetic text, about 0.50 of the full effect within Qwen at mid depth. It fails at late depth with general maps. |
| 3 | Transplant an in-context operator into a different-family model by replacement | confirmatory | H-031 **confirmed**; H-024 **confirmed** | F | cross-family | The operator state crosses families at 0.11 of full effect (60–64% of within-family). Single-token label rules cross at 0.85. |
| 4 | Coverage maps: which layers and positions of A drive B; is "deep donor → shallow recipient" general? | confirmatory | H-012 **supported**; H-013 **confirmed**; H-037 **confirmed** (Qwen); H-038 **confirmed** (cross-family); H-039 **refuted**; H-040 **supported** (fragile); H-046 **confirmed** on items but not on held-out models (1/4); H-047 **confirmed** (order-robust only in Qwen) | G, F | mixed (see hypotheses) | Geometry ranks layer pairs (ρ 0.55–0.62) but never finds the transfer optimum (12/12). The depth offset is functional, not geometric. The late rule code crosses families at 0.86 with difference-fitted maps (random 0.13). |
| 4.6 | A-nec: is the rule-code direction necessary? | exploratory → confirmatory | H-048 **supported**; H-049 **unsupported** (held-out models 2/4) | **C** | in-format: cross-family; plain language: Qwen only | Swapping only that direction removes the rule (E −0.15 to 0.18). Size-matched noise does nothing (0.75–1.2). |
| 4.7 | A-swap / A-edit: does the code carry a computation or the textual edit? | exploratory → confirmatory | H-050 **inconclusive** (dropped: one reciprocal pair); H-051 **confirmed** (Qwen only) | F | **Qwen only** (other families don't follow these formulas) | Codes switch rules whose *wording changed the same way* far more than rules computing the same thing worded differently (8/8 on test items). |
| 4.8 | K-locus: through which component and depth does a rule reach the question? | confirmatory | H-052 **inconclusive** (flawed measure); H-053 **refuted** (4 of 5 models) | **C** | 4/5 models, 3 families; Qwen-3B differs | Attention at the question reads the rule in one window at 50–75% depth. The question's MLPs just after are needed. Qwen-3B spreads the read-in out. |

### G3 / G4. Relations across modalities

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 5 | Do image-only vision encoders and LMs encode relations (above / inside / bigger) in a mutually mappable way? | confirmatory | H-032 **inconclusive** (scenes made pixels = models); H-033 **confirmed** | G | 4 LMs × 2 image-only encoders | Held-out relation kinds placed correctly 84%, against floors of 57–62%; CLIP 92%. Which object is where: chance. |
| 5.5 | Do LMs *use* vision-mapped relation vectors? | confirmatory | H-035 **confirmed** | **F** | 4 LMs, 3 families | Word choice follows the depicted relation kind: 81%, against floors of 51–62%; CLIP 87%. Which object is on top: 0.51 (chance). |

### B. Competition and resistance

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 6 | When foreign states conflict with B's own rule, which wins? (v1) | exploratory | (none; led to H-036) | F | cross-family | Label rules switch completely; operator rules mostly (B keeps about a fifth). |
| 7 | Is failed takeover weak signal, or active push-back? | confirmatory | H-036 **confirmed** | C (dose) | cross-family | No opposition anywhere. B's own conflicting direction at the same size flips B more fully (0.03 vs 0.34 remaining). Strength acts as a step (threshold). |

### C. Integration between models

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 8 | C1: complementary halves through plain channels (text, structured record, summary) | exploratory | H-022 **confirmed** (text channel: content not source) | F | cross-family | Text relay works about as well as reading everything (0.65–1.6). A structured record carries less (0.2–0.76). Senders' summaries lose content. |
| 9 | C2: the same halves through a latent channel, by depth | confirmatory | H-023 **confirmed** (generic maps only); H-025 **confirmed**; H-034 **confirmed** | F | cross-family | With same-format maps the answer state crosses families as well as B's own (ratio 1.01). Shallow states carry a missing word at about 0.37 of text. Nothing from mid depth. |
| 10 | C3: does an injected effect persist after the channel is removed? | exploratory | (A-persist; no registered hypothesis) | F | cross-family | Injected codes stay local (≤ 0.03 on the next question). One written example carries over (0.17–0.89). |

### D, E. Convergence; experience words

Both plan statuses are stale.

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 11 | Over training checkpoints: does functional transfer appear as models become alike? | confirmatory (geometric part) | H-019 **replicated**; H-026 **refuted** | G only | Pythia + OLMo | Similarity to other models goes from about 0.33 (random) to about 0.90, mostly in the first 1–6% of training, after an early dip. **The functional half (transfer over training) was never run.** |
| 12 | Emotion-word geometry vs human ratings (NRC VAD) | confirmatory | H-021 **confirmed** | D, G | all trained models | Valence is decodable (probe 0.69–0.77; random about 0). Models agree with each other on affect words far more than with the human affect space. |

### M. Meaning-first (Block M)

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 13 | M1: is content the same whatever form expressed it (sentence, list, JSON, German, story)? | exploratory → held-out | H-041 **confirmed** (retrieved content); H-045 **confirmed but narrowed** | G, F | 3 families | After retrieval, cross-form patching works ≥ 0.8 of same-form. Before retrieval, the stored fact is alike only with the same word in the same position. Geometry does not predict which forms transfer. |
| 14 | M2: can output language be steered without changing the answer, and vice versa? | exploratory → held-out | H-042 **confirmed** (2 of 3 models) | F (double dissociation) | 2/3 models; Qwen-1.5B a near miss | Language moves 4–7 nats with the answer kept ≥ 0.8. Swapping content leaves the language nearly unchanged. |
| 15 | M3: does a narrator with access to the doer's state beat the doer's own confidence? | exploratory | H-043 **refuted** | D | 1 task | Doer's own probability 0.95 AUROC; state probe 0.91; text narrator 0.89; question alone 0.88. |
| 16 | M4: does latent communication beat words for graded content? | exploratory | H-044 **inconclusive** (parked) | — | — | Receivers cannot represent degrees even with the full record, so no channel can show an advantage. |
| 17 | M5: do masked LMs (BERT, RoBERTa) organise relations like causal LMs? | exploratory | (no registered hypothesis) | G | 2 encoders | They line up with image-only vision on relation kinds about as well as causal LMs do. |
| 18 | Doer–narrator architecture, latent protocol, trained narrator | conceptual | — | — | — | Not run. Kept conceptual. M3 and SM-1/2 found no evidence that a separate narrator helps at this scale. Training would need cloud compute. |

### Dynamics

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 9.5 | Dyn-1: contradiction, correction, hearsay of an in-context rule | confirmatory | H-054 **unsupported** (readout fails in 2 held-out models); H-055 **refuted** | F, D | 7 models, 4 families | The later statement wins in 7/7 models. The internal readout tracks the answer in 5/7. The switch comes at the content word. Hearsay is discounted clearly only by SmolLM-1.7B. |

### G5. Nature vs convention in vision

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 9.6 | Is the flags result about convention, or about rendered images? (Tiny-ImageNet) | exploratory | H-056 **refuted** (reversed) | G | 3 vision models | Convention classes agree *more* with LMs (+0.39 to +0.47 vs +0.22 to +0.30). G5b: agreement tracks the class set's spread (ρ +0.31), not convention (−0.12). |

### R. Refinement after your D-036 message (14 Dec)

| # | objective | mode | hypotheses | level | generality | measured result |
|---|---|---|---|---|---|---|
| 15.1 | Is choosing which rule applies separable from computing it? | exploratory → investigative | H-058 **inconclusive** (insensitive test); H-059 **unsupported** (one eligible model); H-061 **refuted**; H-064 **supported**; H-067 pre-registered | **C** | H-064: **Qwen 0.5B and 1.5B only** | Attention at about 55% depth restores the rule with the recipient's own numbers (donor numbers 0.01). MLPs at about 80% carry the donor's result. In the uncaptured run nothing moves the answer before that band. Capture by the adjacent rule is strong only in Qwen-1.5B. |
| 15.2 | Is the rule code wording or computation? | exploratory → confirmatory | H-057 **confirmed** (7 models, 4 families); H-060 **confirmed** (3 eligible models) | F | cross-family | Synonym codes switch each other at 0.98–1.00 of their own effect. "Not smaller" behaves like max (0.73–0.81). The code direction only partly matches (cos 0.3–0.6). |
| 15.3 | Does a model hold, report or use information about its own errors? | exploratory | (criteria O / I / M; no H number) | D, F | 3 models | A probe on the state is no better than input features. Yes/No self-reports endorse *captured* (wrong) answers (AUROC 0.25–0.35). Re-checking repeats the first answer 100%. Restating the rule lets Qwen detect errors above chance (0.58–0.70). |
| 15.4 | Latent vs text vs structured channel, same content, by content type (COM-1) | exploratory | — | D, F | 3 models | Smoke: a noun's attributes are decodable (material 0.86, chance 0.125), but a receiver given the mapped state does not use it; words work. **Full run on the Mac, results this evening.** |
| 15.5 | Which stage depends on language? (LS-1, LS-2) | investigative | H-062 **half supported / half unsupported**; H-065 **confirmed** (held-out contents) | F | 4 models, 3 families | The answer reaches the answer position only in the last 2–4 layers. There the fact's language barely matters (0.83–0.98×), the question's not at all. The output language is set before the content and cannot be separated from it there. The final step copies the word as written in context: the frame-donor advantage flips sign when the facts' language flips (+0.29 to +0.73 → −0.15 to −0.53). |
| 15.6 | Vision → language with role binding (who is on top) | investigative → held-out | H-063 **confirmed**; H-066 **running** | D (H-063); F pending | 2 image-only encoders + CLIP | At matched absolute height, an object's own features say whether it is the top one: DINOv2 0.92, ViT 0.90, CLIP 0.89, against floors of 0.52 (random ViT) and 0.60 (box coordinates). |

### Registered hypotheses outside the 30 items (Steps 2, 3 and 8 of the phase-2 build-out)

| hypothesis | mode | outcome | level | generality | measured result |
|---|---|---|---|---|---|
| H-014 translation band | confirmatory | **supported** | G | all trained ≥ 1B | A word finds its DE/FR translation among 116 concepts at 82–100% in mid layers; random models at chance. |
| H-015 word senses | confirmatory | **supported** (but late, not mid as predicted) | G | all trained | Sense margin 0.43–0.65 in late layers. |
| H-016 nature > convention agreement | exploratory | **inconclusive** (dropped by its own rule) | G | — | +0.04 on new words, but the CI touched 0 with 6 categories per side. |
| H-017 rules are looked up late | investigative | **supported** | C | 5 models | Classification rules are read from the label words at about 90% depth. |
| H-018 association first, application grows with scale | confirmatory | **confirmed** | F | 5 models; size trend within Qwen | "Rule doesn't apply" still gets 76–86% of the effect. The application part grows with Qwen size. |
| H-027 object classes, vision ↔ LM | confirmatory | **confirmed** | G | 2 image-only encoders | 0.30–0.43 beyond a random-vision floor. |
| H-028 flags (convention) | confirmatory | **confirmed** | G | 2 image-only + CLIP | Image-only 0.08 vs objects 0.34; CLIP 0.21. Later reinterpreted by G5 (section 3.2). |

---

## 3. Results by outcome

### 3.1 Confirmed and supported, sorted by level and generality

| claim | level | generality | outcome |
|---|---|---|---|
| Models grow alike early in training (H-019) | G | Pythia + OLMo (independent runs) | **replicated** |
| Layer geometry ranks transfer but misses its optimum (H-012); the depth offset is functional (H-013) | G vs F | cross-family, 12 pairs | supported / confirmed |
| Vision ↔ LM: object classes (H-027), relation kinds (H-033) | G | 2 image-only encoders × 4 LMs | confirmed |
| LMs *use* vision-mapped relation kinds (H-035) | **F** | 4 LMs, 3 families | confirmed |
| Vision features bind top/bottom to the object (H-063) | D | 2 image-only encoders | confirmed |
| Answer states cross families with same-format maps (H-025); shallow states carry a missing word (H-034) | F | cross-family | confirmed |
| Late rule code crosses families with difference maps (H-038) | F | cross-family | confirmed |
| One rule code for synonymous wordings (H-057) | F | **7 models, 4 families** | confirmed |
| Code follows computation through negation (H-060) | F | 3 eligible models, 2 families | confirmed |
| Code records the textual edit for formulas (H-051) | F | **Qwen only** | confirmed |
| Rule-code direction is necessary in-format (H-048) | **C** | cross-family | supported |
| Resistance = threshold + translation loss, no opposition (H-036) | C (dose) | cross-family | confirmed |
| Retrieved content is form-independent (H-041); output language separable from content (H-042, 2/3) | F | 3 families | confirmed |
| Last retrieval step copies the context's surface word (H-065) | F | 3 of 3 eligible, 3 families | confirmed (held-out contents) |
| Select (attention ~55%) then compute (MLP ~80%) (H-064) | **C** | **Qwen 0.5B, 1.5B only** | supported |

### 3.2 Refuted

| hypothesis | what was predicted | what happened |
|---|---|---|
| H-003 | B-specific leftover predicts B's errors | It predicts them worse than the shared part (12/12). |
| H-004 | Pooled donors beat the best single donor | No. |
| H-026 | Alignment builds on a near-unchanged embedding | True in Pythia, false in OLMo. |
| H-039 | Difference maps carry rule contrasts of *kind* | 0.45 < 0.5 threshold; ordinary maps did better (0.70). |
| H-043 | A narrator with state access beats the doer's confidence | 0.91 vs 0.95; also with difficulty held fixed. |
| H-053 | A two-eighth attention read-in window across models | Holds in 4/5; Qwen-3B spreads it out. |
| H-055 | Larger models discount hearsay more | Only SmolLM-1.7B clearly does; no size trend on new rules. |
| H-056 | Convention classes share less with LMs (within one photo set) | Reversed: they share *more*. Explained by class-set spread. |
| H-061 | Capture is an adjacency effect | Strong only in Qwen-1.5B with max/min; elsewhere small, model-specific, sometimes rising with distance. |

### 3.3 Unsupported or inconclusive, with diagnoses

The diagnosis category follows the brief.

| item | outcome | diagnosis |
|---|---|---|
| H-002 "because shallow layers leave room" | unsupported (untested part) | The mechanism was never tested. |
| H-016 nature vs convention | inconclusive | **Insufficient sensitivity**: 6 categories per side. |
| H-020 digested state doesn't cross | effectively overturned | **Intervention didn't reach the representation**: the map didn't cover arithmetic (H-029, H-031). |
| H-030 cross-family transplant of the digested state | inconclusive | **Measurement failed its sanity check**: it couldn't reproduce the Qwen→Qwen result. |
| H-032 relations, first scenes | inconclusive | **No discriminating power**: pixels did as well as any model. Redesigned as H-033. |
| H-044 graded content via latents | inconclusive (parked) | **No detectable structure in the receiver**: models can't represent degrees at all. |
| H-046 plain-language reach of the code | confirmed on items, **not on held-out models (1/4)** | **Representation changed but behaviour didn't generalise** to new models. By rule: add/multiply in 7/7 models; ±5 never. |
| H-049 code special in plain language | unsupported (held-out models 2/4) | Behaviour changed but didn't generalise. In OLMo and SmolLM any overlapping direction works as well. |
| H-050 shared argument-swap code | inconclusive (dropped) | Only one reciprocal pair was available. |
| H-052 KV read-in | inconclusive (dropped) | **The intervention didn't isolate the target**: keys/values at rule tokens also feed the rest of the rule. |
| H-054 recency + readout | unsupported | Recency held 7/7; the readout failed in 2 held-out models. |
| H-058 captured rule still represented | inconclusive (dropped) | **Insufficient sensitivity**: any wording in context is decodable. |
| H-059 capture at the attention read-in | unsupported (alive) | Only one model was eligible. SmolLM didn't follow the rule with those symbols. |
| H-062 second half (content separable from output language at the answer position) | unsupported | Language is set at that position before the content. (M2 separates them over many positions.) |
| Dyn-4 (new symbols) | uninterpretable | **No baseline**: new symbols destroyed rule following. Rerun as Dyn-4b. |
| SM-1 first attempt | stopped | Parsing bug (the model echoes the expression). Fixed before any results were read. |
| COM-1 first full run | lost | Cloud container restart (infrastructure). Rerunning on the Mac. |

---

## 4. Measured vs interpreted (the main claims)

| claim (interpretation) | what was actually measured | gap between them |
|---|---|---|
| Models share a "world-picture" of object classes and relations with vision models | Rank correlation of similarity matrices (G). A ridge map placing held-out relation kinds (G). Steering LM word choice with mapped vectors (F). | Shows shared *organisation* and *usability* of coarse relation kinds. Not shared mechanisms, and not role binding in LMs (pending). |
| The rule code is "the operation as interpreted" | Patching the mean clean − flipped late difference switches other wordings' rules (synonyms 0.98–1.00, negation 0.73–0.81); cosine of code directions 0.3–0.76 | "Interpretation" is my label for: synonyms converge, negation follows computation, formulas keep term order. The code could also be a mixture of a computation component and a wording component. Cosines show the wording component exists. |
| Selection precedes computation | Band patches from a donor with different numbers: attention b4 restores the rule with the recipient's numbers; MLP b6 imports the donor's result | Shown for one rule pair, two Qwen models, by sufficiency of patches (C). That the *same* band is *necessary* in unpatched runs was not tested. |
| The last retrieval step is a surface copy | The sign of the frame-donor advantage flips with the language of the recipient's facts | A behavioural signature at one position. No circuit-level identification of the copy (e.g. which heads). |
| No privileged self-monitoring | Probe vs inputs-only predictor; Yes/No report AUROC; re-check behaviour | For 3 small models and one error type (capture). Doesn't rule out monitoring in larger models or other error types. |
| Text beats latents for discrete content | 1-token hint 74–85% vs latent 12–20% (H-010); COM-1 smoke | Latent channels were linear maps into one state. Better maps or other positions might do better (cf. H-025: same-format maps work). |
| Convergence over training | Similarity to other models over checkpoints (G) | Geometric only. Functional transfer over training was not run (item 11). |

---

## 5. Running and planned experiments

| experiment | hypothesis | mode | rationale | where / ETA |
|---|---|---|---|---|
| **VR-1b**: can an LM use the vision-bound role ("which is on top")? | H-066 | investigative, then one-look confirm | VR-1a showed the role exists in vision features at the object. Now test whether it is *functional* in LMs, at matched height. Smoke: CLIP 0.71, image-only 0.53–0.58 on 0.5B. | cloud, explore about 17:00–18:00 UTC |
| **COM-1**: words vs latent states vs structured record, same content and budget | — | exploratory | The fair version of "is a latent protocol ever better than text?" (D-036 item 3) | Mac, about 17:30 UTC |
| **SC-2**: select-then-compute across families, no capture needed | H-067 | investigative | H-064 is Qwen-only because capture is. A donor differing in rule wording *and* numbers separates rule-only from result transfer in any model that follows the rule. | cloud after VR-1b, one model per call |
| Plain-language selection band across 7 models | (part of SC-2) | — | Is there one "select" depth across families, like K-locus's read-in window? | with SC-2 |
| Necessity of the selection band | to be registered | investigative | SC-1 showed sufficiency. Ablating band b4 in unpatched runs tests necessity (C). | after SC-2 |
| Item 11 functional half: transfer over training | — | exploratory | Does *usable* transfer appear with geometric convergence, or later? | low priority; cheap on Pythia checkpoints |
| Computational transfer of a *new* operation | — | — | Every transfer so far moves "which contrast applies" and the receiver computes with operations it already has. A real test needs an operation the receiver doesn't know. | design needed |

---

## 6. Proposed Phase 3 direction (a proposal, not decided)

**Working picture to test (hypothesis, built from H-017, H-053, H-057, H-060, H-064, H-065).** In-context rules and
facts pass through stages that can be separated and patched:

1. **encode**: wording-bound, word and position (H-045);
2. **select** which rule applies: attention, about 55% depth (H-053, H-064);
3. **interpret** into an operation code: meaning-level, shared across wordings and families (H-057, H-060, H-038);
4. **compute**: MLPs, about 80% depth (H-064);
5. **deliver**: output language set early, then a surface copy from context (H-062, H-065).

What crosses between models best is stage 3, plus answer states at stage 5 (H-025). Vision models share stage-like
structure for relation kinds (H-035), and possibly for roles (VR-1b).

**Phase 3 would make this picture the object of study, across models and modalities:**

1. **Stage-wise interoperability.** For each stage, can it be transplanted between families and between vision and
   language? Which stages are shared, which are model-specific? This would turn "what is shared" into a per-stage map
   instead of a per-layer one.
2. **Formation of the stages over training.** On Pythia and OLMo checkpoints: when do selection and computation
   separate? Does the shared operation code appear before or after geometric convergence? This links Block D (H-019,
   early dip) with the stage picture.
3. **Computational transfer.** Transplant a stage-4 computation the receiver lacks. This is the one transfer type not
   yet shown.
4. **Scale check.** Repeat the core results (H-057, H-064, H-065, H-035/H-066) on 7–8B models.
   - This is the biggest threat to generality.
   - **It needs a GPU, which is on your ask-list:** the B6 proposal, about $70–120, or a smaller budget just for
     inference.
   - Gated models (Llama, Gemma) would also need your access.

The integration and "unification" questions (Block E) would then be asked at the level of stages. When two models
exchange a stage-3 code, does the receiver's own code get replaced (unification), coexist, or reorganise? H-036
suggests replacement past a threshold, with no opposition.

**What would change this direction.**
- If SC-2 fails across families (H-067 killed), the stage separation is a Qwen property, and Phase 3 should first
  ask why the families differ.
- If VR-1b fails, cross-modal sharing stops at relation *kinds*, and role binding is model-specific.
