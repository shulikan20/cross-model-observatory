# Cross-Model Representation Lab — Report

*Rewritten 2026-12-13 01:46 UTC; sections on competition (Block B) and complementary integration (Block C1) added 2026-12-13 ~16:40 UTC.*
- **Status:** phase 1 is closed. Phase 2 has results in all planned families except vision (G).
- **Live progress:** the dashboard "Cross-model lab: phase 2 progress" (claude.ai artifact).
- **Details:** FINDINGS.md (dated notebook, never edited), DECISIONS.md, hypotheses.json.

**Labels:**
- **Result:** pre-registered and run once on held-out material.
- **Observation:** exploratory, or on train/val only.
- **Hypothesis:** an explanation not yet tested.

"Confirmed on held-out" means a prediction written in advance held on unseen items with the same models. "Replicated" means it also held in an independent second setting.

---

## In plain words: the ten things learned so far

1. **Small unrelated models can exchange internal states.** After a rotation, one model's "this is about Paris" state works in another model about as well as its own (phase 1).
2. **Those states carry knowledge.** On facts the receiver doesn't know, the donor's state lifts recall from 8% to 30%.
3. **Why it works despite low overall similarity.** Recall uses about 128 high-variance directions, and there the models line up well.
4. **Geometry finds where to look, not what is best.** Across models, layers that look alike also tend to transfer well, but the most similar pair is never the most useful one. Geometry says "same relative depth"; function says "a deeper donor is better".
5. **Models grow alike early in training, in two independent training runs** (Pythia, OLMo). Similarity to other families goes from random level (0.33) to about 0.9 within the first 1–6% of training. It first briefly *drops* below the random start. Abilities like translation keep improving long after the geometry has settled.
6. **Shared structure is broad.**
   - A translation band exists in every model ≥ 1B.
   - Word senses are separated, late in the network.
   - Models agree more about nature concepts than about convention concepts (exploratory).
   - Models share the geometry of affect-rated words with each other (0.74–0.85) much more than human pleasantness/arousal/dominance ratings explain (0.13), although pleasantness itself is clearly decodable in all of them.
7. **Models link more than they reason.** Told "everything that eats X glows", models mostly attach "glows" to an entity whether or not it eats X: 76–89% of the effect remains when the rule doesn't apply. Bigger models apply the rule more. Confirmed on held-out worlds.
8. **Rules in a prompt are mostly looked up, not compiled.** Classification rules stay on the label words until about 90% depth; then the answer reads them directly. A made-up arithmetic operator is partly digested onto later words in Qwen.
9. **What transplants between models is "which label sits here", not the digested rule.** One-token label assignments transfer across model families as well as within a model (about 0.9). The digested operator state does not (≤ 0.06). A check on whether this null is the mapping's fault is running.
10. **Between models talking in text, content matters, not source.** Model B updates toward model A's claim by about 0.45 when A's message states the fact, and about 0.06 when it doesn't, whatever model A is. Information is lost when A summarises, not when B listens. Confirmed on held-out worlds (H-022).

11. **Foreign states win easily where the rule is a label, and only partly where it is computed** (Block B, exploratory). When B holds one rule and another model's conflicting state replaces B's, label rules switch completely. For an invented operator the takeover is mostly but not fully complete: B keeps about a fifth of its own rule, where its own re-inserted state leaves nothing. The remainder tracks how well the foreign state is aligned with B's own coding. So far that fits a weak or misaligned signal; there is no evidence yet of B actively pushing back. A matched-strength follow-up that separates the two is queued.
12. **When two models each hold half of what's needed, plain text relay is enough, and the format matters** (Block C1, exploratory). B combines its own rule with a relation that "a colleague says" about as well as when it reads everything itself (0.65–1.6 of that). The same relation as a structured record carries much less (0.2–0.76). Summaries written by A lose most of the loss at A: A often doesn't mention the relation at all. When it does, B uses A's words about as well as the original sentence.

For passing information, **text still beats latent states** at equal size (phase 1).

**Four levels of evidence (D-026).** Results are now tagged by the strongest level they reach: *geometric* (states look alike), *semantic* (the same content is decodable), *functional* (one model's states, mapped across, still work in another), *causal* (changing them changes behaviour). Items 1–3, 9 and 11 are functional/causal; 4–6 are mostly geometric/semantic; 7, 8, 10 and 12 are behavioural or causal within a model. Convergence is not assumed to be the destination.

---

## Hypothesis board (22)

| status | hypotheses |
|---|---|
| **replicated** | H-001 Plato's Key at 1–3B · **H-019 models grow alike early in training (Pythia + OLMo)** |
| **confirmed on held-out** | **H-028 flags (conventional symbols): image-only 0.08 vs objects 0.34; CLIP 0.21** · **H-027 image-only vision models share object-class geometry with LMs (0.30–0.43 beyond pixel statistics)** · **H-029 with maps that cover arithmetic, the digested operator state crosses Qwen models (stitch 0.50; digested part 0.25)** · **H-031 measured by replacement, it also crosses families (0.11, 60% of within-Qwen; no same-family advantage)** · H-020 the digested operator state doesn't cross with bank/sibling maps (0.06), *a map-coverage artefact within Qwen (H-029); cross-family untested* · **H-024 single-token label rule states cross models (0.85)** · **H-022 text channel: content, not source** · **H-023 latent channel with bank maps: source matters (0.40 vs 0.10); a map limit** · **H-025 with same-format maps, the answer state crosses families as well as self** · H-006 portable heads within a family · H-007 states carry donor knowledge · **H-013 the deep → shallow offset is functional, not geometric** · **H-018 association first, application grows with scale** · **H-021 affect is decodable; shared geometry ≫ human affect space** |
| **supported** | H-005 text voting > pooled states · H-008 transfer > self is a depth effect · H-009 / H-010 · H-011 recall subspace = high-variance subspace · **H-012 geometry ranks layers but misses the optimum** · **H-014 translation band** · **H-015 senses separated (late)** · **H-017 rules are looked up late** |
| **alive** | H-002 |
| **dropped** | H-016 nature > convention agreement: direction held on new words (+0.04) but the category-level CI touched 0 (kill rule) |
| **refuted** | H-003 · H-004 · **H-026 convergence built on a near-unchanged embedding (true in Pythia, fails in OLMo)** |
| **testing now** | — |

Predictions that failed, all logged:
- the arousal > dominance order (H-021);
- the sense band is late, not mid;
- the random-init floor for translation is slightly above its limit (French cognates);
- geometric step change peaks at the end, not mid-depth;
- dose-response for single-token labels is not monotone;
- the planned formation RDM couldn't separate trained from random models (diagnosed; replaced by a stricter, exploratory measure).

---

## Phase 2 by step

### Step 2 · Structure (10 models, stimulus bank of 1,196 rows)
- **Geometry vs function (H-012):** CKA/RSA/mKNN layer maps correlate 0.55–0.62 with the transfer grid. Their best cell differs from the transfer best cell in 12/12 pairs. CKA even picks the embedding layer for Qwen pairs.
- **Offset (H-013, confirmed):** geometric best partners sit at equal relative depth (|offset| 0.09); the phase-1 deep-donor advantage is functional.
- **Language (H-014):** EN → de/fr retrieval among 116 concepts peaks at 0.82–1.00 at 25–75% depth in every model ≥ 1B (chance 0.009). uk/ru are lower; Pythia is lowest.
- **Senses (H-015):** margin 0.43–0.65, peaking in the last layers.
- **Nature vs convention (exploratory):** cross-model neighbourhood agreement is 0.71 vs 0.64. But convention relations (capital, currency, language) are the *more* linear relation offsets.

### Step 3 · Rules (intervention)
- **Behaviour:** all 5 models follow invented classification rules; the operator mainly in Qwen.
- **Localisation (5 models, sham/random/noise controls):** classify rules stay on the label tokens to about 90% depth, then 'last' takes over; other rule tokens ≈ 0. The operator is partly re-encoded on later tokens in Qwen (0.27–0.52).
- **Transplant 5 × 5 (val):**

  | family | self | Qwen ↔ Qwen | cross-family |
  |---|---|---|---|
  | one-token labels | 0.91 | 0.91 | 0.92 |
  | operator, digested part | 0.15 (Qwen 1.5B/3B: 0.4) | 0.04 | 0.06 |

  - **Diagnosis (H-020a):** it was not the map. Refit with two sibling operator rules (plus2, times1), the digested part still doesn't cross models: Qwen ↔ Qwen median 0.08, cross-family 0.06, against within-model 0.36–0.56 for plus2 in Qwen 1.5B / 3B. The answer-word part (diffw) does cross (0.32–0.42). Result: what crosses between models is the label/answer content; the computation the model has done on the operator stays in its own coordinates, at least for linear maps.
  - Outside the predictions: plus2 Qwen ↔ Qwen reached 0.25 / 0.20 in two of six pairs. That's a hint, not a result.
- **Stitching within Qwen (investigative, val).** B's states at *every* position at one depth are replaced by A's states, mapped linearly; the score is a clean-vs-flipped contrast, so generic damage cancels.

  | measure | depth 25% | 50% | 75% |
  |---|---|---|---|
  | one-token labels, cross-model, full | 0.79 | 0.57 | 0.03 |
  | operator, cross-model, full | 0.02 | 0.00 | 0.00 |
  | operator, own model, rest of rule | 0.17 | 0.46 | 0.04 |
  | operator, own model, query positions | 0.17 | 0.52 | 0.98 |

  - **Plain words:** within one model you can follow the operator's information as it moves: on the differing tokens at 25% depth, spread over the rule text at 50%, and on the question tokens by 75%. Across models, label rules stitch early but not late. The operator doesn't stitch at all, *even at 25% depth*.
  - **Diagnosis:** the pre-registered depth control (S4) failed, so the operator null couldn't be read as "the digested rule is model-specific".
  - **The cause was the map.** Two exploratory follow-ups on val traced the null to map coverage:

    | map fit | accuracy on arithmetic prompts | full stitch at 25% / 50% depth | digested rule-text part at 50% |
    |---|---|---|---|
    | original (no arithmetic text) | 0.67 | 0.02 / 0.00 | 0.07 |
    | + 4 sibling rule texts | 0.86 | 0.08 / −0.01 | 0.21 |
    | + 300 generic arithmetic texts | 0.95 | 0.50 / 0.55 | 0.26 (own model 0.46) |

  - **Revision:** with an adequate map, the digested operator *does* cross between Qwen models. This puts the "doesn't cross" part of H-020a in doubt, since its maps lacked the same text.
  - **H-029 confirmed on held-out test twins** (same 3 Qwen models; not independently replicated):
    - map accuracy 0.95;
    - whole-prompt stitch at 50% depth: 0.50 [0.42, 0.61];
    - digested rule-text part: 0.25 [0.19, 0.28], about half of within-model.
  - **Late depth (75%):** whole-prompt stitching fails for *every* rule type (operator 0.04, labels 0.16).
  - **Observation:** the operator's late answer-forming state on the query tokens doesn't cross (0.03 vs 0.99 within-model), while label tokens still do (0.54). Map accuracy is lower there (0.91), so this is open.
- **Replacement vs override (diagnosis, exploratory).** Adding the translated difference on top of the recipient's own states barely moves it across models (0.06). Replacing the states transfers (0.26). Within a model the two are identical.
  - The translated difference is about 40% too short and only about 30% aligned with the recipient's own coding direction.
  - So earlier "doesn't cross" transplant results (H-020a, H-030) measured *override*, not *carried information*.
- **Late depth (exploratory, val).** With maps fitted on same-format prompts (accuracy 0.95 at 75% depth), the operator's answer-forming state on the question tokens still doesn't cross Qwen models: 0.04, against 0.98 within-model. The same maps give 0.66 at mid-depth.
  - **Picture so far (Hypothesis):** rule information is shared while it sits on the rule tokens. It becomes model-specific once moved to the question tokens to form the answer.
- **H-031 confirmed on held-out test twins** (layers fixed on val; success threshold loosened after val, flagged). Measured by replacement, the digested operator part transplants across families:
  - cross-family 0.11 [0.07, 0.13], within Qwen 0.18, own model 0.20;
  - recipients take it up equally from other families and their own (difference −0.01).

### Block B · Competition between conflicting rules (exploratory, val)
- **Design:** B reads its own rule; at depth f, B's states at rule positions are replaced (or added to) with states from A, which read a conflicting rule. Three recipients (Qwen 0.5B/1.5B/3B), cross-model maps fit on same-format prompts. A damage index (drop in answer probability > 1 nat) filters out additive pushes that only break the model.
- **Which positions decide:** for label rules, the label tokens alone (replacing the rest does nothing). For the operator, both the differing token and the rest of the rule text carry it at 50% depth.
- **Takeover:** foreign label states switch B fully. Foreign operator states take over most of the way: B retains 0.16–0.23 of its own rule (E = 1 would mean B unchanged), against 0.00 when B's own conflicting state is inserted (the reference for a complete switch). At 25% depth, cells with better alignment are taken over more (ρ = −0.75 between alignment and B's retention).
- **Withdrawn:** an earlier "×4 dose reaches ceiling" reading measured damage, not takeover.
- **Reading (D-026):** "B resists" is not yet supported. Every effect so far is consistent with a foreign signal that is weaker and partly mis-aimed. The queued v2 run holds strength equal (B's own direction scaled to the foreign signal's projection) and tests compatible vs conflicting donors, replace vs add, and the orthogonal remainder; opposition would show up as the orthogonal part pushing B back toward its own rule.

### Block C1 · Complementary halves through plain channels (exploratory, 30 worlds)
- **Design:** A holds the entity's relation ("the zorbel lives near the Vantor river"), B holds the rule ("everything that lives near the Vantor river is heavy"). Neither alone determines the property; the score is the matched-minus-mismatched effect relative to one model reading both.
- **Text relay:** 1.42, 0.65, 1.63, 0.78 of the single-reader effect (Qwen 1.5B, Qwen 3B, SmolLM 1.7B, OLMo 1B). Hearing the relation last helps two models.
- **Structured record ("zorbel | lives near | the Vantor river"):** 0.76, 0.23, 0.73, 0.20: consistently weaker than the sentence.
- **A's own summary:** 0.18–0.65 on average. A mentions the relation's object in only 37–62% of summaries; where it does, B uses it almost as well as the verbatim sentence. Diagnosis: loss at the sender.
- **Design flaw (logged):** two controls (A alone, sham) are zero by construction and carry no information; the matched-minus-mismatched contrast is the real control.
- **Emergence:** not applicable; plain text already solves it. C2 (running) asks whether A's half can be passed as internal states, and from which depth.

### Step 4 · Formation (6 models, synthetic worlds, all 6 piece orders)
- **H-018, confirmed on 10 held-out worlds:** association 79–89% of the matched effect; application index 0.71 → 1.14 → 1.59 across Qwen sizes.
- **Order:** states diverge most at about 75% depth and re-converge near the output. Random models never re-converge.
- **SmolLM puzzle:** it applies the rule behaviourally, but its entity state doesn't separate applies vs doesn't.

### Step 5 · Integration (first cut, text channel)
- **Design:** A reads world P and writes a message; B holds world Q and reads A's message.
- **Findings:**
  - Recency: a message placed last moves B more than one placed first (16/16 pairs).
  - Resistance: B moves only about 0.45 of the way even with a correct message.
  - Agreement: an agreeing message makes B more confident than its own evidence (12/16).
  - Content, not source: there is no same-model or same-family advantage once content is controlled.
- **Limit:** this design can't show emergence, because simple concatenation already solves the task. The next design needs complementary information and a latent channel.

### Step 5b · Integration through a latent channel (H-023 confirmed on held-out)
- **Design:** the same competition, but A's message is its internal state. A's final-position state at 90% depth is mapped linearly into B and replaces B's own state there.
- **Plain words:** unlike text, the latent channel cares who the sender is.
  - B's *own* state for the other world moves it 0.46 of the way.
  - Another model's mapped state adds only about 0.12 beyond what any overwrite does. It is the same for the same family (0.13) and other families (0.12).
- **Most of what a foreign state does is erase.** Replacing B's state with a mapped state from an unrelated world already moves B 0.45 of the way. The source's specific content is a small extra.
- **Failed expectations:**
  - same family > cross-family (they are equal);
  - map fidelity predicting transfer (ρ = 0.37, n.s.).
- **Controls:** norm-matched noise ≈ 0. At 50% depth nothing moves even for self: the answer isn't at the final position yet.
- **Held-out test (20 unseen twins):** own state 0.40, other models 0.10 (ratio 0.24 [0.17, 0.31]). All three predictions are met.
- **Diagnosis, which reverses the reading:** the map was the limit. Refit the map on same-format prompts from *other* worlds (train) instead of bank sentences, and cross-family transfer is 0.45 against self 0.47 (val). Fidelity rises from 0.35 to 0.85 and now predicts transfer (ρ = 0.83). So H-023 holds only for generic bank maps. What crosses is the answer's identity (fact transfer), which is shared across families once the map is fit on matching inputs. **H-025, confirmed on 20 held-out twins:** cross-family 0.41 against self 0.40 (ratio 1.01 [0.95, 1.08]).
- **Contrast with H-020:** for the digested operator state, a better-fitted map did *not* help at first. H-029 later showed the maps lacked arithmetic text; with it, the state crosses within Qwen.

### Step 8 · Vision ↔ language (G1, H-027 confirmed on held-out classes)
- **Plain words:** vision models that never saw text (DINOv2, an ImageNet-supervised ViT) arrange 40 unseen CIFAR-100 object classes the way all five language models arrange the class words. RSA is 0.37–0.48; with what a *random* vision network gets from raw image statistics removed, it is 0.30–0.43. A random language model gives about 0.
- CLIP, which was trained against text, is slightly higher (0.45–0.51) on the CLS token. The CLIP advantage disappears for mean-patch embeddings (explore classes), so it isn't claimed.
- **Surprise:** a random-init ViT alone reaches 0.18–0.32. Pixel statistics already carry part of the "semantic" class geometry.
- **Limits:**
  - 32 px images;
  - objects only, no institutional concepts;
  - the natural-vs-artifact comparison is unreliable (12 artifact classes; even a random LM correlates there).

### Step 8b · Flags, a conventional symbol (G2, H-028 confirmed on held-out countries)
- **Plain words:** for country flags, image-only vision models barely arrange them like LMs arrange the country names: 0.08 on 114 unseen countries, against 0.34 for objects. CLIP, which saw flags next to text, gets 0.21. The LMs' country geometry follows continents (0.26–0.35).
- **Caveat:** flags and CIFAR photos differ in many ways (synthetic renders, one image each). This fits the nature/convention contrast but doesn't isolate it.

### Step 6b · The early dip (dense checkpoints)
- **Plain words:** in the first ~64 training steps, the internal layers scramble the structure the random network had, before the word embeddings change at all. That's why models first get *less* alike. This holds in Pythia (2 sizes) and OLMo.
- **Stages in Pythia:**
  1. a common direction grows (steps 8–32);
  2. the inherited geometry breaks (32–64, minimum at 64);
  3. shared structure builds (128–1000, xfam 0.26 → 0.75) while the embedding is still at 0.92–0.97 to its random init.
- **H-026 refuted:** the idea that convergence is built on a near-random embedding failed on OLMo. By step 10k, OLMo is 0.89 aligned and its embedding has already moved (0.59). OLMo's checkpoints jump from 300 to 10k, so the order within that gap is unknown.

### Step 6 · Convergence over training (H-019, replicated)

| | init | early dip | by ~6% | end |
|---|---|---|---|---|
| Pythia-410M | 0.33 | 0.26 | 0.86 | 0.90 |
| OLMo-1B | 0.35 | 0.31 | 0.89 (0.5%) | 0.92 |

- Sense separation appears before translation in both runs.

### Step 7 · Affect words (H-021, confirmed on held-out)
- Pleasantness probe on unseen words: 0.69–0.77 in all trained models (random ≈ 0). Arousal is weakest.
- Cross-model RSA 0.74–0.85, of which the human 3-D space explains almost nothing.

---

## Diagnoses of failures this phase
- **Rule screen at exactly 50%:** a label-preference bias. Fixed with calibrated AUROC (definition change, logged).
- **Transplant of multi-token labels:** the rule rides on the first sub-token.
- **Formation RDM vs random init:** the measure tracked input text, not structure (insufficient sensitivity).
- **Infrastructure:**
  - The cloud worker died once overnight, losing about 4 h.
  - The Mac worker once started without its Python environment.
  - A variable-shadowing bug broke one view file.
  - All three were fixed at the cause. No result was affected (re-runs were bit-identical).

## Most surprising
- The early dip in training: models first move *away* from other models, then converge.
- How little of the shared affect-word geometry is affect.
- In-context rules are consulted at the last moment, not compiled. Label assignments then transplant across families almost perfectly.

## What I'd explore next
1. **Competition v2 (queued, Mac):** with signal strength matched, does a recipient merely fail to take up a conflicting foreign rule, or actively oppose it?
1b. **Latent channel for complementary halves (C2, running):** can A's half be passed as states, and from which depth? A smoke test suggests mid-depth states of a relation already contain its integration with the reader's own rule, so only shallow, more lexical states may transfer.
1c. **Relations across modalities (G3, running on the Mac):** do vision models and language models encode spatial relations in a mutually mappable way for unseen object pairs?
2. **Non-linear maps for the late, answer-forming state** (linear maps fail even at 0.95 accuracy).
3. **Vision follow-ups:** a controlled nature/convention test inside one image domain, e.g. photos of animals vs photos of banknotes or buildings, with matched counts.
4. **Emergence:** not testable with the formation worlds (D-022), because every model solves the concatenated text. It needs a task no single model can do even with all the text.
5. **Nature vs convention** (dropped as H-016): only worth retesting with about 20+ categories per side.

## Ask-list
- **B6 (consensus-space training)** still needs cloud GPU budget (≈ $70–120 pilot, docs/b6_proposal.md). Nothing is spent.
- Nothing else needs money or your accounts. All models used are ungated.

## Where to look
- **Dashboard:** plain-language hypothesis board, progress and notes.
- **Lab UI** (`ui/start.sh`): Atlas views `rule_locus`, `rule_transplant`, `layer_matrix_bank_v1`, `convergence`, `p2_convergence_olmo`.
