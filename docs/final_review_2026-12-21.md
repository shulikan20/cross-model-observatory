# Final review of the experimental phase (11–17 December 2026)

Written 21 December 2026, after the project was paused. It covers everything from the phase-1 replication (11 December) to the last results (17 December).

## 0. How this review was done, and its own limits

- **Sources.** I worked from the primary record: the 407 dated entries in `FINDINGS.md`, the run folders they cite, the registry of 97 hypotheses with its 255-step status history (`hypotheses.json`), and `DECISIONS.md`. I set aside the earlier strategy documents, reports, reassessments and programme plans, and every verdict below was re-derived from the experiments themselves.
- **Where this differs from the registry.** The registry's status field often lags later audits. Several claims marked "confirmed on held-out" were weakened afterwards by controls introduced later. Below I give my own verdict per claim, and I say where it differs from the registry.
- **This review is not independent.** It is written by the same agent that designed and ran the experiments. I have tried to counter that by reading results before conclusions and by checking whether late results unfairly overshadow early ones, and early ones late ones. A reader should still treat it as a careful self-review, not an external one.

**Verdict vocabulary used here:**

| verdict | meaning |
|---|---|
| **Established (narrow)** | pre-registered, held-out items or models, survived every control later applied to it; scope stated |
| **Supported** | positive, but with a missed sub-prediction, a post-hoc criterion, one model family, or an unapplied control that could matter |
| **Undetermined** | the test could not decide (competence, power, design), or a decisive control was never run |
| **Withdrawn** | was positive, but a later control explains it without the claimed structure |
| **Refuted** | the pre-registered kill or prediction failed on held-out data |

## 1. What was done

### 1.1 Scale and pace

- 7 days, 1,539 commits, 442 run folders, 407 notebook entries, 97 registered hypotheses, 59 recorded decisions.
- Models from 70M to 3B parameters:
  - Qwen2.5 0.5/1.5/3B, SmolLM2 360M/1.7B, OLMo-2 1B and Pythia 70M–1.4B, with Pythia and OLMo checkpoints and 18 PolyPythia seeds;
  - GPT-2 small/medium, Falcon3 1B/3B, StableLM-2, Gemma-2-2B and Llama-3.2-3B, used as held-out families;
  - BERT and RoBERTa;
  - DINOv2-small, a supervised ViT, CLIP, and random-init versions of several of these.
- Compute: one CPU container and the owner's Mac. No GPU or cloud spending.

### 1.2 Chronology in five stretches

| dates | what was done | character |
|---|---|---|
| 11–12 Dec | Phase 1 close-out: Plato's Key replication (M1); deep-donor knowledge test (M1-X); backlog B1–B5; readout subspace (R1) | pre-registered, test read once; the most conventional part of the project |
| 12–13 Dec | Broad first pass over the brief: geometry vs function, translation/sense bands, nature vs convention, in-context formation, convergence over training (Pythia, then OLMo), affect geometry, text and latent integration channels, rule transplantation, vision–language classes and flags, competition between rule states | many families opened in parallel; most "confirmed" labels date from here |
| 13–15 Dec | Within-model rule codes (A-series, RF, CC, SS, RQ1); meaning vs expression (M-series); dynamics and capture (Dyn); self-monitoring; communication channels (COM); vision relations (G3–G5, VR); model organisms trained from scratch (ORG); permutation audits of the vision claims (GC) | deeper, narrower, more mechanistic; increasingly strict controls |
| 15–16 Dec | Audits: random-init donor floors for every cross-model map claim (D-047/048); token-identity and embedding floors (H-090); bf16 precision audit (D-054); training formation on Pythia seeds (E3, E3b, R4, H-089); a frozen protocol for cross-family tests (XS-1, XS-2); reproductions of two published transfer methods (Chen et al.; Oozeer et al.) | the period in which earlier positives were re-tested and many were downgraded |
| 16–17 Dec | Corpus-statistics baselines (PPMI, GloVe, frequency) for the geometric and the external-transfer results (E2 series, R1-X-1c); pre-registration of E1, E3R and E4; pause | the last results; E1, E3R, E4, H-093 (fresh items), and the GPT-2 replication with its PPMI floor never ran |

### 1.3 Ledger totals (the registry's own labels, before this review)

| | confirmed on held-out | replicated (incl. across seeds) | supported | alive | refuted | dropped / proposed |
|---|---|---|---|---|---|---|
| all 97 hypotheses | 31 | 3 | 17 | 19 | 15 | 12 |

Every "replicated" entry means repetition across training runs or checkpoint series with the same code. Nothing was independently replicated in the usual sense (another team, another implementation). One set of stimuli was written by a separate agent from a frozen spec (RQ1 "independent stimuli"). That is the closest the project came to replication.

## 2. How much weight the evidence can bear

Five features of the phase limit every conclusion.

1. **"Held-out" usually meant new items from the same generator, in the same models.** It guards against overfitting choices to the data. It does not guard against an artefact of the generator, the code or the metric.
2. **The controls were developed during the phase, and each new one undercut earlier positives.** This happened in order:
   - random-init donors (13 Dec, single seed);
   - multi-seed random floors (15–16 Dec, after one random network turned out to give anything from 0.00 to 0.99);
   - token-identity and embedding donors (16 Dec);
   - corpus-statistics donors (16–17 Dec).

   Claims confirmed before a control existed were not automatically re-tested against it. The audit of D-047 covered the cross-model map claims, but not phase 1's H-001.
3. **Small samples:** 10 test worlds (H-018, H-022), 18 test items per pair (XS-1), 7 usable rows (XS-2, OLMo recipient), 20 test twins (H-023/H-025). Many CIs are wide, and few results were corrected for multiple comparisons.
4. **Competence gating removed many tests.** Small models often fail to follow the invented rules, so many pre-registered tests ended "unreadable". Positive results therefore rest on the 2–4 most competent models, mostly Qwen.
5. **Process problems:**
   - post-look changes, flagged each time (e.g. H-031's criterion, H-088's criterion, the AUC metric in R1-X-1);
   - a bf16 precision problem in small Pythia models found late, shown by audit not to change any reported conclusion;
   - an order-averaging artefact (15 Dec) that had hidden real effects in the rule-code line;
   - container restarts, and a Mac slowdown that cost the last experiments.

None of this makes the results untrustworthy. It does mean that "confirmed on held-out" in this project is a statement about internal consistency, not about generality.

## 3. Findings, question by question

### 3.1 Phase 1: the subject-token transfer of Plato's Key

| claim | evidence | verdict |
|---|---|---|
| A rotation fitted on subject-token states lets a 1–3B recipient use a donor's subject state for recall (H-001) | 12 pairs, test read once: transfer 0.51 vs self-swap 0.52 (ratio 0.95, range 0.89–1.19); controls ≤ 0.054; prediction for the ratio missed upward (predicted 0.55–0.90) | **Supported** as a reproduction of the published effect. **Unaudited:** the patched position holds a *different subject token* in donor and recipient, and on 16 Dec (H-090) mapped embeddings were shown to reproduce map-based transfer at token-differing positions elsewhere. That floor was never applied here, so how much of H-001 is subject identity carried by the token alone is unknown. |
| "Transfer > self-swap" is a layer effect (H-008) | the recipient's own deep state does as well as or better than the donor's in the 4 relevant pairs | **Supported** |
| Deep donor states deliver knowledge the recipient lacks (H-007) | facts the recipient does not rank first: recall 8% → 30% (CI > 0 in 9/12 pairs). On donor-only facts the recipient's own deep state reaches 0.23 vs the donor's 0.34, so about +0.1 is donor-specific after the layer effect | **Established (narrow).** Neither a token-identity nor a random-init donor can supply a fact the recipient does not have, so this is the one cross-model transfer result whose outcome *requires* donor-specific content. Residual alternative: "unknown" means not ranked first, so some of it may be half-known facts released by a better key. Size: about 0.1–0.2 of recall. |
| Recall uses a ~128-dimension high-variance subspace, where cross-model alignment is reasonable, which resolves R² ≈ 0 with transfer ≈ self-swap (H-011) | random 128-d subspaces carry 0.03; PCA/gradient subspaces 0.36–0.45; R² inside 0.47–0.73 | **Supported** (the gradient-specificity part failed) |
| The B-specific remainder predicts B's errors (H-003); pooling donors beats the best donor (H-004) | both failed on test | **Refuted** |
| Text voting beats pooled states (H-005); text beats latent at equal bits for discrete facts (H-010); in-context facts are not carried by the subject token (H-009) | text vote 0.46 vs pooled 0.40–0.43; 1-token hint 0.74–0.85 vs latent at equal bits 0.12–0.20 (control level); in-context leak ≤ 0.08, self ≤ 0.04 | **Established (narrow)** |
| A next-token head transfers to a same-family sibling by rotation (H-006) | 0.93–0.95 retention, Qwen 1.5B ↔ 3B, shared tokenizer | **Supported**, same family only |

### 3.2 Structure: what is shared geometrically

| claim | evidence | verdict |
|---|---|---|
| Geometric agreement ranks layer pairs by transfer but never picks the optimum (H-012); geometric best partners sit at equal relative depth while functional ones do not (H-013) | Spearman 0.55–0.62; argmax differs 12/12; geometric offset 0.09 vs functional 0.3–0.6 | **Established (narrow).** A clean, early demonstration that similarity ≠ function. |
| Cross-family similarity of word representations grows over training from an initialisation floor (H-019) | Pythia (2 sizes) and OLMo checkpoints: CKA from 0.33 (= random floor) to 0.87–0.92. Early dip below initialisation in both families. Geometry saturates by ~1–6% of training while translation keeps improving. Survives PPMI, GloVe-6B and frequency controls: ~90% of cross-family RSA remains, and the rise persists | **Established (narrow): the most robust structural result.** Two independent training series; corpus-statistics rivals fail. Limits: geometry of single-word states at one depth, one stimulus set, one implementation; what the shared structure *is* remains unexplained. |
| Convergence is built by the blocks on a near-unchanged embedding (H-026) | OLMo: cross-family alignment reaches 0.8× final while the embedding has already moved (0.59) | **Refuted** (with a checkpoint-resolution caveat) |
| A mid-depth translation band (H-014); word senses separated (H-015) | all trained ≥ 1B models; random floors missed narrowly (cognates); senses peak late, not mid | **Supported**; never tested against a distributional baseline |
| Affect: valence linearly decodable; models share word geometry far beyond the 3-D affect space (H-021) | valence 0.69–0.77 in 6/6; model–model RSA 0.74–0.85 vs model–human VAD 0.12–0.14; predicted arousal > dominance order refuted | **Supported.** The shared-geometry part is probably the H-019 phenomenon on other words; it was not tested against corpus statistics, and static embeddings are known to carry valence. |
| Model-specific residuals are reliable and behaviourally relevant (H-072) | specific but tiny (R² 0.006–0.02), reliability below threshold | **Undetermined** (effect too small to measure reliably) |
| Nature-tagged concepts are more shared than convention-tagged ones (H-016) | +0.07 on the bank; on 120 new words the cluster-level CI includes 0 | **Dropped**, insufficient sensitivity; no support |

### 3.3 Formation: in context, and over training

| claim | evidence | verdict |
|---|---|---|
| With a rule and an entity in context, models attach the property mostly by association; application grows with size (H-018) | association 79–89% of the matched margin in 5 models; application ordered 0.71 < 1.14 < 1.59 across 3 Qwen sizes; 10 test worlds | **Supported.** The behavioural part is clear; the size trend rests on one family, and SmolLM applies the rule without a decodable "applies" state. |
| A numeric magnitude format forms before greater-than behaviour over Pythia training (H-086) | 8 training runs (2 sizes, PolyPythia seeds): format at step 512 in every run, behaviour at 2,000–4,000 | **Established (narrow), but generic.** The R4 control showed number words reach the same format at the same step, so it is not a task-specific precursor. |
| The format is reorganised when behaviour appears (H-088) | 6/6 seeds; criterion fixed after seeing the first seed | **Supported** (post-hoc criterion) |
| The embedding lags the mid-layer format (H-087) | 6/6, not pre-registered | **Supported** (observation) |
| Seeds with the same behaviour read the variable at different depths (H-089 descriptor) | 410M seeds with similar behaviour: depth-0.5 dependence 0.32–0.99; the predicted coupling with identity vanishes within size; fp32 audit unchanged | **Supported** as a descriptor; coupling **refuted** (pooling sizes was a design flaw) |

### 3.4 Dynamics and competition between rules

| claim | evidence | verdict |
|---|---|---|
| A foreign conflicting rule state is resisted by a threshold, not by opposition (H-036) | no push-back anywhere; step-like switch; held-out items | **Supported**: 3 rules, 3 Qwen models only |
| The later of two conflicting rules wins and the final internal state tracks the answer (H-054) | recency 7/7 models; internal tracking fails in 2 held-out models | **Supported** for recency; tracking **not general** |
| Larger models discount hearsay more (H-055); symbol capture is an adjacency effect (H-061); attention read-in sits in one depth window across families (H-053) | each failed its pre-registered test | **Refuted** |
| The answer appears at the answer position only in the last layers, nearly independent of input language (H-062); the last retrieval step writes the value in the recipient's own wording (H-065) | 4/4 and 3/3 eligible models | **Supported** / **Established (narrow)**, within-model |

### 3.5 Within-model intervention: rule codes

This is the largest body of within-model causal work. Its core object is a "rule code": the mean difference, at the query positions at about 75% depth, between twin prompts that differ only in which invented rule is stated.

| claim | evidence | verdict |
|---|---|---|
| The code switches the rule within the model and reaches plain-language versions of the contrast (H-046, H-047) | held-out items in 2–3 models; held-out models 1/4 (H-046); mention-order dependence in SmolLM | **Supported**, model-dependent |
| The code is shared across wordings of the same computation (H-057) | same/own 0.90–1.07; 7 models, 4 families; held-out items and models | **Established (narrow)** |
| Through negated wordings, the code follows the computation, not the concept word (H-060) | 3/3 eligible models (all ≥ 1.5B) | **Established (narrow)** |
| …but for argument-swap rules the code follows the textual edit, not the computation (H-051) | 8/8 comparisons, Qwen only | **Established (narrow)** in Qwen. This **conflicts in part with H-057/H-060**: what the "code" encodes depends on the rule family. The conflict was never resolved. |
| The max/min code acts as a size criterion over the candidates present: numbers, two-digit numbers, animals; inert on ties (H-071) | 4 models, held-out items; one clause ("inert inside first/second rules") later found to be an order-averaging artefact | **Supported**, with the clause corrected |
| Size and position codes are separately necessary (H-073/H-074) | val double dissociation; on held-out items readable only in Qwen-1.5B; the "override" claim withdrawn | **Supported** (narrow) / **Undetermined** on held-out |
| The size code is not an injected "big" concept (H-081) | on held-out items in 2/3 dev models; on independent stimuli in 3/3; held-out families Falcon3-3B and Gemma-2-2B | **Established (narrow).** The best-validated within-model claim, but negative in form ("not the concept"); "computed criterion" is not shown positively. |
| A shared low-rank late selection stage mediates both codes (H-075); code containment between wordings (H-069) | failed | **Refuted** |
| Selection and computation occupy different bands, selection first (H-064, H-067, H-068) | Qwen 2/2 for H-064; SmolLM swaps the roles; necessity 3/3 for the MLP band, 2/3 for attention | **Supported** in Qwen only; **not general** |
| Necessity of the code direction (H-048); persistence (A-persist) | survives a size-matched noise control, but in-format the code *is* most of the difference (84–91%), so necessity is close to definitional; the effect is strictly local | **Supported**, nearly tautological |

**Overall reading of the rule-code line:**
- **Result:** in 1–3B models competent on a rule, late, low-dimensional rule codes are causally effective variables within the model. They generalise across wordings and act like criteria over the candidates present. At least for size, they are not reducible to an injected concept word.
- **Limits:** this depends on one construction method (mean twin difference), on a handful of competent models (mostly Qwen, SmolLM, OLMo), and on invented-operator stimuli from one generator. What a code encodes varies by rule family (computation in H-057/H-060, text edit in H-051).

### 3.6 Cross-model causal transfer: the central question of the phase

The brief made intervention the centre of gravity, and the working hypothesis implied that structures should be transferable between models. Every positive cross-model result was eventually tested against some floor. The ladder of floors grew during the phase: random-init donors (single, then multiple seeds), token-identity and embedding donors, corpus statistics, other-variable codes and shuffled maps.

| claim (the setting) | strongest control applied | verdict |
|---|---|---|
| H-007: deep donor subject states deliver facts the recipient lacks | logic of the outcome (the recipient lacks the fact); layer-effect control | **Established (narrow)**, ~0.1–0.2 of recall |
| H-025: a late final-position state crosses families as well as within a model once the map is fitted on same-format prompts | one random-init seed: 0.04 vs trained 0.44 (donor-specific) | **Undetermined.** Property words recur across worlds, so the map can learn "B's state for answer X": answer-label lookup, i.e. fact transfer. E1 (leave one answer pair out) was built to decide this and never ran. |
| H-029: digested operator state crosses *within* Qwen with arithmetic-covering maps | random-init 0.01× | **Supported**, same family and tokenizer |
| H-031: digested operator state crosses families (replacement) | cross-validated random floor: ratio 0.37 (intermediate); absent on 7 of 8 new rule kinds | **Supported only for its own rules**; does not generalise |
| H-037/H-038: late rule component crosses Qwen models and families through difference-fitted maps (60–86% of a switch) | random-init donors reach 0.61 of trained at ×2 | **Withdrawn** as shared structure: a generic contrast direction. Trained donors add +0.4 at ×1. |
| H-024, H-020 (diffw part): rule-label transplant at label positions | random-init 0.75–0.78×; at token-differing positions mapped *embeddings* do as well as trained networks (1.12×, H-090) | **Withdrawn**: lexical identity |
| H-034, H-035: shallow object transfer; relation kind from image-only vision into LMs | random floors 0.39× and 0.46× (intermediate); for H-035, G3c later showed vision–LM relation structure is explained by layout | **Supported** with large caveats |
| XS-1 / XS-2: the size and position codes act across families (Qwen, SmolLM, OLMo) under a frozen protocol | trained ≫ random-init in 10/12 cells, but other-variable codes and shuffled maps reach 0.2–0.8 of the effect wherever Qwen is involved | **Refuted** as pre-registered (H-092, H-095). OLMo ↔ SmolLM pairs looked specific; post hoc (H-093), untested on fresh items. |
| Model organisms trained on disjoint data from one world (ORG-1..5) | 20-network random floor: no position or size transfer above the floor's 90th percentile | **Undetermined / not supported**; the earlier "supported" came from a single random net |
| External: Oozeer et al. backdoor steering transfer (Qwen 0.5B → 1.5B) | reproduced (0.976); norm-matched noise removes the backdoor 0.82×, a random-init source 0.88× | **Reproduced; transfer mostly not content-specific.** The map does carry trigger identity. |
| External: Chen et al. probe transfer (Pythia 70m ↔ 160m) | narrowly failed on accuracy (calibration offset). On AUC (post hoc) the trained embedding gives 0.98× and PPMI-SVD vectors with no network 0.94× | **Largely explained by lexical statistics** |
| V-1: steering vector through an affine stitch (Pythia 160M → 410M) | untrained networks 0.18×; trained embedding alone 1.34× | **Learned but lexical** (Established, narrow) |

**Result (the one I consider most important for the phase's central question):**
- In this size range and with linear maps, nearly every positive cross-model causal transfer the project found or reproduced is explained, partly or fully, by something other than shared processing: token identity, learned lexical statistics, a generic contrast direction that any donor can supply, or the recipient's general susceptibility to perturbation.
- The exceptions are:
  - donor-held factual knowledge (H-007, modest);
  - within-family operator states (H-029);
  - late answer states (H-025, undetermined between shared answer geometry and label lookup).

**What this does not show:** that models lack shared computational variables. A failed transfer through a linear map fitted on other data cannot distinguish "private" from "beyond this instrument". The project never found an instrument that separates these cleanly.

### 3.7 Integration and communication between models

| claim | evidence | verdict |
|---|---|---|
| Through text, how much B updates depends on the message, not the sender (H-022) | self 0.44 / family 0.49 / cross 0.52 | **Established (narrow)** |
| A latent channel is source-dependent (H-023) | with bank maps, ratio 0.24; the deficit vanishes with same-format maps (H-025) | the "model-specific" reading **withdrawn**: the map was the limit |
| Relayed text integrates complementary information about as well as reading everything; structured records and model-written summaries lose much (C1) | text 0.65–1.6 of oracle; struct − text −0.42 to −0.91; the loss lies in what A chooses to say | **Observation** (exploratory) |
| One-position latent channels carry attribute information a receiver uses (COM-1, COM-2, COM-2b) | even the receiver's *own* state does nothing at that position | **Negative**, diagnosed: receivers read attributes elsewhere. "Text beats latent" here is about where receivers read. |
| Emergence (all five criteria) | never reached: in C1 a simple combination (verbatim text) already solves the task | **Not tested meaningfully** |
| A narrator with access to the doer's state predicts errors better than the doer's confidence (H-043); an internal self-monitor exists (SM-1/2) | narrator ≤ self-confidence; errors are predictable from the inputs alone (0.93–0.99), so state probes add nothing | **Refuted / no evidence** |
| Latent beats verbal for graded content (H-044) | receivers cannot resolve degrees even with the full record | **Undetermined** (untestable at this scale) |

### 3.8 Vision and language

| claim | evidence | verdict |
|---|---|---|
| Image-only vision encoders share object-class similarity structure with LMs beyond low-level image statistics (H-027) | partial RSA 0.30–0.43 in 10/10 cells on held-out classes; survives permutation calibration (raw CKA was inflated: null ≈ 0.6). On a second image set (Tiny-ImageNet): survives PPMI (0.89) and partly GloVe (0.64–0.72), but **GloVe alone matches vision as well as a 1–3B LM does (0.92–0.99)** | **Supported, with a substantive qualification:** the correspondence is real but not specific to deep language models; static distributional word vectors achieve the same total. |
| Conventional symbols (flags) are shared much less; CLIP recovers more (H-028) | image-only partial 0.08 vs objects 0.34; CLIP 0.21 | **Supported**, but on different stimulus sets than the objects; not a controlled nature/convention test |
| Within one photo domain, convention classes are shared less (H-056) | the opposite (convention highest); tracks within-group spread | **Refuted** |
| Vision encoders and LMs share relational organisation beyond layout (H-032, H-033) | the confirm split was explained by layout geometry: 1/16 cells beat a layout-matched null, and coloured boxes align better than objects | **Refuted** |
| Image-only encoders bind top/bottom role to the object's own features (H-063) | AUROC 0.90–0.92 vs coordinate floor 0.60 | **Established (narrow)**, a within-vision result |
| LMs use vision-bound spatial role (H-066) | LM readout failed its precondition | **Undetermined** |

### 3.9 The owner's theory variables, as tested

| concept | what the experiments say |
|---|---|
| **Truth by nature vs convention** | Three tests, no support: H-016 dropped (insufficient sensitivity), H-056 refuted (opposite direction), H-028 confounded by stimulus set. The relation-offset observation even ran the other way (convention relations more linear). |
| **Convergence** | Geometric convergence over training: yes, in two families, beyond corpus statistics (H-019). Functional convergence (variables usable across models): not demonstrated. |
| **Resistance** | Within Qwen: a threshold, not opposition (H-036). One family, three rules. |
| **Competition** | Recency decides (7/7 models). Attribution cues (hearsay, correction markers) are model-specific, not scale-ordered. |
| **Formation / adaptation** | In context: association dominates application. Over training: a generic numeric format first, reorganised when behaviour appears. Seeds then differ in internal routing. |
| **Integration / emergence; unification vs preserved differences** | Not reached. No experiment produced a capability that neither model had, and none measured what survives or is overwritten when models interact. The unification hypothesis and its rivals remain untested. |

## 4. Methodological findings

These are results in their own right, each from a specific failure or audit.

1. **A single random-init network is not a floor.** Across 20 random nets, the "floor" for the same map-based transfer ranged 0.00–0.99 (H-084). The cause: ridge maps write into the recipient's dominant directions, so low-dimensional targets are hit by any input.
2. **At token-differing positions, a mapped embedding lookup reproduces map-based transfer** (H-090: 1.12× trained networks, another model's embeddings 1.08×). Any patching or steering claim at such positions needs this floor.
3. **Trained vs untrained embeddings separate "learned" from "processed".** Steering and probe transfers that pass an untrained-network floor were fully reproduced by trained embeddings (V-1, Chen) and by PPMI-SVD vectors (Chen 0.94×).
4. **Off-target controls through the same map** (another variable's code; shuffled pairings) catch non-specific transfer that random-direction controls miss (XS-1/XS-2). Some recipients (Qwen at depth 0.75) respond to almost any mapped direction.
5. **Geometry needs permutation calibration and the right null.** Raw linear CKA with 40 prototypes sits at chance near 0.6. A label-permutation null passed 16/16 cells where a layout-matched null passed 1/16 (G3c).
6. **Similarity and function dissociate** in every setting where both were measured: layer choice (H-012), depth offsets (H-013), convergence vs transfer, and GloVe vs LMs on vision.
7. **Estimands must respect the variable's structure.** Averaging over operand order cancelled real effects of order-relative criteria and produced a false "hierarchy" (15 Dec correction).
8. **Competence gating must cover every rule a test uses.** Several held-out-family tests were lost because only part of the task was screened.
9. **Precision:** bf16 errors in Pythia-160m grow with depth (median relative error 0.13 at layers 9–11). Audits showed no reported conclusion changed.

## 5. Failures and their diagnoses

| diagnosis (the brief's categories) | examples |
|---|---|
| No detectable structure | B1 (remainder carries no error signal), COM-2b, DP-1 reliability |
| Insufficient measurement sensitivity | H-016 (6 clusters per side), averaged order effects (later corrected), H-044, M4, XS-2 OLMo rows (n = 7) |
| The intervention did not reach the intended representation | C2 suffix patches, Dyn-4, ORG-1 edit sites, COM-1 (receiver reads elsewhere) |
| Representation changed, behaviour did not | B3 (in-context facts), COM-1 self-states, A-persist (strictly local) |
| Behaviour changed but not because of the claimed content | Oozeer removal (noise suffices), H-037/H-038 (generic direction), H-024 (lexical), Chen (lexical), XS-1/XS-2 Qwen cells |
| Behaviour changed but did not generalise | H-031 (7/8 new rules absent), H-046 (held-out models 1/4), H-053 (Qwen-3B), H-054 tracking |
| Design flaws found by me | H-052 target, C1 sham zero by construction, H-089 pooling across sizes, single-net floors, within-batch shuffle in R1-X-1, order averaging |

## 6. Limitations of the phase as a whole

- **Scale:** 70M–3B parameters. Nothing tells whether any result holds, strengthens or disappears at larger scale.
- **Instruments:** almost every cross-model test used linear (ridge or Procrustes) maps fitted on other data, plus a normalised effect metric. Non-linear maps and learned stitching across depth were barely explored.
- **Stimuli:** mostly synthetic and generated by the same code (invented operators, formation worlds, a 289-row stimulus bank). One independently written stimulus set.
- **Independence:** one agent designed, ran, scored and interpreted everything, at high speed. Pre-registration and one-look test reads constrain this, but cannot replace an outside replication.
- **Coverage of the brief:** stitching across depth, KV-cache interventions, emergence, the unification question and the UI's intended "experiment workspace" were reached only partly or not at all. Attention-output and MLP-output patching were tried in a few settings only.
- **Unfinished:** E1 (does H-025 survive leaving answer pairs out?), E3R (routing across seeds), E4 (recipient susceptibility), H-093 on fresh items, and the GPT-2 replication of the Chen setting with its PPMI floor. All are pre-registered in FINDINGS, but none produced data.

## 7. What remains uncertain

- Whether late answer-state transfer across families (H-025) is shared answer geometry or a learned label lookup.
- How much of the phase-1 headline (H-001) is subject-token identity rather than processed subject representation.
- What the shared word geometry (H-019, H-021) consists of, given that it is not co-occurrence, GloVe or frequency.
- Why rule codes encode the computation for some rule families and the textual edit for others (H-057/H-060 vs H-051).
- Whether OLMo ↔ SmolLM share a specific size code (H-093, post hoc).
- Whether the "apparent" transfers are a property of the recipient alone (H-096).
- Everything above 3B parameters.

## 8. The strongest contributions, ranked

1. **The baseline ladder for cross-model correspondence claims, and what it dissolved.** It combines multi-seed random networks, token-identity and embedding donors, trained vs untrained embeddings, corpus-statistics donors, off-target codes through the same map, and calibrated geometric nulls. Applied to the project's own positives and to two published methods' settings, it showed that most apparent transfers do not require shared processing.
   - This is the most general and most reusable output.
   - It is methodological, and its scope is the settings tested.
2. **Geometric convergence of word representations across model families over training, beyond corpus statistics** (H-019 with the E2 series): two independent checkpoint series, an early dip below initialisation, early saturation, and ~90% surviving PPMI, GloVe and frequency.
3. **A coherent within-model account of in-context rule codes** (H-057, H-060, H-071, H-081 and their corrections): causally effective, wording-invariant (for most rule families), criterion-like, and not reducible to concept injection, with two held-out families for the last claim.
4. **Donor-held knowledge crosses models through subject states** (H-007), together with the layer-effect diagnosis (H-008) and the high-variance subspace (H-011). Together these explain phase 1's puzzles.
5. **Repeated dissociations of similarity from function**, from layer selection (H-012/H-013) to GloVe's match with vision (E2c).
6. **"Same behaviour, different internal routing" across seeds of one architecture** (H-089 descriptor), and an early numeric format that precedes behaviour but is generic (H-086 with R4).

## 9. Overall conclusions supported by the evidence

These do not form one story, and I have not tried to make them into one.

1. **Language models of different families come to organise words in measurably similar ways, and this similarity grows during training.** Simple corpus statistics do not explain it. It concerns representational geometry; it says nothing yet about what the models compute with it.
2. **Within a single model, in-context rules are carried by identifiable, causally effective internal variables** that generalise across wordings and act on the candidates present. This holds in the competent 1–3B models tested.
3. **Moving such variables between models through learned linear maps has not been shown to work beyond what token identity, lexical statistics or generic perturbation achieve.** One exception is factual knowledge carried in subject states, where the donor supplies facts the recipient lacks, at modest size. Late answer states remain undetermined.
4. **Similarity is a poor guide to function.** Wherever both were measured, the most similar layers, models or representations were not the ones that transferred best, and a no-network baseline could match the similarity.
5. **For discrete content, text is a better channel between these models than latent states.** Latent channels work only where the receiver reads, and text consensus has its own failure: wrong hints override known facts up to 47% of the time.
6. **Independently trained copies of one architecture reach the same behaviour by different internal routes.** That alone cautions against assuming matched internals across models.
7. **The owner's theory variables received mixed treatment:** nature vs convention found no support in three tests; resistance and competition were characterised within one family; integration, emergence and unification were not tested in a way that could decide anything.

## 10. Honest assessment

**What the project achieved.** In one week, on CPU, it:
- built a working laboratory: stimulus bank, activation caches, analysis and intervention library, SQLite registry, hypothesis board, multi-machine job queue and a read-only UI;
- kept a dated, uneditable record of 407 entries with pre-registrations, test sets read once, and explicit diagnoses of every failure;
- reproduced one published result (Plato's Key, at smaller scale) and one published method (Oozeer et al.) and narrowly failed a second (Chen et al., on its primary metric);
- ran about 97 hypotheses to a verdict or an explicit "undetermined".

The record is detailed enough for someone else to check, rerun or dispute any claim.

**What it establishes scientifically.** Measured against the working hypothesis (stable structures for representing reality that do not depend on one model):
- **At the level of geometry:** the evidence supports partial sharing. Word and object-class similarity structure is shared across families and grows with training. It is not reducible to co-occurrence statistics for language models, but a static embedding model matches it for vision.
- **At the level of causal function:** the evidence does not support transferable shared variables at this scale with these instruments. The one robust cross-model causal effect is that a donor's factual knowledge travels with its subject state.

The most defensible single statement is this. Models that look alike in their geometry did not, in these experiments, let us move their internal variables between them in a way that requires shared processing. The tools for telling "shared" from "apparently shared" proved more decisive than any single positive finding.

**What it does not establish.**
- It does not show that models lack shared computational structure, because the instruments could not separate "private" from "not reachable by a linear map at these layers".
- It shows nothing above 3B parameters.
- No result is independently replicated.
- "Confirmed on held-out" here means internally consistent on new items from the same generator and the same models.
- The within-model rule-code findings and the convergence finding are the results most likely to hold up. The cross-model positives from the first days (H-024, H-037/H-038, and the reading of H-023) did not.

**On balance:** this phase is a credible, carefully documented exploratory programme that produced:
- one robust structural finding;
- one coherent within-model mechanistic body;
- one modest but logically clean cross-model transfer of knowledge;
- a methodological result about how easily cross-model transfer is over-read.

It closes with the central question (do different models share working internal variables?) still open. It is better posed than at the start, and with a clear account of which kinds of evidence cannot answer it.
