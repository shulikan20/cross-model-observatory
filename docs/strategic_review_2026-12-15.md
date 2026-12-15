# Strategic research review — where the project actually stands

*Written 2026-12-15, ~16:00 UTC, in answer to the user's "Strategic research review" request.*

> **Correction, ~16:15 UTC.** The first version gave two counts I hadn't computed; the evidence ledger (`docs/evidence_ledger.md`) computes them:
> - **Line A's share:** 19 of 44 confirmed or supported hypotheses (≈ 43%), not "about 60%".
> - **Number of lines:** seven, not six. Affect words are a line of their own.
>
> The conclusion is unchanged: line A is still by far the largest single line, and its confirmations are not independent of each other.

* This is my own assessment. It does not adopt the user's or ChatGPT's framing by default; where I disagree, I say so.*

**Labels:**
- **Result:** pre-registered, one look at held-out items.
- **Observation:** exploratory or val only.
- **Hypothesis:** an untested explanation.

**Literature:** ✓ means checked online in this session. (mem) means cited from memory: treat its details as provisional. More sources are in `docs/literature_next_phase.md`.

---

## 0. The short version

1. **Count by independent lines of evidence, not by hypotheses.** We have about 77 hypotheses and about 20 marked "confirmed on held-out". Grouped by shared models, shared stimulus generators and shared intervention methods, they reduce to roughly **six lines of evidence**.
   - One line (in-context "rule codes") holds about 43% of the confirmations [corrected; see note above].
   - Within that line, the held-out tests check that effects are not tied to the particular items. They do **not** check that effects survive a change of generator, method or model family.
2. **The strongest finding is not yet a scientific claim about criteria.** It is this:
   - a contrastive steering vector, built from two prompts that differ only in a stated rule, has a specific and reproducible *profile* of effects;
   - it acts on other number frames, on animal sizes and under a neutral rule;
   - it does nothing on tied candidates;
   - it is separately necessary from a position vector.

   That profile is real at the "held-out within paradigm" level.
3. **The main competing explanation has not been tested.** The rival account is that the "size code" is the ordinary *concept of magnitude* ("big/more"), which the rule sentence happens to contain. Injecting that concept biases any comparison.
   - That would explain every positive result in the cluster: cross-domain transfer, the neutral-rule effect, the null on ties, and transfer across wordings (H-057, H-060).
   - It would also explain why codes track the textual edit (H-051).
   - **The decisive test:** induce the same rule *from examples only*, with no criterion word, and pit that code against plain concept vectors from non-rule sentences. Nothing like it has been run; I checked the generators.
4. **"Distinct criteria" is partly true by construction.** Each code is built from its own rule contrast, so its ablation removes exactly the information that defines that task. The double dissociation (H-073/H-074) shows the two contrasts are different and both needed. It does not yet show that the model *has two criterion mechanisms*, as opposed to two different words being read.
5. **Some interpretations go too far** (§3):
   - "Functional variables shared across models";
   - "the size code is a selection criterion";
   - "different criteria produce choices without passing through a shared representation". This rests on SS-1's null, which is a low-rank, linear, single-position search. Absence of evidence.
   - "representations are more portable at the level of function than mechanism". We have never compared mechanisms across models.
6. **Is there a paper candidate?** Possibly one (§4, RQ1), but only if the decisive test comes out a particular way, *or* as a clean clarifying result if it comes out the other way. Both outcomes are informative, which is why I'd do it now.
7. **The biggest methodological gap is not a missing control. It is that every model was trained on the same kind of data (web text) by someone else.**
   - With pretrained models we can't separate "shared because of shared language statistics" from "shared because of convergent computation". That is the central question of the original programme.
   - We also never have more than 3–4 models, effectively 2–3 families.
   - Training small models from scratch on controlled synthetic worlds addresses both (§5, M3). It is feasible on this CPU.
8. **Recommendation:**
   - Don't keep exploring broadly, and don't consolidate around the current narrative.
   - Run one adjudicating experiment on the strongest cluster, plus one independent replication (new families, independently written stimuli).
   - Pilot the controlled-training methodology in parallel.
   - Pause everything else except G3c's single pre-registered look, which is already running.

---

## 1. Where the research actually stands: an evidence ledger

I grouped the confirmed or supported hypotheses by what they share. Two results that share models, generator and method are *one* line of evidence measured several ways.

| line | hypotheses | models | generator | method | what it independently supports |
|---|---|---|---|---|---|
| **A. In-context rule codes** (steering with a contrastive mean difference at the query positions, depth 0.75) | H-037, 038, 040, 046, 047, 048, 051, 057, 060, 064, 070, 071, 073, 074, 076, 077 (+ alive 049, 067, 068) | Qwen-1.5B, Qwen-3B, SmolLM-1.7B, OLMo-1B (**3 families**; OLMo often ineligible) | one family of invented-operator generators ("a S b means …"), written by me | add or ablate the clean − flipped mean difference; normalised effect E | That one direction carries a rule-specific, reusable push with a reproducible profile. Cross-family linear transfer of it. |
| **B. Language and form** | H-041, 042, 045, 062, 065 | same LMs | translation and paraphrase sets | cross-form patching | A band where content is form-invariant; output language separable from task. Overlaps heavily with published work (Wendler et al. 2024; Dumas et al. 2024, both (mem)). |
| **C. Vision → LM** | H-027, 034, 035, 063 (H-056 refuted; H-033 pending G3c) | DINOv2, ViT, CLIP + LMs | rendered scenes; Tiny-ImageNet | RSA; ridge map + injection | Coarse class geometry shared beyond image statistics. Relation-kind information from image-only encoders shifts LM choices. **The most independent of our lines.** |
| **D. Conflict and resistance** | H-036, 054, 055(refuted), 059, 061(refuted) | same LMs | rule generator (shared with A) | steering, conflicting statements | Strength-threshold override; the later rule wins. Partly dependent on A. |
| **E. Communication** | COM-1/2/2b (negative), H-043 (refuted), H-044 (proposed) | same LMs | attribute task | single-state injection | Negative: decodable is not usable through arbitrary injection. |
| **F. Shared vs private** | Phase 1 (Plato's Key replication), DP-1, H-072 | 3–4 LMs | facts | Procrustes, ridge, decomposition | Subject-token transfer replicates at small scale. Model-specific residuals exist but are behaviourally tiny. |

**Three observations about the ledger:**
- **Line A is effectively one experiment family**, run on the same 3 families with one generator lineage, one vector construction and one depth. The 16 confirmations add *precision about a profile*, not independence. The held-out splits protect against overfitting to items. They cannot protect against an artefact of the construction method, which every test in A shares.
- **"3/3 models" means 2 families plus a size variant.** Qwen-1.5B and Qwen-3B share tokenizer, data and recipe. The statistical unit for generalising to "models" is the family, so n = 2 to 3.
- **The most independent positive evidence is line C and the Phase 1 replication.** It uses different modalities, data and methods. It is also the most modest: coarse geometry, plus one functional transfer.

## 2. Which findings are strongest, and why

Ranked by robustness (how hard they would be to explain away), not by interest:

1. **Phase 1 replication of cross-model subject-state transfer (F).** An external result reproduced by us at small scale. Robust; not ours.
2. **The rule-code effect profile (A), as a behavioural fact about these vectors.** Within 3 families, the same pattern held on held-out items, with competence screens and random/norm-matched controls:
   - positive transfers: other wordings, plain-language questions, other number frames, animals;
   - specific nulls: tied candidates, and inside a position rule;
   - an asymmetric override (position over size);
   - a double dissociation under ablation.

   **As a description of what these vectors do, this is solid.** What it *means* is not settled (§3).
3. **Late transition toward answer identity (H-077).** Robust, but expected: the late residual stream aligning with the unembedding of the produced token is the standard logit-lens observation. It adds little information.
4. **Vision → LM relation transfer (H-035), and image-only encoders binding role to object (H-063).** Independent of A; modest in size.
5. **Negative results** are among our most trustworthy findings, because nothing in our process pushes toward them:
   - COM-1/2/2b;
   - H-043 (narrator does not beat doer);
   - H-055 (larger models don't discount hearsay);
   - H-056 (image-only encoders not less aligned than vision-language ones);
   - H-075 (no rank-1–3 shared late stage);
   - DP-1's tiny behavioural relevance.

## 3. Interpretations that are too ambitious

| claim in circulation | problem | what we can actually say |
|---|---|---|
| "The size code is an abstract **selection criterion**" | Untested rival: it is the generic magnitude *concept* injected into the stream. Every positive observation follows from concept injection too, because the rule sentence contains "larger", and a model biased toward "big" picks the bigger thing in any comparison. H-060 ("not smaller" → max) rules out a *word* account, but not a *meaning* account. H-051 (codes track the textual edit) points toward the concept-injection reading. | "A vector carrying the meaning of the rule's criterion biases selection among present candidates, in any domain where the model can compare." |
| "**Two distinct criteria**, double-dissociated" | Partly by construction (each subspace is fitted on its own contrast). Ablation by projection can also create effects by moving states off-distribution; rank-3 projection is not a minimal-damage erasure (LEACE (mem) is). | "The two contrasts occupy different directions and each is needed for its own task at depth 0.75." |
| "**Hierarchy**: position overrides size" | Not separated from *strength*: an explicit in-context position rule versus an injected vector at fixed α. Also not separated from "explicit instruction beats any injected bias". | "At α ≤ 2, an injected size vector does not overturn an explicit first/second rule; the reverse does happen." |
| "Different criteria reach the output **without a shared representation**" | Rests on SS-1/SS-2 nulls: low-rank, linear, final position, three depths. Distributed or nonlinear routes, and self-repair (the Hydra effect (mem)), would give the same null. | "We found no rank ≤ 16 linear late locus mediating both." |
| "Models **share functional variables**" | Cross-family transfer (H-038) uses a ridge map fit on other rules' differences. H-040 says transfer grows with how large the component is. That is the signature of *generic* mappability of large, lexical-semantic components, already shown for steering vectors (Oozeer et al. 2025 ✓). We haven't shown the mapped code reproduces the *whole profile* in the recipient. | "A large rule-dependent component is linearly mappable across these 3 families." |
| "**Function is portable, mechanism is not**" (the ChatGPT note's framing) | We have never measured mechanisms in two models and compared them. | Not supported or refuted; untested. |
| "Steering effects reveal what the model **uses**" | Addition can trigger dormant pathways (Makelov et al. 2024 ✓). Steering reliability varies strongly across inputs (Tan et al. 2024 ✓). | Steering shows *sufficiency of an injected push*. Use by the model needs interchange interventions on-distribution. |

**On the ChatGPT note specifically:**
- I agree with: the evidence ledger, independent replication, no scaling, keeping DP-1 as a baseline, and stopping COM.
- I disagree on two points:
  1. It calls "functionally distinct, causally relevant internal representations of selection criteria" a credible result. I'd hold that until the concept-injection rival is tested.
  2. It makes criterion *interaction* the top priority. Interaction experiments run in the same paradigm, so they would mainly add precision to line A, not independence. If the concept-injection account is right, all the interaction results would be about how concept steering interacts with instructions. That is a different, lesser topic.
- I'd also demote "answer-token counterbalancing". The answer-identity transition is the expected logit-lens behaviour, so the test is cheap but low-information.

## 4. Candidate research questions

Three questions survive my filter. Each could come out negative, and each changes what we'd do next.

### RQ1. Are in-context "rule codes" computed criteria, or injected concepts? (the paper candidate)

1. **Claim tested:** the late query-position code formed when a model *applies* an in-context comparison rule is a computed criterion variable. It is present when the rule is *induced from examples without any criterion word*, and it is distinct from the representation of the magnitude concept in ordinary text.
2. **Evidence for:**
   - H-060: the code follows the computation, not the surface word;
   - H-057: transfer across wordings;
   - H-071: cross-domain transfer and the null on ties;
   - H-073/H-074: necessity.
3. **Alternatives still standing:**
   - (a) **concept injection:** a generic "big/more" direction, also produced by non-rule text;
   - (b) a lexical/edit trace (H-051);
   - (c) a generic answer bias toward the larger *token value*;
   - (d) off-distribution steering effects.
4. **Decisive experiment.** Build vectors from four sources at matched norms, and run every one through the same pre-registered profile battery:
   - **S1:** stated-rule twins (current).
   - **S2:** example-induced twins: k demonstrations "3 S 7 = 7, 8 S 2 = 8, …" versus the same pairs with the min answer. No criterion word anywhere; arbitrary operator symbol; output labels counterbalanced.
   - **S3:** concept vectors from non-rule descriptive sentences ("The whale was enormous" − "The whale was tiny"; "a large number" − "a small number"), at matched positions.
   - **S4:** controls: random, norm-matched noise, an unrelated rule's code.

   The battery tests: other number frames, animals, ties, the neutral rule, position rules, plus **interchange interventions**. Interchange means: on a held-out max item, replace the code subspace's value with its value from the paired min item, and measure flip rate. This is on-distribution, unlike addition, and answers Makelov's illusion.

   **Geometric pairing:** cosine of S1, S2 and S3 per layer, compared with the cosine between random rule codes.
5. **Controls and statistics:**
   - Competence: S2 only in models that learn the rule from examples. Pre-specified gate: ≥ 80% on val and balanced across operand orders.
   - Item-level mixed-effects models (items random, per model), avoiding the language-as-fixed-effect fallacy (Clark 1973 (mem)).
   - Equivalence tests (TOST, margin fixed in advance) for every "does nothing" claim, instead of |E| < threshold.
   - Dose curves (α 0.5–4) with the damage range marked by S4.
   - Holm correction across the battery.
   - Effect sizes with bootstrap CIs over items.
   - **Development models:** the current 3. **Held-out models:** two new families (candidates: Phi-1.5/2, TinyLlama-1.1B, Granite-3.x-2B; all ungated, checked for competence first).
6. **Reading the outcome:**
   - **Computed criterion confirmed:** S2 reproduces S1's profile (transfer to animals, null on ties, neutral-rule effect), with CIs overlapping S1, and the S2 interchange flip rate is ≥ 0.5. S3 fails at least two signature tests (e.g. it acts on ties, or doesn't act under the neutral rule) where S1 and S2 pass.
   - **Concept injection:** S3 reproduces S1's profile as well as S2 does or better, or S2 has no profile.
   - **Mixed (qualified):** S2 works but S3 also does. Rule codes then reuse the concept direction; the "criterion" is the concept itself. Quite interesting, and a clean, publishable clarification of what function and steering vectors carry. Todd et al. (2024 ✓) leave this open.
7. **Worth it?** Yes. This one experiment decides what all of line A means, about 43% of our confirmations [corrected]. Every outcome is reportable. It's CPU-cheap: the generators exist; S2 needs a new generator, S3 a sentence set.

### RQ2. Is cross-model transfer of a causally used variable more than generic linear mappability?

1. **Claim tested:** when a rule variable transfers between families (H-038), the recipient shows the *full functional profile* of its own variable: interchange, ties null, neutral-rule effect, override pattern. It does so beyond what equally large, non-functional components achieve.
2. **Evidence for:** H-038 and H-057 (transfer); H-036 (strength threshold).
3. **Alternatives:**
   - H-040's own reading: large components transfer generically;
   - the map carries lexical semantics, which are known to align across LMs.
4. **Decisive experiment:**
   - map S1 and S2 codes (from RQ1) with a map fit on *non-rule* text states;
   - compare with control components of matched norm and share (e.g. "topic" or "sentiment" contrasts) mapped the same way;
   - score by full-profile reproduction and interchange accuracy in the recipient.
5. **Controls:** map fit with all comparison material excluded; shuffled-pair map; self-transfer ceiling; competence in the recipient.
6. **Reading the outcome:**
   - **Confirm:** the mapped S2 code reproduces ≥ 3 of the 4 profile signatures in ≥ 2 held-out families, and beats the matched control component's profile fidelity by a pre-set margin.
   - **Refute:** profile fidelity equals the control's (generic mappability).
7. **Worth it?** Only after RQ1. If RQ1 says "concept injection", RQ2 becomes a question about cross-model concept alignment. That is already well covered in the literature, so I'd drop it.

### RQ3. Is the shared structure explained by the shared data distribution? (model organisms)

1. **Claim tested:** variables that are causally used and shared across independently trained networks arise from the *task structure*, not only from overlapping training text.
2. **Evidence:** none of ours can answer this. Pretrained LMs all read similar web text. Line C (vision) is the only partial lever.
3. **Alternatives:** shared data statistics; shared architecture inductive biases; tokenizer artefacts.
4. **Decisive experiment** (new methodology, see §5 M3):
   - train 2–6-layer transformers (≈1–10M parameters, CPU-trainable) from scratch on a synthetic world with known latent variables (e.g. objects with hidden magnitudes, comparison and position rules, invented operators);
   - vary **data overlap** between model pairs: identical streams; same world with disjoint surface vocabularies; different partial views of the world;
   - many seeds per condition: n = 10–20 models, so the statistical unit becomes real.
5. **Measurement:**
   - **DAS / interchange intervention** alignment of each known latent with each model;
   - **cross-model interchange** through a learned map;
   - CKA/RSA as the paired geometric measure.

   **Controls:** random-init floor; same-seed self-alignment; models trained on shuffled-label worlds.
6. **Reading the outcome:**
   - **Confirm:** the latent is causally aligned (interchange accuracy ≥ 0.8) in ≥ 80% of seeds in every overlap condition. Cross-model interchange between disjoint-vocabulary models ≥ 0.6, against a near-0 floor.
   - **Refute:** alignment falls to the floor when surface vocabularies are disjoint.
7. **Worth it?** Yes, for the programme's original question. It is the only route here to ground truth, to more than 3 "models", and to manipulating data overlap. A 2–3 day pilot, with a kill criterion at competence (§6).

**What I did not promote to research questions:**
- criterion interaction (depends on RQ1);
- answer-identity counterbalancing (low information);
- COM variants (stopped);
- DP-1 scale-up (behaviourally tiny);
- symbol capture, H-059 and H-061 (narrow);
- H-062/H-065 (crowded literature);
- G3c beyond its one look.

## 5. Circularity and confirmation bias: what I found

The user's worry is justified. Concretely:

1. **One construction, many readouts.** The core object (mean clean − flipped difference at depth 0.75, added norm-matched) was fixed in early Phase 2. Every later experiment in line A asks a new question *of that object*. None asks whether the object is the right one. Each answer then gets a functional name ("rule identity", "criterion", "position code"), and later designs inherit the name.
2. **The designer, the scorer and the interpreter are the same agent** (me), and the generators were written to make the expected effect measurable. Pre-registration helps with thresholds. It doesn't help with *which questions get asked*: I keep asking questions whose answers can be phrased in the criterion vocabulary.
3. **Post-hoc gates have accumulated:** order balance (flagged), the reach gate (badly designed, flagged), the competence screens. Each was reasonable and disclosed. Together they form a garden of forking paths that shrinks n and shifts which items count.
4. **Pass/fail thresholds instead of estimates.** Many "confirmations" are 3/3 or 2/3 counts against per-experiment thresholds (0.05, 0.5, ≥ 8/16…) chosen by the same agent. Effect sizes exist in the run files but rarely drive the conclusions.
5. **Method monoculture.** Most causal evidence rests on linear additive steering and rank-k projection, at one position class (query or final). Both are known to mislead (Makelov 2024 ✓; Tan 2024 ✓). **Interchange interventions**, the established standard for "the model uses variable X" (causal abstraction / DAS, Geiger et al. (mem)), appear only implicitly, in Phase 1 self-swap.
6. **The coherent story grew faster than the discriminating tests.** SS-1/SS-2 were designed after H-071 to locate where "the criteria" meet. The criterion reading itself was never put at risk.

**What our framework cannot investigate at all:**
- **The role of training data.** We have no lever on it (RQ3 fixes this).
- **Mechanism-level comparison across models.** We have no circuit-level analysis anywhere; SC-1–3 are band-level.
- **Nonlinear or distributed representations.** Every tool is linear.
- **Competent behaviour on non-synthetic tasks.** Almost everything is invented-operator prompts on 1–3B models that often fail them.

## 6. Methodological changes (concrete)

- **M1. Interchange interventions as the primary causal test.** Steering stays as a secondary dose-response tool.
  - Per item: patch the candidate subspace value from the counterfactual source run.
  - Report interchange-intervention accuracy (IIA) with item-level CIs.
  - Fit subspaces (DAS or difference-of-means) on train; evaluate on held-out items *and* held-out templates.
  - Add Makelov's check: compare against the same subspace restricted to its row-space component in the downstream readout.
- **M2. Concept-erasure baseline.** Replace rank-k projection with LEACE (mem) as the ablation standard, so "necessity" isn't damage. Report the KL on unrelated prompts, to quantify off-target damage.
- **M3. Model organisms.**
  - A small training harness: PyTorch, nanoGPT-scale, CPU.
  - Synthetic worlds with known latents.
  - 10–20 seeds per condition.
  - Run the same analysis code on these as on pretrained models, so method artefacts show up where ground truth is known. This also **calibrates our methods**: if DAS or steering "finds" a criterion variable in a model where we know none exists, we learn that.
- **M4. Statistics.**
  - Mixed-effects or item-bootstrap estimates with CIs as the headline.
  - TOST for null claims.
  - Holm or FDR within each pre-registered battery.
  - Families, not models, as the replication unit.
  - Every confirmatory pre-registration states its estimand and its smallest effect of interest.
- **M5. Independence of stimuli.** For replication, a generator is written from a *written specification* without reading the existing generator.
  - Ideally a fresh agent session or a person does it.
  - I can't create true independence myself; I can only reduce my influence by writing the spec first and freezing it.
  - Asking you: see the end.
- **M6. Evidence ledger as a file** (`docs/evidence_ledger.md`). Every hypothesis tagged with its line, models, generator, method and depth, plus an "independent of" field. The dashboard should count lines, not hypotheses.
- **M7. Natural-task anchors.** For every synthetic finding promoted to a paper claim, at least one test on naturally occurring prompts the model is competent at, e.g. comparative questions from existing benchmarks.

**Methods from other fields worth adopting** (not analogies):
- **Neuroscience:**
  - decoding ≠ use (de-Wit et al. 2016 (mem)): we already live this distinction;
  - **cross-condition generalisation** of decoders and interventions as the test of abstraction (Bernardi et al. 2020 (mem)): our cross-domain transfer is a version of it; formalise it as CCGP;
  - the Jonas & Kording (2017 (mem)) caution that lesion and tuning methods can "find" structure in a microprocessor: the reason for M3.
- **Cognitive science:**
  - Magnitude representations share a code across number, size and time in humans (ATOM, Walsh 2003 (mem)). This gives one *test*, not a story: if the size code is a magnitude criterion, its effect should show a **distance effect**, scaling with the model's own magnitude difference between candidates.
  - Concept injection predicts the same, so this doesn't discriminate RQ1. It does discriminate "criterion acting on magnitudes" from "bias toward a fixed answer token".

## 7. Practical applications: an evidence check

| idea | demonstrated | plausible, unproven | needed discovery | advantage over existing approaches |
|---|---|---|---|---|
| Modular decision components (isolate, combine, reuse criteria) | Within one model, on toy comparisons: a vector biases selection by size or position, and the effects can be separated. | Composition by addition; reuse across tasks. | RQ1 (is it a criterion or a concept?). Reliability across inputs (Tan 2024 ✓ says steering is brittle). | **None shown.** Prompting does the same, more reliably, at zero cost. |
| Failure diagnostics (missing information vs wrong retrieval vs wrong application vs failed expression) | Pieces: competence screens; SS-2 localisation; H-065 (the last step writes in the model's own language); Phase 1 shared errors. | An intervention-based triage: patch the correct rule code; if the answer is fixed, the failure was in application. | Validation against *constructed* failures with known causes (easy in model organisms, M3). | **Moderate.** Existing tools (logit lens, Patchscopes (mem)) localise but don't classify failure *type*. A small proof-of-concept is reasonable after M3. |
| Adaptive computation | Nothing of ours. | | | Early-exit literature exists. Drop. |
| Cross-model capability transfer | Rule *state* transfers across families (H-038), but only into recipients that already have the capability. Phase 1: text beats latent for facts. COM: negative. | Transfer of a variable's *value*, not a capability. | Transfer of something the recipient can't do from text. Nothing suggests this. | **Negative so far.** Text is the better channel in every comparison we've run. Keep as a falsifiable question, not a goal. |
| Multi-model cooperation through compatible states | COM negative. | | | Drop for now. |
| Vision–language | Relation kind from image-only encoders shifts LM choices (H-035). | | | Equivalent to adapter training (LLaVA-style (mem)). No advantage shown. |
| **Instruction-conflict monitoring** (new) | H-054 (the later rule wins; a final-layer coordinate tracks which rule is active); H-036 (strength threshold). | A probe that reads *which of several conflicting instructions is currently active*, relevant to prompt-injection monitoring. | Generalisation from invented rules to real instruction conflicts. A competent model. | **Possibly real.** Little existing work reads the *active* instruction internally. Worth one cheap natural-prompt test, later. |

**Bottom line on applications:** none has enough evidence for a proof-of-concept today, except perhaps failure triage once M3 gives ground truth. I would not let any application steer the next two weeks.

## 8. The original question, reconsidered

The original question, "do different models share structure for representing the world, in different coordinates?", has proved to be several questions:
- geometric correspondence;
- decodability;
- functional transfer;
- causal equivalence.

These come apart in our data:
- Geometry was weakly predictive of function (Phase 1 R² ≈ 0 while transfer ≈ self-swap).
- Decodable information was unusable through injection (COM).
- Transferable components may just be large lexical-semantic ones (H-040).

**My proposed refinement:**

> *Which variables that models causally use are shared across independently trained models, and is that sharing explained by shared training data and vocabulary, or does it extend to variables the data never names?*

**Why this framing:**
- It keeps the original interest (shared structure).
- It forces causal criteria (*used* variables).
- It puts the biggest confound at the centre (shared data).
- It gives the non-lexical cases a privileged role: example-induced rules (RQ1), image-only encoders (line C, G3c), and models trained on synthetic worlds with disjoint vocabularies (RQ3). Those are where sharing would be *surprising*.

It is not a unified theory. It is a sorting rule that tells us which experiments are informative.

**Where this leaves your unification view:**
- Our data say nothing yet about whether "compatible structures spread and incompatible ones die out". Integration (section E of your brief) is our weakest area, and its main experiment (COM) failed for a measurement reason, not a theoretical one.
- Model organisms are the place to test it properly: train with interaction, merge, or distil between models with known latents and watch what survives. That comes after the RQ3 pilot works.

## 9. Strategy: what I'd prioritise, pause, and abandon

**On your proposed strategy** ("explore until one or more strong, independently supported findings, then consolidate"): the risk is that exploration in the current paradigm keeps producing *within-paradigm* strong findings that are never independent. The next experiments should therefore be selected for **independence and discrimination**, not for interest. Concretely:

**Prioritise (in order):**
1. **G3c's single confirm look:** running, pre-registered, cheap. Report it as is, whatever comes out. If it's genuine: one replication with a second icon set later. If it's stimulus-induced: mark H-033 refuted under this design and stop the line.
2. **RQ1 (adjudication):**
   - pre-registration first, with the S1–S4 sources and the battery above;
   - interchange as the primary readout; TOST for nulls; effect sizes with CIs;
   - dev on the current 3 models (val); then one look on test **and** on 2 new families.
   - Time: ~1–2 days CPU.
3. **M3 pilot (model organisms):**
   - one synthetic world with comparison and position latents;
   - 5 seeds × 2 conditions (shared vs disjoint vocabulary);
   - DAS/interchange alignment.
   - **Kill:** if models don't reach ≥ 90% held-out task accuracy in ≤ 2 CPU-hours each, or interchange can't find the known latent at ≥ 0.8 in ≥ 4/5 seeds, stop and record why.
4. **Evidence ledger and statistics retrofit (M4, M6):** recompute the headline numbers of H-071/H-073/H-074 as estimates with CIs and TOST, from existing run files. No new runs. This corrects how *past* results are stated.

**Pause:**
- all further line-A mechanism work: SS-3, criterion interaction, answer-token counterbalancing, H-049/067/068;
- conflict and capture lines;
- H-062/065;
- DP-1 scale-up;
- dashboard and UI features beyond keeping data current.

**Abandon (record as closed):**
- shared late selection stage search (H-075 line);
- single-state communication on discrete attributes (COM);
- adaptive computation and multi-model cooperation as goals.

**Decision rules for this period** (also in DECISIONS D-044):
- **Pre-registration:** no confirmatory claim without a dated pre-registration naming estimand, smallest effect of interest, CI method, multiplicity correction and the gate rules. Gates are frozen before val is looked at, and any later change makes the run exploratory.
- **Reporting:** report effect sizes with CIs alongside pass/fail; pass/fail never stands alone.
- **Wording:** "held-out" stays "held-out". "Replicated" requires a new generator written from a frozen specification, **and** at least one family not used in development.
- **When a prediction fails:** first write which hypothesis loses support, then whether to weaken, revise or abandon it, *before* designing a follow-up. A follow-up that preserves the original hypothesis needs a written reason why the failure was measurement, with evidence.
- **Stopping rule for line A:** if RQ1 finds concept injection (S3 ≈ S1 and S2 weak), line A is reframed as "contrastive rule vectors carry concept meaning". The criterion vocabulary is retired from REPORT, and no further mechanism work is done on it.

## 10. One thing I need from you (optional)

A truly independent stimulus generator for replication (M5) is best written by someone who hasn't seen ours. That could be you, a person you trust, or a fresh Claude session you start with only the written spec. I'll write the spec (`docs/replication_spec_rq1.md`) and freeze it. If you'd rather not, I'll write the generator myself from the frozen spec, and the report will say the replication is "same-author" rather than independent.
