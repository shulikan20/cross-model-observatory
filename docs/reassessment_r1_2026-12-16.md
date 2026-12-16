# Programme reassessment after the R1 intermediate results

*16 December 2026, late evening UTC. Written for the project owner.*

**Inputs:**
- `docs/intermediate_results_2026-12-16_r1.md`;
- the registry (`lab.db`, including status histories);
- `docs/research_programme_v2_2026-12-16.md` (rev. 2c);
- the summary of ChatGPT's strategic assessment, as given in the request.

**What is pending, and kept separate throughout:**
- R1-X-1b (GPT-2 replication of Chen et al.; running on the Mac);
- R1-X-1d (PPMI baseline for GPT-2; running in the container);
- the H-093 fresh-items test (queued).

**Method of this review.** I re-read the status history of every hypothesis named in the request rather than its headline status. Several headline statuses ("confirmed on held-out") predate controls that changed their meaning.

---

## 0. Short answer

1. **No positive cross-model case is currently established.** Every cross-model effect that has met the full control set has been explained by one of two things:
   - **information supplied by the tokens:** input embeddings, learned lexical geometry, or corpus co-occurrence statistics;
   - **generic susceptibility of the recipient's read-out:** arbitrary or wrong-variable directions move it too.

   Two map claims are still "donor-specific" against random-init networks (H-025, H-029). Neither has faced the lexical baselines that overturned similar claims (H-090, H-091, Chen). Until they do, they are untested, not positive.
2. **The late rule-difference transfer (H-037/H-038) should no longer be the primary positive case.** Three reasons:
   - random-init donors reach 0.61 of it (generic band);
   - it was never tested against an other-rule code or an embedding-only donor;
   - XS-1, its best-controlled descendant, failed exactly on the other-rule control.
3. **What *is* solid is mostly within-model, and it recurs across families.**
   - **Functional organisation inside models:**
     - the size criterion is a causally used variable, not reducible to a size concept (H-081; 5 families, independent stimuli);
     - the position code acts by operand position (H-070);
     - retrieved content is form-independent late in processing (H-041);
     - style and content dissociate (H-042).
   - **Same behaviour, different internal arrangement:** across training seeds of one architecture (H-089, exploratory but stable under the fp32 audit and on unseen seeds).
4. **Calibrated Correspondence is right as a measurement framework and as a near-term paper.** It is no longer convincing as a programme expected to *find* shared variables through maps.
   - The scientific question with the most support is narrower: **when independently trained networks implement the same function, is the internal organisation the same, and how can that be tested without relying on a fitted cross-model map?**
   - The cleanest place to start is where token information is controlled by construction: seeds of one architecture trained on the same data.
5. **Publication.** A methods paper on what cross-model activation transfer measures is defensible after two more cheap audits and one independent re-implementation. A discovery paper about shared representations is not in sight, and the programme should be honest about that.

---

## 1. Independent assessment of the current position

### 1.1 What the R1 evidence adds (established vs pending)

| finding | status | independence level |
|---|---|---|
| Chen et al. (Pythia): stitch fidelity reproduced; probe transfer's ranking preserved | **established** (stage 1 failed the accuracy criterion narrowly; the cause, an offset, is diagnosed) | faithful re-implementation of an external claim; one setting |
| Chen et al. (Pythia): embedding-only donor reaches 0.98 of trained AUC; PPMI-SVD (no network) 0.94; random-init 0.35 | **established, exploratory** (AUC chosen after the look; PPMI row pre-registered) | one setting, one implementation |
| Chen et al. on GPT-2 | **pending** (confirmatory, pre-registered) | second family, same implementation |
| Oozeer et al.: reproduced (1.0 / 0.82 / 0.98); noise removes the backdoor 0.82 as often, random-init source 0.88; trigger identity is carried | **established, pre-registered** | faithful reproduction, but the mapper was retrained (their checkpoint is not public) |
| XS-1 size code across 3 families: robustly specific 1/6 | **established, confirmatory** (H-092 refuted) | held-out items, one generator, 3 development families |
| XS-2 position code: apparent 3/6 | **established, confirmatory** (H-095 refuted) | same |
| H-093 OLMo ↔ SmolLM size-code specificity | **post hoc; pending** a fresh-items test | none yet |
| H-089 descriptor (same behaviour, read-out dependence 0.32–0.99 across seeds); coupling claim not supported | **observation on unseen seeds**, robust to fp32 | repeated seeds, one architecture family, one implementation |

### 1.2 What we may have been reading incorrectly

1. **"Donor-specific against random-init" was quietly treated as "learned and shared".**
   - It is neither. H-090, H-091 and Chen show the same pattern: a random-init floor can be beaten by *learned lexical geometry alone* (trained embeddings, or PPMI with no network at all).
   - "Trained > random-init" means only that something learned is involved. It does not show that the learned thing is processing, nor that it is shared.
   - Every "donor-specific" verdict from D-047 needs re-reading in this light (§3).
2. **"Failed transfer" was at risk of being read as "private".**
   - In XS-1/XS-2 each recipient's *own* code works (own E high). The failures come from the *baselines being too strong*, not the trained effect being absent.
   - The correct reading is "undetermined by this instrument", not "model-specific variable".
   - We have no positive evidence of privacy anywhere either.
3. **The count of confirmed hypotheses was read as accumulating evidence for a picture.**
   - The positive results that survive are a heterogeneous set of within-model observations from mostly one stimulus generator.
   - They are not facets of one theory, and I see no evidence connecting them (e.g. nothing links H-041's form-invariant band to H-081's criterion variable).
   - They should be presented as independent phenomena.
4. **Geometric convergence results (H-019, H-027) have never faced the lexical baselines.**
   - They were calibrated against random-init networks and permutation nulls (Gröger et al.). Those baselines were the ones the map claims also passed before H-090/H-091.
   - Their strongest competing explanation, that each model independently absorbs the same corpus statistics, is untested.
5. **H-089 is easy to over-read.** "Different read-out dependence at mid depth" can arise in three ways:
   - different algorithms;
   - the same algorithm placed at different depths;
   - the same algorithm with different redundancy, so that a single-site patch underestimates dependence.

   None of these has been distinguished yet.

### 1.3 The evidence in the six requested categories

**(1) Token-supplied or corpus-statistics correspondence.** *Strongest and most general finding.*
- H-090: at token-differing positions, an embedding donor beats the full trained network (0.74 vs 0.66).
- H-091: a steering vector is reproduced 1.34× by the trained embedding.
- H-024: label identity (generic).
- Chen: embedding 0.98, PPMI 0.94.
- Oozeer: trigger identity is what the map carries.
- Plausibly also part of H-034 (about 40% of its margin is reachable from token identity) and H-035.
- Independence: 3 families, 3 techniques (patching, steering, probe stitching), 1 external reproduction plus in-house audits; one implementation.

**(2) Generic architectural or intervention effects.** *Established.*
- Random-init donors reach 0.61 of H-037/H-038.
- Noise removes the Oozeer backdoor at 0.82 of transfer.
- XS-1/XS-2: other-rule codes and shuffled maps reach 0.2–0.8 of the effect when Qwen is involved.
- H-084: a single random seed is not a floor.
- Mechanistic hint, not yet tested: recipients whose read-out is low-rank respond to many directions (H-096, descriptive ρ = 0.51 on the data that generated it).

**(3) Learned information that is shared or functionally transferable.**
- *Nothing established.*
- **Candidates that survive random-init floors but are untested against lexical floors:**
  - H-025: the late answer state across families, random 0.04 vs trained 0.44. The answer is a token, so the output-side lexical floor (the answer token's unembedding or embedding) is the obvious rival.
  - H-029: the operator state within Qwen, 0.00 vs 0.34. Same family and tokenizer.
- **H-093:** post hoc.
- **H-031:** intermediate (0.05 vs 0.14), absent on 7 of 8 new rule kinds.
- **H-057** (rule codes generalise across wordings) is *within-model*; it moves no state between models.

**(4) Learned information that appears model-specific.**
- *No result supports this category*; see §1.2(2).
- The nearest are structural differences between models in where things happen:
  - H-067: SmolLM has the attention/MLP roles swapped relative to Qwen;
  - Qwen's distinctive read-out susceptibility.

  These are differences in organisation, not private variables.

**(5) Similar behaviour, different internal organisation.**
- H-089 across seeds: same greater-than behaviour, read-out dependence 0.32–0.99.
- H-067 across families: select-then-compute ordered in 5/8 cells, roles swapped in SmolLM.
- Both are real observations, and neither distinguishes "different algorithm" from "same algorithm, different placement or redundancy".

**(6) Inconclusive because the instrument cannot discriminate.**
- Any pooled-probe transfer on lexical tasks (D-057).
- Any map-based transfer at token-differing positions (H-090).
- Any map-based transfer into a low-rank recipient read-out without other-variable controls. This covers H-037/H-038 and, in hindsight, much of line A's cross-model work.
- Vision–language geometry (H-027) until the lexical baseline is run.

---

## 2. Reconsidering ChatGPT's assessment, point by point

| ChatGPT's point | my assessment now |
|---|---|
| Calibrated Correspondence should be the main programme | **Partly.** It is the right *framework* and the right *first paper*. As a discovery programme it has produced only apparent cases. Reframe it (§4): the calibration framework becomes the deliverable; the discovery question moves to functional equivalence measured without depending on maps. |
| Separate transfer from token identity, corpus statistics, architecture and map effects | **Fully agree, and the evidence now shows this is the main result, not a preliminary hygiene step.** Add two items it did not name: output-side token identity (answer and unembedding vectors) and recipient read-out susceptibility (other-variable codes). |
| The late rule-difference transfer is the strongest positive candidate | **No longer defensible** (§3.1). It is generic against random-init donors (0.61), was never controlled for other-rule codes or embedding donors, and its best-controlled successor (XS-1) failed. It is not *refuted* as a measurement: trained donors add about +0.4, and that increment has never been decomposed. But it cannot carry the programme. |
| Selection / computation / retrieval / expression might give a deeper account of functional organisation | **Interesting but premature as a theory.** The pieces (H-064/H-067/H-068, H-041/H-042/H-065) are within-model, mostly Qwen-led. H-067 failed its stated criterion and SmolLM reverses the roles. They do not yet compose into one account; treat them as separate phenomena. They are relevant to the functional-equivalence question as *examples of organisation that differs*, not as a theory. |
| A methods paper on what cross-model activation transfer measures is the most immediate publication opportunity | **Agree; it is stronger than when ChatGPT wrote this.** It now has two external reproductions with informative baselines and a three-technique pattern. The minimum package is in §6. |
| The broader ambition: how independently trained networks construct and use learned information, and which variables become functionally equivalent | **Agree with the ambition. Disagree that maps are the way to measure it.** "Functionally equivalent" should be defined by causal role within each model, compared across models, with maps as one optional instrument. |

---

## 3. Reassessment of the strongest earlier findings

Ranked by how defensible and how interesting they are now. The ranking is mine. The number of positive hypotheses in an area is not used as evidence.

| rank | finding | establishes | does not establish | strongest competing explanation | next decisive test |
|---|---|---|---|---|---|
| 1 | **H-081 / H-071 / H-073 / H-070**: size and position criteria as causally used variables | Within each of up to 5 families (Qwen, SmolLM, OLMo; held-out Falcon3, Gemma-2; Llama only on one stimulus set), a rule code acts as a size criterion over candidates present, is not an injected size concept, and is dissociable from a position code that acts by operand position. Partly tested on independently written stimuli. | Any cross-model sharing (XS-1: not specific). That it is one variable rather than a bundle of heuristics (Nikankin et al.). | Output-space or heuristic accounts: the code biases toward larger tokens without representing "criterion". H-070's order split argues against a pure output account for position. | Within-model DAS identification (necessity, sufficiency, counterfactual consistency on two downstream uses), then compare *causal-role profiles* across families (§5, E5). Not another map transfer. |
| 2 | **H-089**: same behaviour, different read-out dependence across seeds | On 12 unseen PolyPythia seeds, read-out dependence on the year token at mid depth spans 0.32–0.99 among 410M seeds with similar behaviour. Stable under fp32. | Different *algorithms*. Coupling with identity retention (not supported). | Same algorithm with depth shift, or redundancy (several routes, one dominant per seed). | E3 (§5): depth-matched vs causally matched cross-seed interchange, plus redundancy ablations. |
| 3 | **H-041 / H-042 / H-065**: retrieved content form-invariant late; style and content dissociable; language-specific copy at the last retrieval step | Within 3 families, functional patching dissociations with held-out contents. | A shared mechanism across families (each tested separately). That "form-invariant content" is more than the answer entity, which is trivially form-invariant once computed. | Output-space: at depth 0.9 the patched state mostly encodes the next token. | A layer sweep relating form-invariance to answer-token logit-lens content; only worth doing if this line becomes part of the functional-equivalence study. Otherwise archive with a summary. |
| 4 | **H-019**: models grow more alike over training (Pythia, OLMo) | CKA with references rises 0.26 → 0.73 over training in two independently trained families, while the embedding is still near its random init. | That the shared structure is more than corpus statistics absorbed by each model. | R_stats: both models converge on the same co-occurrence structure. | E2 (§5): partial CKA controlling a PPMI-SVD reference for the same stimuli, over checkpoints. Cheap, on cached states. |
| 5 | **H-027 / H-028** (H-033 refuted): vision encoders without text share class-level structure with LMs; flags much less | Partial RSA 0.30–0.43 over random-ViT baselines in 10/10 cells; survives Gröger-style calibration. Flags near floor; CLIP recovers more. | That the LM side reflects more than word statistics of class names. | LM-side similarity = co-occurrence similarity of names, which correlates with visual category. | Same as E2: partial out a PPMI-SVD RDM of class names. One cheap analysis. |
| 6 | **H-025** (not on the request list, but the strongest remaining cross-family map claim) | Late answer state moves another family's model nearly as much as its own (ratio 1.01). Random-init 0.04 vs 0.44. | Learned processing beyond the answer's identity. | Output-side token identity: the state ≈ the answer token's direction. | E1: an answer-token unembedding and embedding donor through the same map. |
| 7 | **H-029**: operator state stitched within Qwen | Random-init 0.00 vs 0.34; rest-position part 0.245. | Cross-family; beyond lexical geometry (same tokenizer and data family). | Learned embedding geometry shared within a family. | E1: embedding-only donor. |
| 8 | **H-064 / H-067 / H-068**: selection and computation in different bands | In Qwen, attention b4 restores the rule and MLP b6 carries the result (sufficient and largely necessary). | A family-general architecture: 5/8 cells, SmolLM swaps roles. | Band labels track where operand information mixes, not modular stages. | None now: archive with a closing summary. They are evidence for "organisation differs" (category 5). |
| 9 | **H-037 / H-038**: late rule difference via a difference-fitted map | The effect numbers (diff 0.84–0.86 vs random direction 0.13–0.14). | Rule-specific shared content: random-init 0.61; no other-code or embedding control. | Generic contrast direction into a low-rank read-out, plus wrong-variable learned directions (as XS-1 shows). | Optional: re-run with the XS-1 control set. The likely result is predictable from XS-1. Pause; do not spend before E1–E3. |
| 10 | **H-031**: digested operator across families | Intermediate (0.05 vs 0.14) on its own rules. | Generality (absent on 7/8 new rule kinds). | Generic. | None; archive. |
| — | **H-070** (included in rank 1); **H-081** as a *cross-model* candidate | — | — | — | Depends on H-093 and E5. |

**Treatment of H-037/H-038 versus XS-1/XS-2.** The two are different experiments, and XS-1's refutation does not refute H-038's effect. But the implication is direct. XS-1 used the same map type (fitted on other rules' twin differences), the same models and a stronger control set. The control that broke it was the one H-038 never had: a *different variable's* learned code through the same map. The burden is on H-038 to show it would survive that control, and nothing currently suggests it would.

---

## 4. Revised central question and programme identity

**Recommendation: narrow and split.** Do not build an umbrella.

**Line 1 (deliverable now): calibration of cross-model correspondence evidence.**
- *Question:* what does cross-model activation transfer measure, and how much remains once token-supplied information (input and output side), architecture, map and recipient susceptibility are accounted for?
- This is essentially Calibrated Correspondence with the discovery ambition removed.
- It is nearly complete and has a clear endpoint.

**Line 2 (the scientific question going forward): functional equivalence and internal organisation.**
- *Question:* when independently trained networks implement the same function, do they organise it the same way internally, and what kind of difference is it: a different algorithm, the same algorithm at a different place, or the same algorithm with different redundancy?
- *Why this and not "shared variables":*
  1. It follows from what actually survived: within-model variables recur across families (H-081), and organisation visibly differs across seeds and families (H-089, H-067).
  2. It can be measured by within-model causal identification, then comparison of causal roles. It does not depend on cross-model maps, the instrument Line 1 shows to be unreliable.
  3. It has a clean starting point where token information is *controlled by construction*: seeds of one architecture trained on the same data (PolyPythia). Lexical baselines are identical across seeds there, so any difference is learned organisation.
  4. Both outcomes are informative. "Same algorithm, different placement" supports a convergence picture at the level of function. "Different algorithms" is evidence that identical training produces genuinely different solutions.

**The owner's working hypothesis, restated measurably.** "Stable structures that do not depend on one model" becomes: do independently trained networks converge on the same causal variables and algorithms for the same function, regardless of where or in which coordinates they place them? That is closer to the original intuition than map transfer ever was, and it does not presuppose an answer.

**What I explicitly do not recommend:**
- keeping "which variables are functionally shared across models" as the central question while the only working instrument is unreliable;
- building a selection / computation / retrieval / expression theory now;
- returning to integration or emergence.

---

## 5. Next experiments, ranked

R1's pending items finish first: GPT-2 (R1-X-1b and 1d) and H-093. They are already running and do not compete for resources.

### E1. Lexical audit of the two surviving "donor-specific" map claims (H-025, H-029)

| | |
|---|---|
| **Question** | Does any cross-model transfer we have measured survive input- and output-side token-identity baselines? |
| **Hypotheses** | (a) Learned processing is transferred: trained ≫ all floors. (b) Token identity: the answer-token direction (H-025) or embedding geometry (H-029) reproduces most of it. |
| **Key contrast** | Trained donor state vs, through the same map: the donor's trained input embedding at the same positions; the answer token's unembedding row (H-025); the donor's own state for a *different* answer (other-content code). |
| **Controls** | ≥ 3 random-init seeds (existing); shuffled-pair map; norm matching; layer selection on val, test read once (D-048). |
| **Models** | The original ones (Qwen 0.5B/1.5B/3B, SmolLM-1.7B, OLMo-1B); existing scripts and caches. |
| **Supports (a)** | Trained minus every floor, CI > 0, ratio ≤ 0.3 on the grid. |
| **Supports (b) / weakens (a)** | Any lexical floor ≥ 0.5 × trained. |
| **Why first** | Cheap (existing pipelines, about a day of Mac time). It decides whether the lab has *any* positive cross-model case. It completes Line 1's evidence table. |

### E2. Corpus-statistics baseline for the convergence results (H-019, H-027)

| | |
|---|---|
| **Question** | Is "models grow alike over training" (and "vision and language share class structure") more than independent absorption of the same co-occurrence statistics? |
| **Hypotheses** | (a) Shared learned structure beyond corpus statistics. (b) Each model converges on PPMI-like structure, so cross-model similarity is mediated by it. |
| **Key contrast** | Cross-model CKA/RSA vs the same measure partialled on a PPMI-SVD representation of the same stimuli (and, for H-019, the trajectory of CKA(model, PPMI) over checkpoints). |
| **Controls** | Random-init references (existing); permutation calibration (existing); PPMI at 2 window sizes and 2 ranks, so the baseline is not tuned to win or lose. |
| **Models** | Cached Pythia, OLMo and vision states; no new forward passes beyond PPMI. |
| **Supports (a)** | Partial similarity stays ≥ 0.5 of raw, and the training rise persists after partialling. |
| **Supports (b)** | Partial falls below 0.3 of raw, or the rise tracks CKA(model, PPMI). |
| **Why second** | Very cheap (cache-based, container). It could invalidate or validate the two most cited "structure" results with one analysis. It also tests whether D-057 generalises from transfer to geometry. |

### E3. Same function, different organisation: what kind of difference? (H-089 follow-up; core of Line 2)

| | |
|---|---|
| **Question** | When seeds of one architecture reach the same greater-than behaviour with different read-out dependence, do they run different algorithms, the same algorithm at different depths, or the same algorithm with different redundancy? |
| **Hypotheses** | (a) Different algorithms. (b) Depth-shifted same algorithm. (c) Same algorithm, different redundancy: a single-site patch misses parallel routes. |
| **Key contrast** | For pairs of high- and low-dependence 410M seeds: (1) cross-seed interchange of the year variable at *matched depth* vs at *causally matched sites* (the layer where each seed's own patch has equal effect); (2) multi-site vs single-site ablation (redundancy test); (3) fine-grained behavioural profiles: error pattern over year pairs, out-of-distribution centuries, distractor contexts. |
| **Controls** | Sham and norm-matched noise; random-init seeds of the same architecture for the interchange; the same-seed different-context baseline; ≥ 3 seeds per group; layer and site selection on val. |
| **Models** | PolyPythia 160M/410M seeds (already used; same tokenizer and data, so lexical floors are equal across seeds by construction). CPU/Mac feasible. |
| **Supports (b)** | Causally matched interchange ≫ depth-matched, and behavioural profiles match. |
| **Supports (c)** | Multi-site ablation equalises dependence across seeds. |
| **Supports (a)** | Neither matching restores the effect, *and* behavioural profiles diverge on OOD items. |
| **Weakens the line** | All three fail to separate (the instrument cannot tell). Report that and stop. |
| **Why this** | It is the one experiment that studies functional equivalence vs organisation with token information controlled. The question is current and under-studied (Kim et al. and Tigges et al. study timing and stability, not cross-seed algorithm identity). |

### E4. Recipient susceptibility as the explanation for "apparent" transfers (H-096, proper test)

| | |
|---|---|
| **Question** | Is the "apparent" class predicted by a property of the recipient alone: how strongly its read-out responds to off-target directions, measured with no donor? |
| **Hypotheses** | (a) Susceptibility predicts the strength of the strongest baseline per cell. (b) Apparent cases depend on the donor/map combination, not on the recipient. |
| **Key contrast** | A donor-free susceptibility index per recipient × rule (response to norm-matched random directions inside the recipient's own read-out subspace, plus its own other-rule code) vs the baseline ratios in XS-1/XS-2 cells *and* in new cells not used to form H-096 (H-093's fresh run and E1's cells). |
| **Controls** | The index computed on separate items from those scored; a pre-registered rank-correlation threshold. |
| **Models** | Existing families. Mostly cached states plus small runs. |
| **Supports (a)** | ρ ≥ 0.5 on the new cells. |
| **Falsifies (a)** | ρ < 0.2. |
| **Why** | It turns Line 1 from a list of failures into an explanation: what transfer measures = donor-side information × recipient susceptibility. It is cheap. |

### E5 (conditional). Causal-role comparison of the size criterion across families, without a cross-model map

| | |
|---|---|
| **Run only if** | H-093 holds on fresh items, or E3 shows causal-site matching works. |
| **Question** | Do different families' size criteria play the same causal role? This is tested by role profiles, not by moving vectors. |
| **Design** | DAS within each model. Each criterion variable's effect on a fixed battery of downstream uses (numbers, two-digit, animals, ties, first/second rules), compared as profiles across families, against random-subspace and untrained-DAS floors. |
| **Why conditional** | Expensive relative to E1–E4, and only meaningful if there is a reason to expect equivalence. |

**Why this order:**
- E1 and E2 are cheap audits that could *remove* our remaining positive claims. Running them first prevents building on sand.
- E3 is the most valuable new science and the reason to continue past the methods paper.
- E4 strengthens the paper.
- E5 waits for a reason.

---

## 6. Keep / pause / archive

| decision | items |
|---|---|
| **Finish first** | R1-X-1b and 1d (GPT-2); the H-093 fresh test; E1; E2. Write the R1 classification table. |
| **Continue** | Line 1 (calibration); `lab/floors.py`; the R1-X external reproductions (2 done; no third unless the selection rule yields one cheaply); E3 as the start of Line 2; E4. |
| **Pause** | H-037/H-038 re-testing (predictable from XS-1; revisit only if E1 finds a surviving positive case); R2 in its current form (independent confirmation of an advanced candidate: none exists yet, so R2's machinery is repurposed for validating Line 1 instead); R3/DAS cross-model (becomes E5, conditional). |
| **Archive with a closing summary** | H-064/H-067/H-068 (band mechanics); H-031; line A cross-model claims (statuses kept, readings updated); vision line after E2 (H-027/H-028 kept as results with the lexical caveat; H-033 refuted); H-041/H-042/H-065 unless Line 2 adopts them; organisms (code kept). |
| **H-086** | **Stays in reserve.** E3 uses the same PolyPythia assets and task. If E3 finds "same algorithm, different placement", the formation question ("when does each seed commit to its placement?") is the natural reopening. That reopening condition is concrete. |
| **Cloud compute** | **Not justified.** E1–E4 run on CPU/Mac at ≤ 1.5B (E3 at ≤ 410M). The only foreseeable case is Line 1's held-out-family validation at 2–3B, which also fits the Mac. **Practical constraint:** the Mac reported about 0 GB free when it attached tonight. Disk space, not compute, may become the limiting resource. |
| **Programme document** | **Revise** (rev. 3; §8). The current document's central question and R2/R3 path assume a discovery that R1 has not produced. |

---

## 7. Publication strategy

### Methods paper (defensible, conditional on E1 and an independent re-implementation)

**Working title:** *What does cross-model activation transfer measure? Token-supplied information, recipient susceptibility, and a small learned residual.*

**Contribution:**
1. A baseline ladder with a fairness protocol:
   - random embedding;
   - trained embedding;
   - corpus statistics (PPMI);
   - random-init seeds;
   - shuffled maps;
   - other-variable codes;
   - recipient susceptibility.
2. Applied across three techniques (activation patching via maps, steering-vector transfer, probe stitching) and five-plus families, in 0.07–3B models.
3. Two faithful external reproductions:
   - Chen et al. (pending the GPT-2 confirmation);
   - Oozeer et al.
4. The finding that in every case examined, the effect is explained by token identity or generic recipient susceptibility, with any donor-specific learned residual small or absent (E1 decides which).
5. Released code (`lab/floors.py`) and a checklist.

**Minimum convincing package:**
- R1-X-1 (Pythia and GPT-2) and R1-X-2;
- in-house audits (H-024, H-038, H-090, H-091, XS-1, XS-2);
- E1, so the claim covers the strongest in-house cases rather than the weakest;
- E4, for an explanatory rather than descriptive account;
- an independent re-implementation of the baseline pipeline, written from a frozen spec by a separate agent session without access to `lab/`, reproducing the headline ratios;
- bootstrap CIs over items × seeds and the threshold grid throughout.

**Main limitations, to be stated in the paper:**
- small models;
- mostly lexical or templated tasks;
- an external sample of two, chosen by a written rule (not a survey of the field);
- the Oozeer mapper retrained rather than taken from the authors;
- one research group;
- AUC adopted after the first look in R1-X-1;
- the PPMI baseline built from a modest corpus sample.

**Independent validation needed before submission:**
- the independent re-implementation above;
- one never-used family (Granite, Phi-2 or Danube2) for at least two of the audits;
- ideally, contact with the original authors about the reproductions.

**Venue:** TMLR or a workshop on interpretability methods. A main-track claim would need the learned-residual question (E1) to come out cleanly either way.

### What this paper is not

It is not a result about shared representations. It is a result about an instrument. A discovery paper would need a Line 2 result: E3 showing a clean answer about algorithm identity across seeds, then a cross-family extension. That is months away at best and may not come. The programme should be content if Line 1 is its main output.

---

## 8. Proposed revision of `research_programme_v2_2026-12-16.md` (rev. 3)

Proposed, not yet applied. You are comparing this with ChatGPT's assessment, so I will not rewrite the programme document until you have read it. The experiment order in §5 is within my remit and starts now with E2 (container) and E1 (Mac, queued after the running jobs).

| section | change | reason |
|---|---|---|
| Bottom line | Add: "R1 interim: no cross-model case survives the full baseline set; two external reproductions confirm the pattern." Replace "H-081 is the strongest current candidate" with "H-081 is the strongest *within-model* result; its cross-model sharing is untested by any reliable instrument." | Evidence (§1). |
| §1.2 tiers | Move H-025 and H-029 from "stands" to "random-init-specific, lexical baselines untested". Move H-037/H-038 to "generic; other-variable control never run; best-controlled successor (XS-1) failed". Add H-019 and H-027: "calibrated against random-init and permutation only". | §1.2(1), §1.2(4). |
| §3.1 central question | Replace with the two lines of §4: Line 1, calibration (deliverable); Line 2, functional equivalence and internal organisation (science). Remove "an alignment fitted without V's labels lets one model's value of V set the other's" as the *definition* of shared. Keep it as one instrument with stated failure modes. | Maps are an unreliable instrument (§1.3(6)). |
| §3.1 classes | Add "undetermined by instrument" as the default for failed transfers. "Learned but private" requires positive evidence (e.g. a failed role comparison with a working instrument), not just failed transfer. | §1.2(2). |
| §4 baseline table | Add R_token-out (the answer token's unembedding or embedding through the same map) and R_other (a different variable's learned code through the same map). Make R_recipient operational as a donor-free susceptibility index (E4). R_stats is already required (D-057). | Lessons from XS-1, Oozeer and H-025. |
| §6 R1 | Add E1 and E2 as required R1 completions. | §5. |
| §6 R2 | Repurpose: if no candidate advances, R2's independence machinery (frozen spec, separate implementation, never-used family) validates Line 1's headline audits. | No candidate exists. |
| §6 R3 | Becomes E5 (conditional causal-role comparison) and is preceded by E3 (cross-seed functional equivalence). | §4–5. |
| §3.2 reserve | Add the E3-linked reopening condition for H-086. | §6. |
| §8 publication | Replace with §7. Keep the rule that a findings paper requires independent confirmation. | §7. |
| §9 archive list | Add H-064/H-067/H-068, H-031, line-A cross-model readings, H-041/H-042/H-065 (unless adopted by Line 2), vision after E2. | §6. |
| New §: what we got wrong | Record §1.2 explicitly (random-init-specific ≠ learned-shared; failed transfer ≠ private; counts ≠ coherence; geometry lacked lexical baselines). | So that the record shows the correction, not just the new plan. |
