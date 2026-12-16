# Research Direction Review: from exploration to one programme

*16 December 2026. Written for the project owner. Decision record: D-050. **Revised 16 December (rev. 2, D-051)** after the owner's review. The revision log is at the end. Sections 1, 2, 5 and the appendix keep their original text; sections 3, 4 and 6–10 are rewritten.*

**Basis for this review:**
- `lab.db`: 90 hypotheses and 155 runs;
- `docs/evidence_ledger.md`, `FINDINGS.md` and `REPORT.md`;
- the E3/E3b result files;
- my own literature search, with primary sources checked on 16 December.

I read ChatGPT's proposal and treated it as one more input. Where I agree with it, I say so and give my own reason. Where I disagree, I explain why.

**Bottom line (rev. 2):**
1. The project's most defensible result is a **measurement correction**, not a discovery about shared world-structure. Much of what looked like cross-model "shared representation" in our transfer experiments is reproduced by untrained networks or by token identity. Two newer results confirm this:
   - **H-091:** a steering vector's transfer is fully reproduced by the donor's trained embedding table.
   - **R4:** H-086's format timing is shared with number words, so it is not task-specific.
2. **The scientific object is learned computational variables, not transfer.** Classify each candidate variable as:
   - functionally shared across independently trained models;
   - learned but private;
   - only apparently similar, because token identity, corpus statistics, architecture, or the alignment map and recipient explain it.

   Transfer is one measurement technique among several.
3. **H-081** (the size criterion) is the strongest current candidate. It is causally used *within* each of several families; its cross-model sharing is untested. It is not the destination. The programme is designed so that "no convincing shared variable" is a legitimate, reportable outcome.
4. **H-086 stays in reserve.**
5. **Stop:**
   - new rule-code mechanism hypotheses;
   - integration and emergence;
   - vision and affect;
   - nature/convention as a headline;
   - UI growth.
6. **Papers are conditional on what the gates find**, not on finishing a stage. Timings in this document are rough guesses, not plans.

The guiding order is unchanged: **discover first, explain second, exploit third.**

---

## 1. Independent assessment of the evidence

### 1.1 How to count

The registry says:
- 3 replicated;
- 30 confirmed on held-out;
- 17 supported.

Those counts overstate the independent evidence. Two facts matter more than the counts.

**Lines, not hypotheses.**
- The ledger groups the 44 confirmed or supported hypotheses into 7 lines.
- Within a line, results share models, the stimulus generator and the intervention code. Line A (in-context rule codes) alone holds 43%.
- Inside a line, a held-out confirmation means new items from the same generator, scored by the same script, on the same 3–4 models. Five such confirmations are closer to one result tested five ways than to five results.

**The registry's "replicated" contradicts the ledger's own definition.**
- The ledger (D-044) defines replicated as "a new generator written from a frozen specification, **and** a model family not used in development".
- By that definition nothing is replicated, H-086 included. H-086's "replication" means new *training seeds*: the same code, the same family, the same task and the same stimuli.
- The label should change to "replicated across training seeds" (§10, action 1).

### 1.2 Evidence tiers

| tier | what it means | members | comment |
|---|---|---|---|
| **T1: an external result reproduced by us** | someone else's finding, reproduced with our own code | H-001 (Plato's Key rotation transfer) | The most independent result we hold, because the claim and the original implementation are not ours. It is also not our finding. |
| **T1′: repeated across independent training runs, one implementation** | the effect recurs in separately trained networks | H-086 (8 Pythia runs, 2 sizes); H-019 (Pythia vs OLMo grow alike over training) | This is real robustness to training randomness. It is not robustness to our code, task or stimuli. H-019 uses two independently trained families, which is better. |
| **T2: held out, several families, one generator** | new items and several model families, same generator and scorer | H-057 (one rule code across wordings: 7 models, 4 families); H-041 (form-invariant band, 3 families); H-025 (answer state crosses families with same-format maps); H-071; H-081 | **H-081 is the only result tested on independently written stimuli (Llama-3.2-3B set). That makes it our best-qualified "discovery-type" result.** |
| **T3: one model or one family** | the effect is shown in a single model or family | H-051 (Qwen only); H-029 (within Qwen); H-059 (Qwen-1.5B); H-074 (only Qwen-1.5B passes the gate); H-046 (held-out models 1/4); H-087/H-088 (Pythia only) | These are interesting leads, not results about language models in general. |
| **Weakened or invalidated by controls** | a control we added later explains much of the effect | H-024, H-037, H-038 (**generic**: random-init donors reproduce them); H-020 (its cross-model part is the H-024 mechanism); H-031, H-034, H-035 (**intermediate**: random donors reach 0.35–0.8 of the trained effect); H-033 (failed calibration); H-082 (downgraded); H-023 (reversed: the map, not the source, was the limit); H-085 (untestable) | **This is the most important row.** Across the 10 map-based cross-model claims audited, none was cleanly donor-specific. 4 were generic, 3 were intermediate, and the rest are untested. H-090 explains why: at token-differing positions, a donor made of *embeddings only* transfers 0.74, more than the full trained network (0.66). |
| **Exploratory, under-tested but interesting** | a pattern seen but not yet tested properly | H-089 (seeds reach the same behaviour with read-outs at different depths, 0.29–0.94); H-072 (model-specific residuals); H-076/H-077; H-002 | H-089 is the most interesting of these. It is "same function, different internal route" seen directly. It is also the cheapest to test, and that test is running now. |

### 1.3 What the project has actually learned (plain statements)

1. **Information is cheap.** Linear readouts, transplants and maps easily find information that any network carries, trained or not, because it comes with the token. The phase-1 lesson "the subject token carries identity" generalises. The identity of the input token is the dominant thing that crosses between models.
2. **Organisation is learned, and that is where the real signal is.**
   - Results that survive floors involve *computed* variables: the digested operator (H-031, intermediate), the size criterion (H-081, H-071) and the retrieved object (H-034, intermediate). *[Correction, rev. 2b: H-081 and H-071 are within-model results that recur across families. Each family's own size code was tested in that family; no cross-model transfer of the size code has been measured, and no baseline has been applied to it. See §3.1.]* Variables that are mere labels (H-024) do not survive.
   - Over training (E3), token identity is readable at step 0. A graded magnitude format appears early, and behaviour comes later.
3. **Causal transfer through a fitted linear map is a weak test of shared structure.**
   - A map fitted on enough data reproduces token identity from any donor.
   - A recipient whose decision is read off a few dominant directions can be steered by almost any input carrying the right contrast (H-084).
   - This is a methodological finding about the field's tools, not only about our experiments.
4. **Text beats latent for discrete content** (H-010, H-005, the communication line). This is consistent and boring, which makes it believable.
5. **Several earlier "mechanism" stories were artefacts of our own measurement:**
   - the best-of-4 layer maximum (D-048);
   - single-seed random floors (H-084);
   - map coverage (H-020/H-029, H-023).

   The habit of auditing is the project's strongest asset.

### 1.4 What I think is wrong with the current direction

- **Breadth beyond the evidence base.** There are 7 lines, plus organisms, plus a UI. No line has an independent replication. The programme grew faster than its controls did.
- **The working hypothesis shaped the measurements.**
  - Most experiments asked "does X transfer?"
  - Few asked "what is the cheapest thing that would also make X transfer?"
  - When we started asking the second question (D-047), the answer was often "almost anything".
  - The original direction was not wrong to look for shared structure. It was wrong to treat a successful transfer as evidence of shared structure.
- **H-086 is weaker than its status suggests.** Details in §2.4 and §6, R4. In brief:
  - "use" (M5) is defined only once behaviour exists, so "format before use" is really "format before behaviour";
  - t_format = 512 is identical in all 8 runs and both sizes, which is what a generic early-training event would produce;
  - the task-specificity control from Kim, Raj & Vosoughi (NeurIPS 2026) has not been run.

---

## 2. Literature review

**Method:**
- I searched the 2025–2026 literature and checked abstracts on arXiv, NeurIPS or OpenReview pages on 16 December 2026.
- Items marked *(memory)* are well-known older works I did not re-check today.
- Where ChatGPT's citations were wrong, I say so.

### 2.1 Directly overlapping work (verified)

| work | what it shows | overlap with us |
|---|---|---|
| **Kim, Raj & Vosoughi, "Internal Before Behaviour? Controls for Comparing Language Model Training Dynamics", NeurIPS 2026 (poster, Hall C1 #A1120)** | Across 5 tasks and 29 Pythia/PolyPythia runs, internal thresholds usually come before task scores. But in a balanced subset, **a task-reassignment test keeps 112 of 120 leads even when every internal curve is paired with the wrong task**. **A fixed step-64 alarm** precedes the score midpoint as often as an internal alarm does (137/140). Changing the checkpoint grid reverses abruptness ratios. | **Direct hit on H-086** (same model suite, same "internal before behaviour" claim). ChatGPT cited this as "Inside Emergence: Structure-Behaviour Gaps in Language Model Training". That title does not exist; the authors and venue match this paper. Our E3/E3b has none of their controls. |
| **He, Shen, Iacob, Jovanovic, Qiu & Lane, "Learning to Read Out: Unembedding Dynamics in Language Model Pretraining", arXiv 2610.21025, NeurIPS 2026** | Hidden states encode task information before the model's own readout expresses it. The readout reorganises in a narrow window, **0.4–1.1% of Pythia pretraining** (about steps 570–1570). Raising the readout's learning rate closes the gap. | Gives an existing explanation (readout lag) for "format before behaviour". Our step 512 sits just before their window, and our drift reorganisation (H-088, steps 512→1000) falls inside it. |
| **Wang, Mallina, Belkin & Warstadt, "Geometrically Disentangling Concept Learning from the Language Modeling Loss", arXiv 2611.18933, NeurIPS 2026** | "Concept energy": concept learning measured as the alignment of a concept subspace with the loss AGOP, separable from loss decrease. | A competing, better-founded way to measure "organisation is learned". |
| **Tigges et al., "LLM Circuit Analyses Are Consistent Across Training and Scale", NeurIPS 2024** | Tracks the **greater-than** circuit across Pythia checkpoints. Induction heads appear at about 2×10⁹ tokens; greater-than and successor heads follow soon after; the algorithm is stable across scale. | **Our E3 behaviour timing (steps 2000–4000) is already known** for the same task and the same models. What is new in E3 is only the format/identity measures and the M5 rank-1 test. |
| **Ge et al., "Evolution of Concepts in Language Model Pre-Training", ICLR 2026** | Crosscoders across checkpoints: features emerge, rotate and degenerate. | Overlaps the drift analysis (H-088). |
| **"The Emergence and Sparsification of a Syntactic Circuit", arXiv 2610.33299** | Tracks the subject–verb agreement circuit over Pythia-1B training. | The same genre as T. |
| **"Symmetry in language statistics shapes the geometry of model representations", arXiv 2602.15029** | **Historical years form a smooth 1-D manifold** because their co-occurrence statistics are translation-symmetric. The geometry survives deleting the direct co-occurrences, and word-embedding models reproduce it analytically. | **A strong rival explanation for our "format"**: the magnitude format of years may be a cheap consequence of corpus statistics, the formation counterpart of token identity. A corpus-statistics floor is required. |
| **"Geometry of Ordinal Representations in Language Models", arXiv 2607.04167** | Ordinal 1-D manifolds appear when the variable is computable locally from token identity, not when it needs integration across positions. | The same theme as H-090: what comes free from token identity looks like structure. |
| **Park et al., "Emergence of Hidden Capabilities", NeurIPS 2024 spotlight** | In concept space, capabilities exist latently (reachable by intervention) before ordinary prompting shows them. | Prior art for "capability before behaviour", stronger than ours because it is interventional. |
| **Barak et al., "Hidden Progress in Deep Learning", NeurIPS 2022** | SGD makes continual progress invisible to loss before abrupt learning. | Classic prior art for hidden progress. |
| **Gurnee & Tegmark, "Language Models Represent Space and Time", ICLR 2024** | Linear representations of years (and places) in Llama-2. | Year representations are known; our magnitude format is not new as a representation. |
| **Engels et al., "Not All Language Model Features Are One-Dimensionally Linear", arXiv 2405.14860** | Circular features (days, months) used causally in modular tasks. | Methods for multi-dimensional formats. Our 1-D ridge probe may under-measure. |
| **Merullo, Eickhoff & Pavlick, "Circuit Component Reuse Across Tasks", ICLR 2024** | Circuit components are reused across tasks. | Supports the "recruitment" reading of format-before-behaviour (R2 in §6). |

### 2.2 Cross-model correspondence and transfer (verified earlier in this session)

| work | relevance |
|---|---|
| Huh et al., Platonic Representation Hypothesis, ICML 2024 *(memory)* | The headline claim that our original direction echoes: representations converge with scale. |
| **Gröger et al. 2026 (PRH confounds)** | Shows similarity metrics behind convergence claims are confounded. This is the geometric counterpart of our causal-floor result. |
| **Chen et al., NeurIPS 2025 (affine stitching / steering-vector transfer between LMs)** | A published claim that steering vectors and features transfer across models through affine maps. **Our V-1 audit tests exactly this with untrained donors** (val running: trained donor ratio 0.35, random direction 0.009; random-init donors pending). |
| **Thasarathan et al. 2026 (cross-model circuits)** | Universal or shared circuits across models. The same need for floors applies. |
| Csiszárik et al. 2021; Bansal et al. 2021 *(memory)* | Stitching success ≠ representational similarity. **Already known in principle. Our contribution is narrower**: applying multi-seed untrained, embedding-only and corpus floors to *causal patching and transplant* claims in LMs. |
| **Zhong & Andreas 2024 (algorithmic capabilities of random transformers)** | Random transformers with trained embeddings and readouts can do surprising tasks. Evidence that "untrained network + token identity" is a strong baseline. |
| Hewitt & Liang 2019, control tasks for probes *(memory)* | The probe-side precedent: a probe's success must be compared with a control. Floors are the transfer-side equivalent. |
| Makelov et al. 2023, "Is This the Subspace You Are Looking For?" *(memory)* | Subspace patching can activate dormant pathways and create illusory causal claims. Related to H-084/H-090. |
| Geiger et al., causal abstraction and DAS (2021–2024) *(memory)*; MIB benchmark (Mueller et al. 2025) *(memory)* | The rigorous framework for "same causal variable" claims: interchange interventions with learned alignments. **Our cross-model work should be stated in this language.** |
| **Kniazev & Fijalkow 2026; Lampinen 2024** | Representation biases: what is easy to decode is not what is used. |
| **Nikankin et al., ICLR 2025** | LMs do arithmetic with a bag of heuristics. A caution against single-variable stories (relevant to the size code). |

### 2.3 Neuroscience and development (for framing only)
- Representational geometry and abstraction (Bernardi et al. 2020, verified earlier).
- Schema-dependent fast learning (Tse et al. 2007, *memory*).
- Semantic development in deep linear networks (Saxe et al. 2019, *memory*).
- Neural reuse / massive redeployment (Anderson 2010, *memory*).
- Hyperalignment across brains (Haxby et al. 2011, *memory*). This is the closest analogue of cross-model alignment, and it has the same token-identity problem: shared stimulus features versus shared organisation.
- Devinterp (Hoogland et al.) and TEM (Whittington 2020): developmental and structural analogues.

### 2.4 Synthesis

- **Established:**
  - linear decodability of many variables;
  - convergence of geometry with scale, as a coarse trend, with confounds now documented;
  - circuit stability across training and scale for simple tasks;
  - decodability before behaviour;
  - readout lag;
  - stitching success not implying similarity.
- **Unresolved:**
  - whether cross-model "shared structure" exceeds what token identity and input statistics give;
  - whether internal precursors are *task-specific* (Kim et al. say aggregate statistics overclaim);
  - when "the same variable" across models is a causal-abstraction fact rather than a map artefact.
- **Hot (2025–26):**
  - training dynamics on Pythia/PolyPythia (at least 4 NeurIPS 2026 papers);
  - controls and meta-science of interpretability;
  - cross-model feature and circuit transfer;
  - geometry from data statistics.
- **Where we overlap:**
  - E3/T overlaps heavily (Tigges, He, Kim, Ge, Park);
  - cross-model transfer overlaps Chen, Thasarathan and PRH work;
  - rule codes overlap function-vector and task-vector work *(memory: Todd et al. 2024; Hendel et al. 2023)*.
- **Genuinely new on our side (modest, real):**
  1. **Multi-seed untrained, embedding-only donor floors for causal transfer**, with the finding that trained donors are *beaten* by embeddings alone at token-differing positions (H-090), and that most audited transfer claims are generic or intermediate.
  2. **A criterion variable (size) that transfers across families and is not reducible to an injected concept** (H-081), tested on independently written stimuli. This is the best candidate for a donor-specific shared variable. *[Correction, rev. 2b: H-081 and H-071 are within-model results that recur across families. Each family's own size code was tested in that family; no cross-model transfer of the size code has been measured, and no baseline has been applied to it. See §3.1.]*
  3. Seeds reaching the same behaviour with read-outs at different depths (H-089), if it holds.
- **Not new:** the timing of greater-than emergence; year representations; decodability before behaviour; "stitching ≠ similarity" in principle.
- **Methods that would add rigour:**
  - DAS / interchange-intervention accuracy as the transfer statistic;
  - Kim et al.'s task-reassignment and fixed-alarm controls;
  - corpus-statistics floors (PPMI-SVD or word2vec embeddings of the same tokens);
  - pre-registered layer selection (we already do this, D-048);
  - independent re-implementation from a frozen spec;
  - bootstrap CIs over items **and** seeds.
- **Unlikely to pay off at our scale and budget:**
  - emergence through model interaction (no evidence base; strict criteria never approached);
  - vision–language relational sharing (refuted or failed calibration);
  - the nature/convention split (dropped twice: H-016, H-056);
  - more fine-grained rule-code band mechanics in 1–3B models (crowded and model-specific).

---

## 3. Strategic decision

### 3.1 Primary direction: Calibrated Correspondence

**The scientific object.** Learned computational variables: quantities a model computes and then causally uses, such as a size criterion, an operator's identity, a retrieved object or a numeric magnitude. The programme asks, for each candidate variable V and each pair of independently trained models:

- **Functionally shared (learned):** both models causally use a representation of V, and an alignment fitted *without* V's labels lets one model's value of V set the other's, with counterfactually consistent behaviour, above every matched baseline.
- **Learned but private:** at least one model causally uses V, but no alignment carries V across models above the baselines. This covers both "the other model does not compute V" and "it computes V in an incompatible way".
- **Apparent similarity only:** a cross-model effect exists, but a baseline reproduces it: token identity (untrained or trained embeddings), corpus statistics, untrained architecture, the alignment map alone, or the recipient's own readout.
- **Undetermined:** the measurements are not sensitive enough to decide. This is reported as such.

**Transfer is a measurement technique, not the question.** Cross-model patching, steering through a map and interchange through aligned subspaces are three instruments for one question. Each has known failure modes (§6, R3), and no single instrument decides a classification.

**Where the candidates stand (rev. 2b).** For the size criterion, the first condition of "functionally shared" (each model causally uses V) is met in several families, by necessity (H-073), counterfactual use on new candidates (H-071) and irreducibility to an injected concept (H-081). The second condition, an alignment carrying V between models above the baselines, has never been measured. That is what makes it a candidate rather than a finding.

**The central question in one sentence:** which learned computational variables are functionally shared across independently trained language models, which are private, and which apparent similarities are explained by token identity, corpus statistics or architecture?

**Why this is the strongest realistic question:**
- It follows from our most defensible result: the baselines exist, the audit code exists, and the first audits are done.
- Every outcome is informative:
  - **some shared variables:** a calibrated positive finding nobody currently has;
  - **only private variables:** evidence against strong convergence claims at this scale;
  - **mostly apparent similarity:** a correction to how cross-model evidence is read.
- It tests the owner's working hypothesis honestly, with the null built in.
- It is cheap: 0.1–3B models on CPU or MPS.

**A valuable negative result:** "Across our candidate variables, nothing classifies as functionally shared once matched baselines are applied." This is a legitimate conclusion, not a failure.

### 3.2 Reserve direction: training dynamics (H-086), in reserve
- The E3/E3b findings stand as observations: identity readable at step 0, an early numeric format, behaviour later, reorganisation at onset.
- They are premature as a primary direction:
  - Tigges et al. (2024), He et al. (2026) and Kim et al. (2026) cover the timing and its pitfalls;
  - the R4 pilot found the step-512 format shared with number words (generic by the pre-registered rule);
  - format onset is constant across runs while behaviour onset varies, so the format has no predictive value for onset.
- **What would reopen it:** a candidate shared variable from R2/R3 whose formation over training is then the natural next question (explain second). Or a specific, testable recruitment prediction in controlled training. H-089 (same behaviour, different read-out depths across seeds) is finished and recorded, but leads to no new work by itself.

### 3.3 Why not the alternatives
| option | verdict | reason |
|---|---|---|
| T / training dynamics as primary | reserve | See §3.2. ChatGPT's diagnosis was right; its choice is undercut by Kim et al. and now by R4. |
| B: decision criteria (rule codes) | candidates only | H-081/H-071 enter R1 as candidates like any other. Line A mechanics are not pursued for their own sake. |
| D: integration and emergence | stop | No evidence base; the communication line met its stopping rule. |
| E: world models | no | Crowded, and we have no distinctive tool. |
| Organisms | tool only | For later controlled tests (e.g. does shared training data produce shared variables?), not before R2. |

### 3.4 What to stop (details in §9)
- New rule-code mechanism hypotheses.
- Vision, affect, communication and integration.
- Nature/convention as a headline.
- UI features.
- New organism worlds.

---

## 4. Research identity

**Identity in one line:** *we identify which learned computational variables are functionally shared across independently trained language models, which are private, and which apparent similarities are supplied by token identity, corpus statistics or architecture.*

**Objective:** a calibrated classification of candidate variables (§3.1), with the measurements and baselines that produced it, released openly.

**Competing explanations, to be ruled out for any cross-model effect:**

| label | explanation | baseline that tests it |
|---|---|---|
| R_token-u | untrained token identity | random-embedding donor |
| R_token-t | learned lexical geometry (H-091) | trained-embedding-only donor |
| R_stats | corpus co-occurrence statistics | PPMI-SVD (or similar) donor for the same tokens |
| R_arch | architecture with random weights | ≥ 3 random-init seeds of the donor architecture |
| R_map | the alignment does the work | map fitted on shuffled pairs; random direction of matched norm |
| R_recipient | any contrast-bearing input moves the recipient's low-rank readout (H-084/H-079) | dose-matched arbitrary vectors in the recipient's readout subspace |

**Framework:**
- Causal abstraction: a variable is identified *within* a model by necessity, sufficiency, counterfactual consistency and restoration.
- It is shared *across* models only if the cross-model alignment preserves those properties, against the baselines above.
- Similarity metrics (CKA, RSA) are descriptive only.

**Scope:**
- Decoder LMs of 0.1–3B.
- Development families: Qwen, SmolLM, OLMo, Pythia, Llama-3.2.
- At least one family reserved for confirmation and never used in development (§6, R2).

**Separation from the philosophical motivation:**
- The owner's concepts (resonance, resistance, unification) are not variables in this programme.
- For the owner: the shared / private / apparent classification is the measurable counterpart of "unification vs preserved differences". The programme reports how much of each it finds and does not test the theory.

---

## 5. Restructuring: Version 2.0

| keep | change | archive | stop |
|---|---|---|---|
| `lab/` engine; registry; run folders; one-command reproduction; FINDINGS/DECISIONS habits | Registry statuses: add `replicated_seeds` vs `replicated_independent`; rename H-086's status | Lines B, C, D, E, G: write a closing summary each; freeze their hypotheses (status unchanged, tag `archived-line`) | New hypotheses in lines A (mechanism), C, D, E, G |
| Random-donor and embedding-donor code (D-047, E2) | Make the matched-baseline pipeline a library function: `lab/floors.py` (identical pipeline for every donor; §6 R1) | The UI (keep it running read-only; no new features) | UI development |
| Stimulus generators for rules, size and greater-than | R2 independence: frozen spec with hash, separate stimulus author, never-used model family, independent scoring (§6 R2) | Organism worlds ORG-1..5 (keep the code) | New organism worlds before R2 |
| D-048 layer selection on val | Statistics: bootstrap over items × seeds as the default report | Phase-1 line F (finished) | Nature/convention as a headline variable (keep the tag in the data only) |

---

## 6. Experimental roadmap

**Ordering principle:**
- **Discover first:** R1 finds and classifies candidates.
- **Explain second:** R2 confirms on independent material, then R3 characterises the causal variable.
- **Exploit third:** papers, tools and extensions come only after that.

**Stages are gated by evidence, not by dates.** The rough effort figures in §7 are guesses.

**Completed since rev. 1:**
- **V-1 test:** H-091 confirmed on held-out frames. A steering-vector transfer is learned but lexical.
- **R4 pilot:** H-086's timing is generic.
- **H-089:** scored when the Mac job finishes.

These enter R1 as evidence; they do not change the design.

### R1: candidate discovery and classification (investigative; the confirmatory parts are pre-registered per claim)

**Question:** for each candidate variable, which class does the evidence on *development* material support (§3.1)?

**Candidate pool, fixed before any new R1 measurement:**
- (a) Every historical cross-model claim: the 10 map-based claims audited or pending, H-001 and H-091.
- (a′) Variables with established within-model causal use in ≥ 2 families but no cross-model test yet: the size criterion (H-071/H-073/H-081), the position criterion (H-070/H-073) and the rule-identity code (H-057). For these, R1 runs the cross-model measurement for the first time, under the fairness protocol.
- (b) A small open screen, so that the programme is not anchored on our past hypotheses. Each variable must meet two conditions:
  - it is computed rather than lexically given;
  - it is testable in 0.5–3B models.

  Pool: numeric magnitude in context (arithmetic result, not the token); operand order/position; negation scope; the identity of a retrieved object (H-034 style); grammatical number agreement; and one invented-rule variable.

  Each screen variable must first pass a **within-model causal-use test** (necessity and sufficiency, below) in ≥ 2 development families before any cross-model measurement.

**Fair comparison across all baselines** (every donor, trained or baseline, gets the identical pipeline):
- **Information content:** report donor-side decodability of V (held-out probe) for every donor. Report the cross-model effect both raw and conditional on matched donor decodability. A baseline that carries less information about V is not a fair floor for an effect that needs V (the H-085 logic).
- **Dimensionality:** the same input dimension to the map (PCA to a common k, with results at ≥ 2 values of k), and the same map class and rank.
- **Normalisation:** the same centring and whitening per donor. Transferred vectors are norm-matched to the trained donor's transferred vector in the recipient space, with dose-response over the same doses.
- **Alignment:** the same fit data (identical texts, positions and amount), the same regulariser chosen by the same cross-validation on train, and the same outlier filtering (D-012b/D-014).
- **Layer selection:** each donor gets its *own* best layer, chosen on val by the same rule (D-048). Baselines thus get the same selection advantage as the trained donor. Read on test once.
- **Validation:** identical splits, seeds (≥ 3 for random-init baselines) and number of items.

**Reporting:**
- **Primary:** absolute effects in the task's own units (e.g. change in P(correct) or in the greater-than score), each with a 95% bootstrap CI over items × seeds.
- **Secondary:** ratios (baseline/trained, trained/self), each with a bootstrap CI. A ratio is never reported without both absolute effects.
- **Thresholds:** the D-047 bands (≤ 0.2 specific, ≥ 0.5 generic) are **operational choices, not criteria of nature**.
  - Every classification is shown across a grid: specific cut 0.1 / 0.2 / 0.3; generic cut 0.4 / 0.5 / 0.6.
  - A classification is called robust only if it holds over the whole grid; otherwise it is reported as threshold-dependent.
- Holm correction over claims within R1.

**External comparisons (separate sub-stage R1-X).**
- **Selection rule, written before any reproduction:**
  - published 2024–2026 (peer-reviewed or with ≥ 1 major revision);
  - claims cross-model transfer or shared structure as *evidence of shared representation*;
  - the method is specified well enough to reproduce (code or full details);
  - at least one reported setting is runnable with ungated models ≤ 3B on our hardware.
- **Sample:** the qualifying list is recorded in DECISIONS with reasons for each exclusion. If more than 3 qualify, choose 3 by a pre-stated random draw.
- **Faithful reproduction first:**
  - use the authors' code where it exists; otherwise implement from the paper, with deviations listed;
  - reproduce *their* reported setting and number within their reported uncertainty before adding any baseline;
  - if reproduction fails, report the failure as a reproduction result and do not audit it further.
- **Status of V-1 / H-091:** it is **not** a faithful reproduction of Chen et al. (2025). It is our own construct in their style. It counts as an audit of our construct only.
- **Two kinds of claim, kept apart:**
  - an audit of our own historical results supports statements about *our* past claims;
  - external reproductions plus baselines support statements about *those specific* published claims.
  - A statement about "the literature" needs a transparent sample and is limited to that sample's selection rule.

**Candidate selection for R2, fixed in advance:**
- A candidate advances if, on development material, it meets all of these:
  - the trained cross-family effect's CI excludes 0;
  - every baseline's absolute effect is below the trained effect, with the CIs of the difference excluding 0;
  - the classification is robust across the threshold grid.
- At most 3 candidates advance. If more qualify, rank by the lower CI bound of (trained − strongest baseline).
- **R1 data are never reused in R2.**

**Outcomes:**
- **No candidate advances:** report the classification table as the result (apparent / private / undetermined) and go to the stopping rules.
- **Candidates advance:** run R2.

### R2: independent confirmation (confirmatory, one look)

**Question:** do the R1 candidates classify as functionally shared on material and in models that played no part in developing them?

**Independence measures (all required for the key tests):**
1. **Frozen specification.** Written by me from R1 and committed with a hash *before* any R2 material exists. It fixes:
   - the variable;
   - the task format;
   - the competence gate;
   - metrics;
   - baselines;
   - analysis code version;
   - layer-selection rule;
   - verdict rules and threshold grid.
2. **Held-out stimuli.** Generated from the spec by a separate agent session that gets only the spec, no repository access and no development results. Limitation, stated openly: same underlying model, so this is independent of our code and results, not of the model. A human author is preferred if the owner can arrange one.
3. **Held-out model family.** Chosen by rule before any R2 behaviour is seen:
   - ungated;
   - ≤ 3B;
   - hooks verified;
   - never used in this project.

   Candidates: Granite-3.x-2B (IBM), Phi-2 (Microsoft), or H2O-Danube2-1.8B. *[Correction, rev. 2c: StableLM-2, Falcon3 and Gemma-2 were already used in the RQ1 screens and tests, and Llama-3.2 in the RQ1 confirmation. All count as development families.]*

   The held-out family must pass the competence gate on separate gate items, or the test is unreadable, not failed.
4. **Independent scoring.** A second implementation of the scoring and baseline pipeline, written from the spec by a separate agent session without access to `lab/`. Both implementations run. A disagreement beyond the pre-stated tolerance is resolved by the spec, never by which number looks better, and is reported.
5. **Separation:** R2 uses only candidates and rules fixed at the end of R1.

**Verdict:** per candidate, using the spec's rules (absolute effects with CIs, baselines, threshold grid). The possible verdicts are:
- functionally shared (confirmed on independent material);
- not confirmed;
- unreadable (competence gate failed).

### R3: what is shared, and is it the same causal variable? (investigative → confirmatory; only for R2-confirmed variables)

High interchange-intervention accuracy (IIA) alone does **not** establish a shared causal variable. The tests below run within each model first, then across models.

**Within-model identification (each model separately):**
- **Necessity:** ablating the variable's subspace (mean and resample ablation, not zeroing) degrades the behaviour, beyond ablating random subspaces of equal dimension.
- **Sufficiency:** patching only the subspace from a source input moves the output to the source value.
- **Counterfactual consistency:** setting V to value v produces the behaviour the model shows when V *naturally* equals v, across several values (including held-out values), and across ≥ 2 downstream uses of V (e.g. the size criterion on numbers and on animal sizes).
- **Restoration:** corrupt the input so V is lost, restore only the subspace, and check that behaviour returns.

**Cross-model:** align the two models' subspaces using data not labelled by V, then repeat sufficiency and counterfactual consistency with the donor's value setting the recipient's V.

**Controls:**
- **Arbitrary directions:** random subspaces of equal dimension, plus DAS fitted on label-shuffled data. This bounds how much IIA the fitting procedure alone produces.
- **Untrained models:** DAS fitted in random-init models as a floor for "a subspace that works can always be found".
- **Overfitting:** DAS fitted on train items, IIA reported on held-out items *and* held-out values. Report the train/test gap.
- **Out-of-distribution interventions:** check that patched states stay within the natural distribution (norm and Mahalanobis distance against unpatched states at that layer). Report IIA separately for in-distribution and out-of-distribution patches.
- **Dormant pathways (Makelov et al.):** split the found subspace into the component the model reads naturally and the remainder. If IIA comes from a component unused in clean runs, the claim fails.
- **Dose-response:** graded interventions along the subspace produce graded, monotone behaviour.

**Outcomes:**
- **Shared causal variable:** all within-model tests pass in both models and cross-model sufficiency plus consistency hold above the controls.
- **Shared effect, no shared variable:** cross-model effects exist, but the within-model identification or the controls fail. Reported as such.

### R4: reserve-line gate (done)
- The task-reassignment pilot is complete: generic by the pre-registered rule (FINDINGS, 16 December).
- No further reserve work unless §3.2's reopening conditions occur.

### Stopping rules
- **After R1:** if no candidate meets the advancement rule, publish the classification internally (registry, REPORT, open data). Assess whether the methodological contribution meets §8's bar. Stop the primary line, or narrow it after discussing with the owner. Do not lower the advancement bar after seeing R1.
- **After R2:** if no candidate is confirmed, conclude that the evidence does not support functionally shared learned variables in the tested families and variables. Report it with the same prominence as a positive.
- **After R3:** if R2-confirmed variables fail identification, report "shared effect without an identified shared variable". Do not escalate to more models or scale to rescue a variable.
- **Throughout:** no cloud compute or new gated access without the owner. No scale-up before a variable is identified at small scale.

---

## 7. Scientific standards and resources

### Standards
- **Pre-registration:** a dated FINDINGS entry before any test read, giving:
  - the prediction;
  - kill criteria;
  - the layer-selection rule;
  - metrics, with absolute effects primary;
  - the CI method;
  - the threshold grid.
- **Fairness across baselines** (§6, R1): every baseline runs the trained donor's exact pipeline. Any unavoidable asymmetry is listed.
- **Seeds:** ≥ 3 random-init seeds per baseline; report the spread.
- **Independent implementation and scoring** for R2 key tests (§6, R2). Limits are stated honestly.
- **Held-out labels kept distinct:**
  - held-out items;
  - held-out frames;
  - independent stimuli (frozen spec, separate author);
  - held-out family;
  - independent implementation;
  - replicated (all of the above plus an independent group; not available to us).
- **Statistics:** bootstrap over items × seeds; Holm within a stage; TOST for claims of no effect; thresholds treated as operational with sensitivity grids.
- **Negative results** are reported with the same prominence.
- **Open release:** code, specs with hashes, stimuli, run folders and the registry export.

### Resources
- **Compute:** CPU container plus Mac MPS; models ≤ 3B. Rough effort (guesses, not plans):
  - R1 is the largest stage (dozens of CPU-hours across baselines and seeds);
  - R2 and R3 are each smaller.
  - The actual duration depends on download throttling, debugging and what the gates find. It could be a week or a month.
- **Disk:** container ~6 GB free, so heavy runs go to the Mac (~43 GB free).
- **Not needed:** money, cloud compute or new gated access.
- **Possible ask:** a human stimulus author for R2, if available. Separate agent sessions are the fallback.

---

## 8. Publication strategy (conditional)

**No paper is assumed.** Finishing a stage does not by itself justify a paper.

**A methods paper requires all of these:**
1. A methodological effect that generalises:
   - the same baseline changes the interpretation in ≥ 2 model families;
   - with ≥ 2 measurement techniques (e.g. patching and steering, or patching and interchange);
   - robust over the threshold grid.
2. At least one faithful external reproduction (§6, R1-X) in which the baselines are informative, whether they overturn the published interpretation or support it.
3. A reusable contribution: the matched-baseline protocol as released code, with a fairness checklist.

If only our own historical audit is available (criterion 2 unmet), the result is an internal report and open data release, possibly a short workshop note *framed as an audit of one lab's claims*, not as evidence about the field.

**A findings paper** ("functionally shared learned variables across LM families") requires:
- an R2 confirmation;
- R3 identification for at least one variable.

A clean negative R2 (no confirmed shared variable, adequate sensitivity shown) also qualifies as a findings paper. Its framing is "evidence against functional sharing at this scale, for these variables", not "nothing found".

**Reserve-line note:** only if §3.2's reopening conditions occur. At present, R4 makes the H-086 timing claim not publishable as a task-specific precursor.

**Venues and timing** are decided when a bar is met: workshop first for a narrow result, TMLR for careful methods or negative work, main track only for an R3-identified shared variable.

---

## 9. Transition plan

| action | items |
|---|---|
| **Finish** | H-089 scoring; R1 pre-registration and candidate pool; corpus-statistics baseline; R1-X selection list |
| **Preserve** | all run folders, `lab.db`, FINDINGS (never edited), stimulus generators, organism code, dashboard (read-only); every historical verdict stays in the registry with its history |
| **Archive (closing summary, then freeze)** | lines B, C, D, E, G, F; organisms ORG-1..5 |
| **Pause** | training dynamics (H-086, H-087/H-088, H-089 follow-ups); organisms; H-072, H-002, H-076/H-077 |
| **Stop** | rule-code band mechanics; integration/emergence; nature/convention as a headline; UI features; new vision stimuli |

---

## 10. Immediate next actions (in order)

**Done since rev. 1:**
- registry relabel (`replicated_seeds`);
- V-1 val and test (H-091);
- R4 pilot (generic).

**Next:**
1. **H-089:** score when the Mac job completes; record the result.
2. **R1 pre-registration:**
   - candidate pool (historical plus open screen, fixed now);
   - fairness protocol;
   - absolute-effect metrics;
   - threshold grid;
   - advancement rule.
3. **`lab/floors.py`:** one function that runs any donor (trained, the baselines, the random-init seeds) through an identical pipeline, logging decodability, dimensionality, normalisation and the selected layer per donor.
4. **Corpus-statistics baseline:** PPMI-SVD on a CPU-sized text sample.
5. **Re-run existing audits under the fairness protocol** where they deviate. This mainly means matching layer selection per donor and normalisation. Report changes openly. No historical verdict is rewritten; new verdicts are added.
6. **R1-X:** build the qualifying list of external claims by the written rule. Then attempt faithful reproduction of the selected ones, starting with Chen et al. (2025), using their code if available.
7. **Open screen:** within-model causal-use tests for the screen variables in 2 development families.
8. **R2 preparation** (after R1 ends): frozen spec, held-out family hook check, and the independent stimulus and scoring sessions.

---

### Appendix: corrections to the inputs I was given
- "Inside Emergence: Structure-Behaviour Gaps in Language Model Training" (Kim, Raj & Vosoughi) does not exist under that title. The real paper by those authors at NeurIPS 2026 is "Internal Before Behaviour? Controls for Comparing Language Model Training Dynamics". Its message is the *opposite* of supporting a structure-before-behaviour programme: it shows such claims often fail task-specificity controls.
- He et al. and Wang et al. are correctly cited by ChatGPT (verified).
- ChatGPT's point that H-074 passed its gate only in Qwen-1.5B is correct (registry: alive).

### Revision log
- **Rev. 1 (16 December):** original review (D-050).
- **Rev. 2 (16 December, D-051):** after the owner's review. Changes:
  1. **Central object:** learned computational variables classified as shared, private or apparent. Transfer is redefined as a measurement technique.
  2. **R1 fairness protocol:** information content, dimensionality, normalisation, alignment, per-donor layer selection and validation. Absolute effects with CIs come first; thresholds are operational, with a sensitivity grid.
  3. **External comparisons:** a transparent selection rule and faithful reproduction first. Audits of our own claims are kept apart from claims about the literature. V-1 is reclassified as an audit of our own construct.
  4. **R2 independence:** frozen spec with hash, separate stimulus author, a never-used model family, independent scoring implementation, and R1/R2 separation. Llama-3.2 is reclassified as a development family.
  5. **R3 controls:** arbitrary directions, label-shuffled DAS, untrained DAS, overfitting, out-of-distribution interventions, dormant pathways, necessity, sufficiency, counterfactual consistency and restoration.
  6. **H-081 is a candidate among others,** plus an open screen of computed variables.
  7. **H-086 in reserve,** with explicit reopening conditions (R4 found its timing generic).
  8. **Conditional publication bars;** time estimates dropped as plans.
  - **Additional change, justified by data:** a sixth baseline, the trained-embedding donor (R_token-t). It was added because H-091 showed that an untrained-network floor alone can be passed by learned lexical geometry.
- **Rev. 2b (16 December):** correction. H-081/H-071 were described in rev. 1 as cross-family *transfer* results; they are within-model results replicated across families. Corrected in place with visible notes (§1.3, §2.4); §3.1 and R1's candidate pool were updated accordingly.
- **Rev. 2c (16 December):** correction. The R2 held-out family list wrongly included StableLM-2 and Falcon3, which RQ1 had already used, as it had Gemma-2. Never-used candidates are Granite, Phi-2 and Danube2. The existing `data/indep_rq1` stimuli are development material now and cannot serve R2.
