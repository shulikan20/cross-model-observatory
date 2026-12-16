# Research Direction Review: from exploration to one programme

*16 December 2026. Written for the project owner. Decision record: D-050.*

**Basis for this review:**
- `lab.db`: 90 hypotheses and 155 runs;
- `docs/evidence_ledger.md`, `FINDINGS.md` and `REPORT.md`;
- the E3/E3b result files;
- my own literature search, with primary sources checked on 16 December.

I read ChatGPT's proposal and treated it as one more input. Where I agree with it, I say so and give my own reason. Where I disagree, I explain why.

**Bottom line, in five sentences:**
1. The project's strongest and most defensible result is not a discovery about shared world-structure. It is a **measurement correction**: much of what looked like cross-model "shared representation" in our causal transfer experiments is reproduced by untrained networks or by bare token identity.
2. The best next programme turns that correction into the instrument. Ask which causally used variables are products of learning, and shared across independently trained models, once everything that token identity, input statistics, architecture and the map itself supply has been subtracted. This is cluster A, re-founded on floors.
3. The developmental line T ("format before behaviour") is the reserve, not the primary. Three NeurIPS 2026 papers now sit on top of it, and one of them describes controls our H-086 result has not passed. It must pass those controls before it deserves more investment.
4. Stop: new rule-code mechanism sub-hypotheses, integration/emergence, vision, affect, the nature/convention variable as a headline, and UI growth.
5. The first paper is already mostly done: untrained and token-identity floors for cross-model causal transfer, including a direct audit of a published steering-transfer claim.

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
   - Results that survive floors involve *computed* variables: the digested operator (H-031, intermediate), the size criterion (H-081, H-071) and the retrieved object (H-034, intermediate). Variables that are mere labels (H-024) do not survive.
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
  2. **A criterion variable (size) that transfers across families and is not reducible to an injected concept** (H-081), tested on independently written stimuli. This is the best candidate for a donor-specific shared variable.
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

**The question in one sentence:** after subtracting what token identity, input statistics, architecture and the fitted map supply on their own, which causally used variables are learned *and* shared across independently trained language models, and what distinguishes them from the rest?

**Why this is the strongest realistic question:**
- **It grows directly out of our most defensible result.** The floors exist, the audit code exists, and the first audits are done.
- **It can come out either way, and both outcomes matter.** The field currently treats successful cross-model transfer (stitching, steering transfer, cross-model circuits) as evidence of shared representation.
  - If almost everything is floor-explained, that is a correction the field needs.
  - If some class of variables (computed criteria, digested operators) survives in held-out families and on independent stimuli, that is a *calibrated* positive finding about shared learned structure, which nobody currently has.
- **It is the honest test of the owner's working hypothesis** ("stable structures not dependent on one model"), with the right null hypothesis built in.
- **It is cheap.** 0.5–3B models, CPU/MPS, our existing stimulus generators plus independent ones.
- **It is where our overlap with others is *least*.** Others report transfer; almost nobody reports transfer against untrained and token-identity donors.

**Discovery opportunity:**
- A **taxonomy of transferable variables**:
  - token-supplied (generic);
  - statistics-supplied (a corpus-floor-level effect);
  - learned-and-shared (donor-specific);
  - learned-but-private (transfers within a model, not across).
- With the strongest candidate (the size criterion) characterised causally (DAS-style interchange) across families.

**What a new result would be:**
- "Computed decision variables (a size criterion, an operator) transfer between independently trained model families above every floor, while label and lexical variables do not."
- Evidence: held-out family, independently written stimuli, interchange-intervention accuracy with CIs.

**What a valuable negative result would be:**
- "Under multi-seed untrained, embedding-only and corpus-statistic floors, none of N published-style cross-model transfer effects is donor-specific; transfer is explained by token identity plus map capacity."
- This is publishable as a methods/meta-science paper in the line of Kim et al. and Gröger et al.

**Smallest coherent programme:** R0–R3 in §6, about 6–8 weeks of local compute.

### 3.2 Reserve direction: format before behaviour, gated

Line T is kept as the reserve, **only if H-086 passes the Kim et al. controls** (§6, R4). If it passes, it becomes:
- "a task-specific magnitude format forms early and is *recruited*, not built, by the comparison circuit";
- tested with controlled training of small transformers (curriculum A→B vs B only).

If it fails, T reduces to a replication of known windows (He et al.) and stops.

### 3.3 Why not the alternatives

| option | verdict | reason |
|---|---|---|
| T as primary (ChatGPT's choice) | **reserve, gated** | I agree with ChatGPT on its diagnosis: 7 runs ≠ independent replication; H-086 shows no causal use before behaviour. I disagree with the choice. ChatGPT did not see that Kim et al. (the paper it mis-titled) directly undercuts the timing claim, and that He et al. and Tigges already cover the timing. Building six months on a result that has not passed the field's newest controls is the risk the owner asked me to avoid. |
| B: decision criteria (rule codes) | **folded into the primary** as its positive payload (the size criterion) | On its own it is mostly line A: one generator and Qwen-centred. Its strongest piece (H-081) is a cross-model claim, so it belongs in the floor programme. |
| C: development during training | partly = T; reserve | The same reasons. |
| D: integration and emergence | **stop** | The communication line already met its stopping rule (COM-2b). No emergence criterion was ever approached. |
| E: world models | **no** | Crowded (Othello/space-time lines), and we have no distinctive tool or result there. |
| Organisms (ORG) as primary | **no; a tool only** | Useful later for causal tests of the recruitment hypothesis and of shared training data. On their own they produced no verdicts (ORG-1) and a map design that made transfer nearly automatic. |

### 3.4 What to stop (details in §9)
- New rule-code mechanism hypotheses (H-067/H-068/H-076/H-077 style).
- Vision line beyond write-up.
- Affect line.
- Communication and integration.
- Nature/convention as a headline variable.
- Any new UI features.
- New organism worlds.

---

## 4. Research identity

**Is a new identity needed?** Yes. The current identity ("a laboratory for how representations form, change, interact") is a list of topics, not a question. It invited breadth.

**Proposed identity, in one line:** *We measure what a language model's learning adds, beyond what its inputs and architecture already supply, and whether those learned additions are shared across independently trained models.*

**Objective:** a calibrated account of shared learned structure in language models, with explicit floors.

**Central question:** §3.1.

**Hypotheses and competing explanations (for any cross-model transfer effect E):**
- **H_learned-shared:** E needs a trained donor of a *different* family, survives a held-out family and independent stimuli, and exceeds all floors (donor-specific ratio ≤ 0.2 of floors per D-047).
- **R_token:** E is reproduced by an embedding-only donor (token identity).
- **R_stats:** E is reproduced by a corpus-statistics donor (e.g. PPMI-SVD vectors of the same tokens, mapped the same way).
- **R_arch:** E is reproduced by a random-init network of the donor architecture (multi-seed).
- **R_map:** E is reproduced by a map fitted on shuffled pairings, or the recipient is steerable by any vector carrying the contrast (H-084).
- **R_recipient:** E is driven by the recipient's own low-rank readout, whatever the input (dose-equivalence without a shared variable, H-079).

**Framework:**
- causal abstraction language: a variable is shared if an interchange intervention through an aligned subspace changes the recipient's output as the variable's value predicts;
- plus the floor ladder, from cheapest to most demanding: sham → random direction → R_map → R_token → R_stats → R_arch → trained same-family → trained cross-family.

**Scope:**
- **In:** decoder LMs of 0.1–3B in at least 4 families (Qwen, SmolLM, OLMo, Pythia; Llama-3.2 where access already exists), variables with controlled stimuli, and intervention-based measures.
- **Out:** vision, multi-agent interaction, philosophy, large-scale compute.

**Relations between experiments:**
- R1 (the floor ladder over existing claims) defines which variables are candidates.
- R2 tests the best candidate under confirmatory conditions.
- R3 characterises it.
- R4 is an independent gate for the reserve line, using the same floor idea (a corpus floor) in the developmental setting.

**Evidence criteria:** §7. In short, a claim counts as a finding only if all of these hold:
- pre-registered;
- floors run;
- a held-out family;
- independently written stimuli;
- CIs over items and seeds.

**Conditions for revising or abandoning:**
- If R1 shows ≥ 80% generic and R2's donor-specific share is < 0.2 in the held-out family: publish the negative, and abandon "shared learned structure" as a primary question for this project.
- If the floor ladder itself fails sanity checks (e.g. untrained donors beat trained ones on *self*-transfer, where they must not): fix the instrument first.

**Separation from the philosophical motivation:**
- The owner's concepts (resonance, resistance, unification) are **not** used as variables in this programme.
- One mapping is noted for the owner: "unification vs preserved differences" corresponds to the learned-shared vs learned-private categories of the taxonomy. The taxonomy will report how much of each exists. It does not test the theory.

---

## 5. Restructuring: Version 2.0

| keep | change | archive | stop |
|---|---|---|---|
| `lab/` engine; registry; run folders; one-command reproduction; FINDINGS/DECISIONS habits | Registry statuses: add `replicated_seeds` vs `replicated_independent`; rename H-086's status | Lines B, C, D, E, G: write a closing summary each; freeze their hypotheses (status unchanged, tag `archived-line`) | New hypotheses in lines A (mechanism), C, D, E, G |
| Random-donor and embedding-donor code (D-047, E2) | Make the floor ladder a library function: `lab/floors.py` with one call per claim | The UI (keep it running read-only; no new features) | UI development |
| Stimulus generators for rules, size and greater-than | Commission **independent stimuli** from a frozen spec (a fresh agent without repo access, or a human) | Organism worlds ORG-1..5 (keep the code) | New organism worlds until R2 |
| D-048 layer selection on val | Statistics: bootstrap over items × seeds as the default report | Phase-1 line F (finished) | Nature/convention as a headline variable (keep the tag in the data only) |

---

## 6. Experimental roadmap (minimal viable set)

Compute assumes the container (4 CPU) plus the Mac (MPS, 18 GB). All models are ≤ 3B, one at a time, in bf16.

### R0: close-out (≈ 3 days)
- Finish the V-1 val run (steering-vector transfer audit; exploratory). Pre-register the test before reading it.
- H-089 (12 unseen PolyPythia finals; pre-registered). Running on the Mac after a device fix.
- Fix the registry labels. Write closing summaries for the archived lines.

### R1: the floor ladder over every cross-model claim (confirmatory, ≈ 2 weeks)
- **Question:** for each of our 10 map-based cross-model claims, plus two external-style claims (V-1 steering transfer à la Chen et al. 2025; Plato's Key H-001), where on the ladder does the effect sit?
- **Hypothesis:** label and lexical variables sit at R_token; computed variables (operator, size criterion, retrieved object) exceed R_arch and R_stats.
- **Rivals:** R_token, R_stats, R_arch and R_map explain all of them.
- **Method:**
  - the existing transplant and steering code;
  - add a corpus-statistics donor: PPMI-SVD vectors from a 50–100M-token sample (Pile subset or FineWeb sample, CPU) for the same tokens, mapped with the same ridge;
  - add a shuffled-pair map;
  - random-init donors, 3–6 seeds;
  - layer chosen on val and read on test once.
- **Models:** the claim's own models, plus one held-out family per claim where possible.
- **Controls:** sham, random direction, norm-matched noise, dose-response for the steering claims.
- **Metric:** floor ratio = floor effect / trained effect, with 95% bootstrap CI over items × seeds. Verdict bands from D-047 (≤ 0.2 specific, ≥ 0.5 generic).
- **Outcomes:**
  - all generic → the negative paper (§8, P1) is complete;
  - some specific → those variables go to R2.
- **Justified conclusion:** "this transfer effect does or does not require a trained donor."
- **Not justified:** "the models share a representation" (that needs R2–R3).
- **Next-step logic:** R2 runs only on claims with a CI upper bound below 0.35.

### R2: the best candidate under confirmatory conditions (≈ 2 weeks)
- **Question:** does the size criterion (H-071/H-081) transfer across families above every floor, on stimuli we did not write, into a family we never used in development?
- **Hypothesis:** floor ratio ≤ 0.2; trained cross-family transfer ≥ 0.5 of self.
- **Rivals:**
  - R_stats: size adjectives carry magnitude in co-occurrence statistics;
  - R_recipient: any magnitude-bearing vector moves the recipient (H-079).
- **Method:**
  - independent stimuli from a frozen spec, written without repo access;
  - held-out families: one new ungated family (e.g. Granite-3 2B or StableLM-2-1.6B; check the hooks first) plus Llama-3.2-3B (access already granted).
- **Controls:**
  - all R1 floors;
  - a matched variable that should *not* be shared (a model-specific lexical idiosyncrasy) as a negative control for the method.
- **Metrics:** transfer ratio and floor ratio with CIs; per-family breakdown.
- **Outcomes:**
  - pass → the first calibrated positive finding;
  - fail with floors high → the size code is a statistics-level variable;
  - fail with trained transfer low in the held-out family → family-specific, not general.

### R3: what exactly is shared (investigative → confirmatory, ≈ 2–3 weeks; only if R2 passes)
- **Question:** is it the *same causal variable*?
- **Method:** DAS-style 1–4-D aligned subspaces per model, fit on train. Measure cross-model interchange-intervention accuracy (IIA): set model B's size variable to the value model A computed, and check that B's output follows.
- **Controls:**
  - random subspaces of equal dimension;
  - untrained-donor IIA;
  - the Makelov-style dormant-pathway check (patch along the subspace's null component).
- **Outcome meanings:**
  - high IIA above floors → a shared causal variable;
  - high transfer but low IIA → shared output effect without a shared variable (R_recipient).

### R4: gate for the reserve line (investigative, ≈ 1 week, can run in parallel)
- **Question:** is the step-512 magnitude format task-specific, or a generic early-training reorganisation?
- **Method (mostly reuses E3 code and cached checkpoints):**
  1. **Task reassignment** (Kim et al.): run M2 (held-out-value ridge R²) for 3 unrelated ordered token variables (month names, single-digit counts in words, letters of the alphabet) at the same checkpoints and seeds. Does each show its format onset at the same step?
  2. **Fixed-step alarm:** compare "format onset predicts behaviour onset" with "step 512 predicts behaviour onset".
  3. **Corpus floor:** the R² of a PPMI-SVD year embedding with the same probe protocol.
  4. **Denser grid:** Pythia's 1-2-4-…-512 log steps plus 1000/2000/3000 to localise onset.
- **Kill:** if all 3 unrelated variables reach format at the same step (± one grid point) and the fixed alarm matches format-onset prediction, H-086 is generic. T stops as a primary candidate, and H-086 is relabelled "early generic magnitude format, consistent with He et al.".
- **If it survives:** a controlled-training test of recruitment (ORG infrastructure: 2-layer transformers, curriculum order/proximity → comparison vs comparison only; dense checkpoints; ablate the early format and test whether comparison learning slows).

### Stopping criteria for the whole programme
- **After R1+R2:** if no variable is donor-specific in a held-out family, write P1 as a negative/methods paper and stop the primary line.
- If R4 also kills T, the project has delivered two calibrated negatives and one methods contribution. The next step is then a discussion with the owner, not a new line I choose alone.
- Do not add model scale or cloud compute until a donor-specific variable exists at small scale.

---

## 7. Scientific standards and resources

### Standards (concrete)
- **Pre-registration:** a dated FINDINGS entry with prediction, kill criterion, layer-selection rule, metric and CI method, before any test read (already practised).
- **Seeds:** ≥ 3 random-init donor seeds (H-084 showed a single seed is not a floor). Report the seed spread.
- **Independent implementation:** for the R1/R2 headline numbers, a clean-room re-implementation from a written spec by a separate agent session that has not seen `lab/`. State honestly that this is independent of code, not of the people involved.
- **Random baselines:** the full floor ladder (§4) for every transfer claim.
- **Held-out:** items, families and stimulus authors, with the labels kept distinct ("held-out items" ≠ "independent stimuli" ≠ "replicated").
- **Causal interventions:** interchange (IIA) in preference to additive steering where a variable is claimed.
- **Statistics:** bootstrap over items × seeds; Holm correction across claims in R1; effect sizes first, p-values second.
- **Negative results:** reported with the same prominence. The R1 table includes every audited claim.
- **Open release:** code, stimuli, the frozen specs, run folders and the registry export (CSV).

### Resources

| item | estimate |
|---|---|
| R0 | ≈ 10 CPU-h (H-089 ≈ 2 h on the Mac) |
| R1 | ≈ 40–60 CPU-h, plus corpus PPMI-SVD (≈ 4 h CPU, ≈ 3 GB disk for the sample) |
| R2 | ≈ 20–30 h; needs new ungated model downloads (≈ 4–6 GB) |
| R3 | ≈ 20–30 h (DAS training is small) |
| R4 | ≈ 10–15 h; Pythia checkpoints are partly cached on the Mac (43 GB free, 56 GB HF cache) |

- **Not needed:** cloud compute, money, new gated access. Llama-3.2 access was already granted.
- **Risk:** container disk is tight (~6 GB free), so heavy runs belong on the Mac.

---

## 8. Publication strategy

**P1 (main, nearly ready):** "Untrained and token-identity floors for cross-model causal transfer in language models."
- **Content:**
  - H-084 (single random seeds are not floors);
  - H-090 (embedding-only donors beat trained ones at token-differing positions);
  - D-047/D-048 (audit results across our claims, including the layer-maximum artefact);
  - R1 (the full ladder, with a corpus floor);
  - V-1 (a direct audit of a published-style steering-transfer claim).
- **The positive section** comes from R2 if it passes; otherwise the paper is a clean negative/methods paper.
- **Venue:**
  - first a workshop (representational alignment / interpretability workshops at ICLR or ICML 2027; check calls);
  - then TMLR, which rewards careful negative and methods work, over a main-track race.
- **Time to submission:** 6–8 weeks.

**P2 (conditional on R2/R3):** "A shared size criterion across language model families, calibrated against floors." Main-track candidate if IIA holds across families.

**P3 (conditional on R4 surviving):** a short note on the task-specific early magnitude format and recruitment. If R4 kills H-086, there is no paper. Contribute the controls to the H-086 record instead.

**Existing results worth publishing as they stand:**
- H-090 together with H-084, inside P1;
- the H-031 D-048 story (how a layer maximum on the scored split flips a verdict), as a methods vignette inside P1.

Rule-code mechanics and vision results are not worth a paper at their current independence level.

---

## 9. Transition plan

| action | items |
|---|---|
| **Finish** | V-1 (val → pre-register → test); H-089 (scoring); registry relabel; R1 |
| **Preserve** | all run folders, `lab.db`, FINDINGS (never edited), stimulus generators, organism code, dashboard (read-only) |
| **Archive (closing summary, then freeze)** | lines B (language/form), C (vision), D (conflict), E (communication), G (affect), F (phase 1); organisms ORG-1..5 |
| **Pause** | T beyond R4; organisms beyond the R4 recruitment test; H-072, H-002, H-076/77 |
| **Stop** | new rule-code band mechanics; integration/emergence; nature/convention as a headline; UI features; new vision stimuli |

---

## 10. Immediate next actions (this week, in order)

1. **Registry honesty fix:** add status `replicated_seeds`; move H-086 and H-019 to it (H-019 arguably stays, as two independent families, but has one implementation). Note the change in DECISIONS.
2. **V-1:** finish val (random-init and embedding-only donors), then pre-register the test with the D-047 bands and read it once.
3. **H-089:** score when the Mac job completes; record the result whatever it is.
4. **R4 task-reassignment pilot on cached checkpoints:** month names, number words and letters through M2. This is the cheapest decisive test in the plan, so it runs first.
5. **Write `lab/floors.py` and the R1 pre-registration** (claims list, ladder, metric, bands, CI method).
6. **Build the corpus-statistics donor** (PPMI-SVD on a CPU-sized text sample).
7. **Draft the frozen spec for independent size-criterion stimuli** (for R2) and commission them from a fresh agent without repo access.
8. **Start the P1 outline,** with sections for H-084, H-090, the audit table and V-1.

---

### Appendix: corrections to the inputs I was given
- "Inside Emergence: Structure-Behaviour Gaps in Language Model Training" (Kim, Raj & Vosoughi) does not exist under that title. The real paper by those authors at NeurIPS 2026 is "Internal Before Behaviour? Controls for Comparing Language Model Training Dynamics". Its message is the *opposite* of supporting a structure-before-behaviour programme: it shows such claims often fail task-specificity controls.
- He et al. and Wang et al. are correctly cited by ChatGPT (verified).
- ChatGPT's point that H-074 passed its gate only in Qwen-1.5B is correct (registry: alive).
