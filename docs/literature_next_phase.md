# Shared and system-specific organisation: literature investigation and candidate next directions

*Started 2026-12-14 (D-039). A working document, not a plan: nothing here is scheduled. When the remaining Phase 2
results arrive (SC-2, SC-3, COM-1) it will be combined with them and re-prioritised.*

---

## 0. How sources are labelled

**Peer-review status**

| label | meaning |
|---|---|
| **[PR]** | Peer-reviewed journal or conference paper. |
| **[PP]** | Preprint. |
| **[BLOG]** | Lab blog or research note (not peer-reviewed). |
| **[TH]** | Theoretical proposal or position paper. |

**Verification**

| label | meaning |
|---|---|
| **✓** | Primary source checked in this session (abstract page, publisher page or PubMed). |
| **(mem)** | Cited from memory, not re-checked this session. Treat its details as provisional. |

**Correction found while verifying.** arXiv 2612.11053 is *not* Plato's Key. It is "Cross-model Refusal Transfer to Unaligned LLMs" (Nguyen, Lin, Yan, 2026), which cites Plato's Key. Plato's Key itself is a Hazy Research blog post (Cheng, Liu, Yau, Ré, 2026-11-25). Our Phase 1 references already used the blog.

The **evidence levels** used throughout are the ones the user asked us to keep apart:

| level | meaning |
|---|---|
| **G** | Geometric correspondence. |
| **D** | Decodability. |
| **F** | Functional transfer. |
| **C** | Causal equivalence: the aligned components play the same causal role in both systems. |

---

## 1. The listed sources: what each actually shows

| source | status | what it demonstrates (as stated in the primary source) | level |
|---|---|---|---|
| Huh, Cheung, Wang, Isola. *Position: The Platonic Representation Hypothesis*. ICML 2024 (PMLR 235) | [PR][TH] ✓ | A **position paper**. It surveys convergence. Its own evidence: vision–language mutual-kNN alignment rises with LM capability, measured on paired image–caption data. "Shared statistical model of reality" is a hypothesis. | G |
| Cheng, Liu, Yau, Ré. *Plato's Key*. Hazy Research blog, 2026-11-25 | [BLOG] ✓ | One rotation plus a global scale, fit in closed form, lets one LLM use another's subject representations for factual recall. Results: median transfer 41% across 12 LLMs; rotations chain; some "dark memories" (stored but not recalled facts) become recallable. | F |
| Koepke et al. *Back into Plato's Cave*. arXiv 2604.18572 | [PP] ✓ | Measured at scale, cross-modal mutual-kNN alignment **collapses unless k grows with dataset size**. The capability trend **saturates** for recent LMs. One-to-one image–text pairing inflates alignment, and alignment drops with non-bijective data. What survives is **coarse** shared semantic structure, not fine-grained convergence. | G (critique) |
| Herbst, Roschmann, Bouniot, Akata. *Where Does Alignment Emerge and What Does It Mean?* arXiv 2611.12869 | [PP] ✓ | Similarity metrics are confounded by depth and width, so baselines are needed. The capability trend holds only with clean, informative captions. With unimodal and multimodal baselines: cross-modal alignment of unimodal models can beat vision–language models, but stays **far below same-modality alignment**. | G (calibration) |
| Schnaus, Dagès, Cremers, Wang, Isola. *Shared Geometry as a Rosetta Stone*. arXiv 2610.09411 | [PP] ✓ | Coarse cross-modal alignment needs **no paired data**: Wasserstein–Procrustes with a coarse geometric start (GeoWarP) estimates one orthogonal map. Standard geometric metrics predict when this works. | G → F (zero-shot retrieval) |
| Tafazoli et al. *Building compositional tasks with shared neural subspaces*. Nature 650:164–172 (2026) | [PR] ✓ | In monkeys switching between three compositionally related tasks, stimulus-feature and motor information sit in **subspaces shared across tasks**. Each task engages them in a **task-specific way**: the relevant sensory subspace is transformed into the relevant motor subspace. An internal belief about the current task, updated iteratively, decides which subspaces are engaged. | D, dynamics (correlational) |
| Finn et al. *Idiosynchrony: from shared responses to individual differences during naturalistic neuroimaging*. NeuroImage 215:116828 (2020) | [PR] ✓ (abstract-level) | A framework paper. Naturalistic stimuli evoke shared responses, and the **individual deviations from them are reliable and behaviourally meaningful**, not noise. It promotes inter-subject correlation (ISC) and inter-subject representational similarity analysis (IS-RSA). | methods |
| Thasarathan et al. *Universal Sparse Autoencoders*. arXiv 2502.03714 (v2 2026) | [PP] ✓ (OpenReview listing; venue not checked) | One sparse dictionary is trained jointly over several vision models. It yields concepts shared across models, plus concepts specific to one model. | G/D |
| Lindsey, Templeton, Marcus et al. *Sparse Crosscoders for Cross-Layer Features and Model Diffing*. Transformer Circuits Thread, 2024 | [BLOG] ✓ | Dictionaries that read and write across layers or models. They separate shared from model-exclusive latents, and are used for base vs chat model diffing. | D |
| Geiger, Lu, Icard, Potts. *Causal Abstractions of Neural Networks*. NeurIPS 2021 | [PR] ✓ | Neural representations are aligned with variables of an interpretable causal model. **Interchange interventions** then test whether the representations play those variables' causal roles. BERT realises parts of a natural-logic causal structure; a weaker baseline model does not. | **C** |
| Zhang et al. *Inter-brain neural dynamics in biological and artificial intelligence systems*. Nature (2025), doi 10.1038/s41586-025-09196-4 | [PR] ✓ | In socially interacting mice, each animal's prefrontal activity splits into a **shared subspace** (dynamics shared across animals) and a **unique subspace**. GABAergic neurons hold a larger shared subspace. In AI agents, shared dynamics emerge *as social interaction emerges*. **Selectively disrupting the shared components reduces social actions.** | D + **C** (in agents) |

---

## 2. Connections, by research theme

Each entry has five parts:
1. what the work shows;
2. the method we could borrow;
3. how it connects to our results;
4. a candidate experiment;
5. alternative explanations and controls.

### A. Shared representations, different downstream processing

**A1. Shared subspaces engaged in task-specific ways.**
Sources: Tafazoli et al. 2026 [PR] ✓. Also Driscoll, Shenoy, Sussillo, *Nat Neurosci* 27:1349 (2024) [PR] ✓, and Yang et al., *Nat Neurosci* 2019 [PR] (mem).
1. **Shows.** Task-relevant information sits in subspaces reused across tasks. Task belief selects which subspace is read and how it maps onto action. In multitask recurrent networks, tasks are built from reusable "dynamical motifs" (Driscoll et al.).
2. **Borrow.** Identify a subspace in task 1, then test it (a) by decoding in task 2 and (b) causally, by intervening in task 2. Show that a separate "task variable" decides which shared subspace is routed to the output.
3. **Our results.**
   - H-064 / SC-1: attention at about 55% depth carries *which rule applies*, without the operands' result.
   - H-057: one code serves synonymous wordings.
   - Together these look like "task belief selects the computation applied to shared operand representations". But only in Qwen, and only as sufficiency; SC-3 tests necessity.
4. **Experiment (shared operand subspace, different use).**
   - Find a magnitude-comparison subspace at the operand positions while the model applies *max*, using DAS or a difference-of-means direction.
   - Test whether the *same* subspace is causally used when the same operands feed *min*, *sort ascending*, *is a > b?* and *subtract smaller from larger*.
   - Patching the comparison value inside the subspace should flip each task's answer in its own task-specific way (max → other operand; "is a > b" → Yes/No).
   - Then cross-model: does the subspace found in model A, mapped into B, play the same role in B's tasks? That is level C, not just G.
5. **Controls.**
   - The subspace could carry operand *identity* rather than the comparison. Use operand pairs with the same order relation but different values.
   - Makelov et al. (below) apply: a patch can work through a dormant parallel path. Measure the effect when patching only the component within the model's natural activation span.
   - Random subspaces of the same rank. Several layers.

**A2. Same representation, different associations or pathways.**
Sources: Geva et al., *Dissecting recall of factual associations*, EMNLP 2023 [PR] (mem); Hernandez et al., *Linearity of relation decoding*, ICLR 2024 [PR] (mem).
1. **Shows.** Factual recall runs in steps:
   - MLPs enrich the subject;
   - attention carries the relation to the last token;
   - attributes are extracted.
   Relation decoding is often approximately linear (Hernandez et al.).
2. **Borrow.** Separate the *entity representation* (shared?) from the *relation pathway* that reads it, which may be model-specific. Estimate a linear relation operator per model and compare operators after mapping the entity spaces.
3. **Our results.**
   - Phase 1: the subject token carries identity, not in-context facts. Transfer ≈ self-swap, yet the readout subspace fits poorly (R² ≈ 0).
   - This fits "entity code shared up to rotation; each model reads it with its own relation operators".
4. **Experiment.** For entities with ≥ 5 known relations, fit per-model linear relation operators (LRE-style) at the subject position. After mapping A's subject state into B:
   - does B's operator applied to the mapped state give the right attribute?
   - do A's and B's operators *themselves* correspond under the same map?
   Operators correspond → shared pathway. Only entities correspond → shared representation with model-specific pathways.
5. **Controls.**
   - Relations whose attributes have low base rates.
   - Pair the operator check with behaviour.
   - Hewitt & Liang (2019) [PR] (mem) control tasks: decodability is not use.

### B. What do rule representations encode?

**B1. Function vectors and task vectors.**
Sources: Todd et al., ICLR 2024 [PR] ✓; Hendel et al., EMNLP Findings 2023 [PR] (mem).
1. **Shows.**
   - A few attention heads carry a compact "function vector" (FV) of an in-context task.
   - FVs trigger the task in unrelated contexts, act most strongly in middle layers, and partly encode the *output space*. That output-space information alone does not reconstruct an FV.
   - FVs can partly be summed into composite tasks.
2. **Borrow.**
   - Head-level localisation by average indirect effect.
   - The **output-space control**: how much of a code is just "which answers are plausible"?
   - **Composition**: summing codes for new tasks.
3. **Our results.**
   - Our rule code (H-048, H-057, H-060) is close to an FV for *in-context definitions* rather than demonstrations.
   - The output-space explanation is a live alternative for H-057 (synonyms share an output set).
   - H-060 argues against it partly: "not smaller" behaves like *max*, while *max* and *min* share an output space.
4. **Experiment (code content via composition).**
   - Do summed or chained codes for two rules produce their *composition*, e.g. "swap the operands, then apply max"?
   - If they do: the codes carry *operations*.
   - If they produce the union of outputs: the codes carry *output-space* information.
5. **Controls.**
   - Output-space-matched rule pairs.
   - Norm-matched random codes.
   - A behavioural gate: models must compute the composition from text first.

**B2. Mathematical vs conceptual vs linguistic vs procedural vs interpreted** (the user's B, designed here).
Method sources: Bernardi et al., *Cell* 183:954 (2020) [PR] ✓ (cross-condition generalisation, CCGP); Stolfo et al., EMNLP 2023 [PR] ✓; Nikankin et al., *Arithmetic without algorithms*, ICLR 2025 [PR] (mem).
1. **Shows.**
   - **CCGP:** a decoder trained in one condition and tested in another measures *abstraction* separately from decodability (Bernardi et al.).
   - **Stolfo et al.:** in arithmetic, attention moves operand information to the last token and late MLPs compute the result. This mirrors our H-064 bands, so our "compute" band may simply be the known arithmetic circuit.
   - **Nikankin et al. (mem):** LMs do arithmetic with a "bag of heuristics" rather than one algorithm, so "procedure" may not be a single route.
2. **Borrow.** CCGP to measure abstraction; intermediate-value probing to detect the route.
3. **Our results.**
   - H-057: synonyms share a code.
   - H-060: the code follows the computation under negation.
   - H-051: in Qwen, codes of formulas follow the *textual edit*.
   - These already point two ways: meaning-level for wording variation, form-level for formulas. A factorial design can settle which applies when.
4. **Experiment (factorial rule-content test, reusing the H-057 code-switch machinery).** Wordings of the queried rule vary on four separable factors:

   | contrast | example pair | separates |
   |---|---|---|
   | same function, same procedure, different words | "the larger of a and b" / "the bigger of a and b" | linguistic |
   | same function, different procedure | "the larger of a and b" / "a + b − the smaller of a and b" | procedure (the user's example) |
   | same function, conceptually negated | "the larger" / "whichever is not smaller" | conceptual (H-060) |
   | similar words, different function | "the larger" / "the smaller" | linguistic overlap without equivalence |
   | same text, model misreads it | wordings a model systematically mis-executes | *interpretation*: does the code follow the true rule or the model's own (mis)computation? |

   - **Measures:** code interchange E (H-057 method) between members of each pair; CCGP of a rule decoder across wordings; for the procedure contrast, whether an intermediate *a+b* value is decodable or patchable at the question in the "a+b−min" wording only.
   - **Predictions it can separate:**
     - Code = outcome/function: E ≈ 1 within every same-function pair, including different procedures.
     - Code = procedure: E is high for synonyms and low for max vs a+b−min.
     - Code = interpretation: on misread items, the code follows the model's output, not the stated rule.
5. **Controls.**
   - **Competence gate:** small models may not compute "a+b−min" correctly. That alone would make the codes differ. Gate per item and per model.
   - Token-length matching.
   - The output-space control from B1.
   - Several layers.
   - Report the misinterpretation cell only where misreads are systematic (≥ 70% of the time on the same items).

**B3. Symbolic mechanisms as a competing stage account.**
Source: Yang et al., *Emergent Symbolic Mechanisms Support Abstract Reasoning in LLMs*, ICML 2025 [PR] ✓.
1. **Shows.** Three head types in sequence: early "symbol abstraction" heads turn tokens into abstract variables, then "symbolic induction" heads, then "retrieval" heads.
2. **Borrow.** Head-level causal tests of abstraction (tokens replaced by abstract role variables).
3. **Our results.** A different decomposition of the same depth range as our Encode → Select → Interpret → Compute → Deliver. It is evidence that "stages" are found by several groups, with different boundaries depending on task. That is a reason *not* to fix our five-stage version.
4. **Experiment.** Run their identification method on our rule tasks in two families. Do "symbol abstraction" heads sit in or before our b4 selection band? A mismatch would be informative.
5. **Controls.** Their tasks are pattern-completion; ours are stated definitions. Differences could be task-driven.

### C. Measuring shared vs model-specific components

**C1. Similarity metrics need baselines, and fail in known ways.**
Sources: Koepke et al. [PP] ✓; Herbst et al. [PP] ✓; Davari et al., *Reliability of CKA*, ICLR 2023 [PR] ✓; Ding, Denain, Steinhardt, NeurIPS 2021 [PR] (mem); Kornblith et al., ICML 2019 [PR] (mem).
1. **Shows.**
   - Mutual-kNN alignment depends on k relative to dataset size, and on one-to-one pairing (Koepke et al.).
   - Depth and width confound metrics; same-modality ceilings are needed (Herbst et al.).
   - CKA can be manipulated by a few outliers or by transformations that leave function unchanged (Davari et al.).
   - Metrics differ in sensitivity and specificity to functionally relevant changes (Ding et al.).
2. **Borrow.**
   - k-scaling curves.
   - Same-modality and same-family ceilings, next to our random floors.
   - Outlier-robust metrics (we already filter outlier states: D-012b, D-014).
3. **Our results.**
   - H-027 / H-033 (vision ↔ LM, G) used RSA and kNN on ≤ 116 concepts with one-to-one pairing, which is exactly the regime Koepke et al. say inflates alignment.
   - H-012 already found geometry ranks transfer but misses its optimum.
4. **Experiment (calibrate existing claims; cheap, cache only).**
   - Recompute H-027 and H-033 with a k-sweep.
   - Add a non-bijective version: several captions or images per concept, plus distractor concepts.
   - Add a same-modality ceiling: LM–LM and vision–vision on the same concepts.
   - Report each as a fraction of the ceiling. This could *weaken* an existing claim, which is why it is worth doing.
5. **Controls.** The random-model floors we already use. Concept frequency.

**C2. Decomposing shared and individual structure: neuroscience methods.**
Sources: Feilong & Haxby et al., *The individualized neural tuning model*, *Imaging Neuroscience* 2023 [PR] ✓; Haxby et al., *Neuron* 2011 (hyperalignment) [PR] (mem); Chen et al., NeurIPS 2015 (shared response model) [PR] (mem); Safaie et al., *Nature* 623:765 (2023) [PR] ✓; Finn et al. 2020 [PR] ✓.
1. **Shows.**
   - **INT model:** each brain's response = shared stimulus information × an individual tuning function. The individual part is reliable across independent data, predicts that person's responses to new stimuli, and is distinctive between people.
   - **Safaie et al.:** after aligning latent dynamics (CCA), animals performing the same behaviour share their dynamics, even though neuron-level activity differs.
   - **Finn et al.:** individual deviations are signal, not noise.
2. **Borrow.** Fit `state_m(x) ≈ W_m · S(x) + R_m(x)` across models. Then:
   - **reliability of the residual R_m:** split stimuli in half; is the model-specific part stable and predictive on held-out stimuli?
   - **IS-RSA** between models: does pairwise representational distance predict pairwise *behavioural* distance (error patterns)?
3. **Our results.**
   - Our GCPA "how many shared dimensions" analysis (Structure step) gives the shared part only.
   - H-003 found the model-specific leftover predicts that model's errors *worse* than the shared part. That is one test, and in the INT framing it was a test of the residual's *function*, not its *reliability*.
   - Phase 1: errors are shared across models.
4. **Experiment (shared/specific decomposition with reliability; cache only, cheap).** Per layer band and stimulus family (objects, relations, rules, institutional concepts):
   - (a) variance explained by the shared component vs the model-specific component, with a held-out-stimulus fit;
   - (b) split-half reliability of the model-specific residual (noise ceiling);
   - (c) whether the residual predicts that model's own behaviour on held-out items better than other models' residuals do (a model-specific *function*);
   - (d) IS-RSA across 8–10 models (28–45 pairs; Mantel permutation test).
   This answers "how much is shared and how much specific" with a reliability check, rather than by assuming the residual is noise.
5. **Controls.**
   - Non-independence of model pairs: permutation tests, plus a family-level analysis.
   - Width differences: fit the same rank across models.
   - Random-init models as the floor for "reliable but meaningless" structure (architecture-driven).

**C3. Universal sparse dictionaries and crosscoders, and their artefacts.**
Sources: Thasarathan et al. [PP] ✓; Lindsey et al. 2024 [BLOG] ✓; Lan et al., *SAEs reveal universal feature spaces across LLMs*, arXiv 2410.06981 [PP] ✓; Minder et al., *Overcoming sparsity artifacts in crosscoders*, arXiv 2504.02922 [PP] ✓; Gurnee et al., *Universal neurons in GPT2*, arXiv 2401.12181 [PP] ✓ (OpenReview listing).
1. **Shows.**
   - Joint dictionaries recover shared plus model-specific features (USAE, crosscoders).
   - SAE features matched by activation correlation show high cross-model similarity (Lan et al.).
   - **Minder et al.:** the standard L1 crosscoder loss creates *spurious* "exclusive" latents. BatchTopK training and causal checks fix much of this.
   - **Gurnee et al.:** across GPT-2 seeds, only a small fraction of neurons are universal (mem: about 1–5%).
2. **Borrow.**
   - A crosscoder or USAE on our cached activations for *rule* stimuli, trained with BatchTopK.
   - Every "shared" or "exclusive" latent checked causally by steering each model with the latent's own decoder.
3. **Our results.**
   - H-049: in OLMo and SmolLM, "any overlapping direction works as well as the code". That could mean the rule is represented in a distributed or model-specific way.
   - A dictionary method could show whether a sparse shared rule latent exists in those models.
4. **Experiment.**
   - BatchTopK crosscoder on three families' late-question states for the 10 library rules × wordings.
   - Count latents that are shared, exclusive to one model, or exclusive to a family.
   - Steering test per latent in each model it decodes for: causal equivalence (C).
5. **Controls.**
   - Dictionary size sweep.
   - Seed stability of the dictionary itself.
   - Exclusive latents must survive Minder et al.'s latent-scaling check.
   - CPU feasibility: small (≈ 10⁵ tokens, d ≤ 2048). Feasible, but a few hours on CPU.

**C4. Causal equivalence as a formal target.**
Sources: Geiger et al. 2021 [PR] ✓; Geiger et al., DAS (CLeaR 2024) [PR] (mem); Makelov, Lange, Nanda, arXiv 2311.17030 (ICLR 2024) [PR] ✓.
1. **Shows.**
   - Interchange interventions test whether a representation plays a high-level variable's role; DAS *learns* the subspace (Geiger et al.).
   - **Makelov et al.:** subspace patching can produce the target behaviour by activating a *dormant parallel pathway* that is causally disconnected from normal processing. This is an interpretability illusion. They list the extra evidence needed for a faithful subspace.
2. **Borrow.**
   - Write the Select/Compute account as an explicit causal model. Score it by interchange-intervention accuracy (IIA) in each model.
   - "Causal equivalence across models" = the same high-level variable realised (high IIA) in both, *and* the mapped A-subspace intervenes on B's variable.
3. **Our results.**
   - Most of our F-level results (H-038, H-057, H-060) are full-state or difference-vector patches. Makelov's illusion is a real alternative for code-*sufficiency* claims.
   - H-048 (necessity, by swapping only the code direction, with size-matched controls) is the kind of evidence that guards against it. Both kinds are needed per model.
4. **Experiment.**
   - Re-test H-057 restricted to the component of the code that lies inside each model's natural activation span on rule prompts.
   - Pair it with necessity in the same model.
   - Effects that survive only with the out-of-span component are flagged as possible illusions.
5. **Controls.** Rank-matched random subspaces. The natural-span projection fitted on separate stimuli.

**C5. Same function, different implementation.**
Sources: Maheswaranathan et al., NeurIPS 2019 [PR] ✓; Ostrow et al., NeurIPS 2023 (DSA) [PR] ✓; Zhong et al., *The Clock and the Pizza*, NeurIPS 2023 [PR] ✓; Chughtai, Chan, Nanda, ICML 2023 [PR] ✓.
1. **Shows.**
   - **Maheswaranathan et al.:** RNNs trained on the same task differ in *geometry*, which depends on architecture, but share *fixed-point topology*.
   - **Ostrow et al. (DSA):** systems are compared by their dynamics; geometry alone can mislead.
   - **Zhong et al.:** same task, different algorithms ("clock" and "pizza"), with a continuum between them.
   - **Chughtai et al.:** networks learn from one family of algorithms, but *which* circuits, and in what order, is arbitrary per run.
2. **Borrow.** Compare models by their **causal profile**, not by states: which component, at what relative depth, is necessary or sufficient for each function.
3. **Our results.** We already have partial causal profiles:
   - K-locus (H-053): 4/5 models share an attention read-in window; Qwen-3B differs;
   - SC-1, SC-3 (select/compute bands);
   - Dyn-1 (switch at the content word);
   - LS-2 (late copy).
   Qwen-3B's spread-out read-in, and SmolLM's different capture behaviour, look like "same function, different implementation".
4. **Experiment (causal-profile similarity vs geometric similarity).**
   - For 6–7 models, build a standard battery of band × component necessity maps on the same tasks.
   - Compute model × model similarity of causal profiles. Correlate with geometric similarity (CKA/RSA) and with behavioural similarity.
   - Readings: geometry ≠ causal profile → "same function, different implementation" is common. Agreement → geometry is informative about function at this scale.
5. **Controls.**
   - Relative-depth binning (different depths).
   - Behavioural-gate parity: compare only tasks every model performs.
   - Random-init models.

### D. Interaction and representational reorganisation

**D1. Shared vs unique subspaces created by interaction.**
Sources: Zhang et al., *Nature* 2025 [PR] ✓; Stephens, Silbert, Hasson, *PNAS* 2010 [PR] (mem).
1. **Shows.**
   - During interaction, each individual's activity splits into a shared and a unique subspace.
   - In AI agents, the shared part *emerges with* social interaction, and disrupting it reduces social behaviour: a causal, not only geometric, role.
   - Speaker–listener coupling predicts comprehension (Stephens et al.).
2. **Borrow.**
   - Partition each system's state into a shared subspace (CCA across partners during the interaction) and a unique subspace.
   - *Ablate each separately* and measure joint-task and solo-task performance.
3. **Our results.**
   - Block E (C1/C2) measured information transfer only.
   - H-036: replacement past a threshold, with no opposition.
   - Dyn-1: the later statement wins.
   None of these tested what the recipient *keeps* afterwards.
4. **Experiment.** Below (D3) as part of the reorganisation design.
5. **Controls.** A shared subspace can arise simply from a shared stimulus. Zhang et al. separate self- and other-driven behaviour; we would use input-matched non-interacting pairs as the baseline.

**D2. Learning theory for replacement vs coexistence vs integration.**
Sources: McClelland, McNaughton, O'Reilly, *Psych Review* 1995 (complementary learning systems) [PR] (mem); Saxe, McClelland, Ganguli, *PNAS* 116:11537 (2019) [PR] ✓; Frankle et al. ICML 2020 (linear mode connectivity) and Ainsworth et al. ICLR 2023 (Git Re-Basin) [PR] (mem); Fauconnier & Turner (conceptual blending) [TH] (mem).
1. **Shows.**
   - **Complementary learning systems:** focused learning of new information interferes with old (replacement). Interleaved learning integrates it.
   - **Saxe et al.:** deep networks learn hierarchical structure in stage-like transitions set by the statistics of the input.
   - **Model-merging work:** independently trained networks are often mergeable only after permutation alignment, i.e. correspondence up to symmetry.
   - **Conceptual blending:** a *theory* of new emergent structure from two input spaces; not an experimental result.
2. **Borrow.** *Training-regime levers* that theory says decide the outcome: focused vs interleaved, distillation vs merge vs communication. These turn replacement / coexistence / reorganisation into manipulable outcomes, not post-hoc labels.
3. **Our results.**
   - H-036: replacement acts as a threshold with no opposition, within a forward pass.
   - A-persist: injected codes do not persist; written examples do.
   Persistence requires *weights* to change. Our frozen-model interventions cannot show reorganisation in principle.
4. **Experiment (D3).**
5. **Controls.** Listed in D3.

**D3. A design for reorganisation (the user's strongest-experiment criteria).**
- **Systems.** Two copies of a small model (Pythia-70M/160M or SmolLM2-135M; ungated; CPU-trainable with LoRA). Each learns a different synthetic world:
  - A: rule R₁ over entities E₁ (e.g. a made-up kinship relation);
  - B: rule R₂ over E₂ (e.g. a made-up ownership relation);
  - the two worlds are linked by a bridge entity set.
- **Integration channels**, with matched data and compute:
  - (i) distillation of B into A (text channel);
  - (ii) weight merge after alignment;
  - (iii) a trained activation channel from B into A;
  - (iv) baseline: one model trained on the union of the raw data, i.e. the "simple combination" the user's emergence criterion (2) asks us to beat;
  - (v) the same with interleaved vs focused schedules.
- **What would count as reorganisation** (all measured after the channel is removed):
  1. **Persistence:** performance holds without the partner.
  2. **Preservation:** A-only and B-only probes and behaviour stay at their solo level, i.e. no replacement.
  3. **New relation:** composed queries (R₁ ∘ R₂ through the bridge) that neither system saw composed and neither alone can answer.
  4. **New structure:** a representation of the composed relation that is *not* a linear combination of A's and B's pre-integration subspaces. Test: the variance of the composed-relation readout falls outside the span of both systems' pre-integration states, and ablating that new component removes the composed inference but not R₁ or R₂ alone.
  5. **Novel inference:** transfer to new bridge entities.
- **Outcome definitions, fixed in advance:**
  - **Replacement:** criterion 2 fails for one source.
  - **Coexistence:** 1 and 2 hold, 3 fails.
  - **Reorganisation:** 1–4 hold.
  - **Integration with emergence:** 1–5 hold.
- **Controls:**
  - Union-trained baseline (iv), which is essential.
  - Random-partner model (a partner trained on a world unrelated to the bridge).
  - Parameter- and step-matched solo training.
  - Several seeds.
- **Alternative explanations:**
  - Composition may come from generic in-context reasoning rather than new structure. Test with a model that never saw either world plus both rules as text.
  - Linear-span tests depend on rank. Use a held-out stimulus fit.

This is the most expensive direction and the one closest to the user's theory, so it needs its own design review before any compute is spent.

**D4. Latent communication: a conflicting result to reconcile.**
Source: Ramesh & Li, *Communicating Activations Between LM Agents*, ICML 2025 [PR] ✓.
1. **Shows.** Combining one LM's intermediate activation with another's (sum, mean or replace) beats natural-language communication by up to 27%, at under a quarter of the compute, on coordination games and reasoning benchmarks.
2. **Borrow.** Their combination functions f (adding rather than replacing), and their task types.
3. **Our results.** Ours point the other way:
   - H-010: a text hint beats a latent state for discrete facts (74–85% vs 12–20%);
   - the COM-1 smoke: decodable content in a mapped state is not used by the receiver.
   Our tests were cross-family with replacement; theirs were largely within a model family, with additive combination (mem: check their model pairs).
4. **Experiment.** A COM-1 follow-up crossing channel (text, replacement latent, additive latent) × pairing (same model, same family, cross-family) × content type (discrete fact, graded quantity, task state).
5. **Controls.** Matched information budget, as in COM-1. Accuracy, not agreement.

### E. Functional development over training

**E1. Independent runs and checkpoints.**
Sources: van der Wal et al., *PolyPythias* (50 pre-training runs), ICLR 2025 [PR] ✓; Chughtai et al. 2023 [PR] ✓; Saxe et al. 2019 [PR] ✓; Olsson et al. 2022 (induction-head phase change) [BLOG/PP] (mem).
1. **Shows.**
   - PolyPythias provides many seeds per size with checkpoints, so *independent runs of the same architecture* exist and are ungated.
   - Circuits and their order of development vary between seeds (Chughtai et al.).
   - Capabilities can appear in abrupt phase changes (Olsson et al.).
2. **Borrow.** Seeds separate "the same architecture and data, different run" from architecture differences. That is the cleanest test of whether convergence is forced or incidental.
3. **Our results.** H-019 (G only): similarity to other models goes from about 0.33 to about 0.90 within the first 1–6% of training. Plan item 11's *functional* half was never run.
4. **Experiment (does function lag geometry?).** For 3–5 PolyPythia seeds at 160M (and 410M if feasible), at about 10 checkpoints:
   - (a) cross-seed RSA/CKA on our stimulus bank;
   - (b) cross-seed functional transfer:
     - Plato's Key-style subject swap;
     - rule-code swap, once rules are followed;
   - (c) per-seed causal profile (C5).
   Readings:
   - geometry converges at 1–6% but function converges later or never → geometric convergence does not imply functional convergence;
   - both together → they are coupled.
5. **Controls.**
   - Behavioural competence per checkpoint: function is undefined before the task is learned.
   - Same-seed adjacent-checkpoint similarity as the ceiling.
   - Random init as the floor.
   - CPU feasible: 160M forward passes only.

### F. Processing stages (kept as a working hypothesis)

- **Supporting decompositions from others:**
  - Geva et al. (fact recall: enrichment → relation propagation → extraction);
  - Stolfo et al. (operand routing by attention → MLP computation);
  - Yang et al. (abstraction → induction → retrieval);
  - Dumas et al., ACL 2025 [PR] ✓ (language-agnostic concept vs output language, separable by patching).
- **The boundaries differ by task in every study.**
- **Against a universal staged architecture:**
  - Chughtai et al. (arbitrary circuits);
  - Zhong et al. (multiple algorithms);
  - our own H-053 Qwen-3B exception, H-061 (capture is model-specific), and Dyn-4b (SmolLM fails the gate).
- **Suggested test:**
  - Treat each stage as a *causal variable* in a high-level model (C4).
  - Ask per model whether it is realised (IIA), at what relative depth, and in what order.
  - "Same order, different depth" and "different order" are both informative outcomes.
- **Dumas et al.:** concept and output language separate when patched at the last token of a *source* prompt. Our H-062 second half found that at the answer position the language is set first. Replicating their protocol in our models would show whether the difference is about position or about method.

---

## 3. Connections between fields that look overlooked

1. **Individual-differences neuroscience → model populations.**
   - INT, hyperalignment and IS-RSA were built for exactly the shared-vs-specific question, with reliability tests for the idiosyncratic part.
   - ML representation-similarity work mostly reports one similarity number, and treats the residual as noise or ignores it.
   - Applying reliability tests to *model-specific* residuals (C2) is cheap with our cache, and as far as this search found, rarely done.
2. **Task-belief routing (Tafazoli) ↔ rule selection in LMs (H-064).**
   - Both describe a selection signal that decides which shared representation feeds which output.
   - The monkey work has a belief-*updating* dynamic; our Dyn-1 recency results could be read as belief updating.
   - A test: does the selection-band state track a graded belief under ambiguous or conflicting rule statements (e.g. hearsay), rather than a winner-take-all switch?
3. **Shared-subspace ablation during interaction (Zhang) ↔ integration criteria.**
   - Zhang et al. supply the causal test our Block E lacks: ablate the shared part and see whether joint behaviour falls while solo behaviour stays.
4. **Dynamical similarity (DSA, fixed-point topology) ↔ transformer depth-wise processing.**
   - The residual stream across layers is a discrete-time trajectory.
   - Comparing models by their *layer-to-layer dynamics* rather than per-layer states is a tool not yet used in our lab. It might detect "same procedure, different coordinates" where CKA can't.
5. **Unpaired alignment (Schnaus) as a test of geometry's sufficiency.**
   - If our cross-family rule-code maps (H-038) can be recovered *without pairs*, the correspondence is carried by geometry alone.
   - If they can't, our paired maps may carry task information into the alignment, which is a hidden confound in F-level claims.

---

## 4. Candidate next directions (provisional; to be re-ranked when Phase 2 completes)

Ranking criterion, as asked: resolve methodological ambiguity before scaling; prefer tests that separate competing explanations. Costs are for the CPU container and Mac.

| rank | direction | main question | why this rank | cost |
|---|---|---|---|---|
| 1 | **Calibrate existing similarity claims** (C1) | Do H-027/H-033 survive k-scaling, non-bijective data and same-modality ceilings? | Could weaken current claims. Cheap. Required before building on them. | cache only, hours |
| 2 | **Shared/specific decomposition with reliability** (C2) | How much is shared, how much specific, and is the specific part reliable and functional? | Directly the central question. Cheap. Uses neuroscience methods with known validity. | cache + small forward passes |
| 3 | **Rule-content factorial** (B2 + B1 output-space control) | Does the rule code encode function, procedure, wording or interpretation? | Resolves the main ambiguity in our strongest result family (H-057/H-060). | ~1 day of forward passes per 3 models |
| 4 | **Causal-profile vs geometric similarity** (C5 + C4 illusion checks) | Same function, different implementation? Are our sufficiency results illusions? | Reuses SC-3/K-locus machinery. Needed before claiming cross-model causal equivalence. | medium |
| 5 | **Geometry vs function over training, across seeds** (E1) | Does functional convergence follow geometric convergence? | Fills item 11's missing half. Uses independent runs. | medium (CPU, 160M) |
| 6 | **Shared operand subspace, different use** (A1) | Is one representation routed differently by task? | Strong link to Tafazoli. Depends on 3–4 for method. | medium |
| 7 | **Reorganisation through interaction** (D3) | Replacement, coexistence or reorganisation, by integration regime? | Closest to the user's theory, but needs training and a careful design. | high (CPU LoRA; a GPU would help, which is on the ask-list) |
| — | Crosscoder / USAE (C3), activation-communication reconciliation (D4), stage-variable IIA (F) | — | Valuable. Slot in after 1–4 show which questions remain open. | — |

**Explicitly not prioritised now:** scaling to 7–8B models. The ambiguities above, about metrics, illusions and what codes encode, would carry over to larger models unresolved.

---

## 5. Open items for this document

- Recheck the details of the (mem) sources before relying on them, especially Gurnee et al.'s universal-neuron fraction and Ramesh & Li's model pairs.
- Read the full texts of Koepke et al. and Herbst et al. for their exact baselines and metrics before C1 is designed.
- After SC-2 / SC-3 / COM-1: rewrite §4 with those results, and add a "what appears shared / specific / differently processed / changed by learning and interaction" summary, as the user requested in point 5.

---

## 6. Additions after the user's adjustments (2026-12-14, D-041)

§4's ranking is superseded by `docs/next_phase_picture.md` §6 (revised order: recalibration → rule-content factorial → competence-controlled causal comparison → decomposition pilot → COM-1 vs Ramesh & Li → optional error probing → seeds → reorganisation).

### Gröger, Wen, Brbic: "Revisiting the Platonic Representation Hypothesis: An Aristotelian View". ICML 2026, PMLR 306:36724–36766 (arXiv 2602.14486). [PR] ✓
- **Shows:**
  - Common similarity metrics are confounded by network scale: more depth or width inflates scores.
  - A permutation-based null-calibration turns any metric into a calibrated score with a right-tail permutation p-value. For layer-wise maxima, "aggregation-aware" calibration permutes consistently across all layers, so the max over layers is compared with a max over the null.
  - After calibration, global spectral convergence (e.g. CKA-type) largely disappears. *Local neighbourhood* similarity (mKNN-type), but not local distances, keeps significant cross-modal agreement.
  - Their proposed "Aristotelian Representation Hypothesis": convergence is in local neighbourhood relationships.
- **Borrow:**
  - the calibration procedure, including the aggregation-aware version, since our G1/G3b analyses report a best layer;
  - separate reporting of global vs local measures.
- **Link to our results:** H-027, H-028, H-033 and H-056 were scored uncalibrated, on small paired sets, often with best-layer selection. They are exactly the claims to recheck.
- **Experiment:** next_phase_picture §6 item 1.
- **Controls:** random-init floors (ours) in addition to permutation nulls. The two answer different questions: the permutation null asks about chance pairing, the random-init floor asks about architecture.

### Sun et al.: "Probing for Arithmetic Errors in Language Models". EMNLP 2025 (arXiv 2507.12379). [PR] ✓
- **Shows:**
  - Probes on hidden states predict whether the model's arithmetic answer will be correct.
  - Used as "weak oracles" for targeted re-prompting, they improve accuracy.
- **Borrow:** the probe-then-gated-re-prompt design.
- **Link to our results:** errors are shared across models (Phase 1). Also H-054: an internal readout tracks behaviour in 5/7 models.
- **Experiment:** optional item 6. It keeps three claims apart:
  - (a) the information is encoded;
  - (b) an external probe decodes it;
  - (c) the model itself monitors and corrects.

  Sun et al. show (a), (b) and externally-mediated correction. They do not show (c).
- **Related, seen but not checked in detail:** Zhang et al., "Reasoning models know when they're right" (OpenReview); arXiv 2604.22271, "How LLMs detect and correct their own errors" [PP].

### Ramesh & Li (ICML 2025), design note
They replace the receiver's **last-token** activation at an intermediate layer. COM-1 transplanted at the **noun** position, so it does not test their claim (D-041 point 6).
