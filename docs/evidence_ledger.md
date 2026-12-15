# Evidence ledger

*Created 2026-12-15 (D-044, M6). Groups hypotheses into **lines of evidence**. Results in one line share models, stimulus generator lineage and intervention method, so they are not independent of each other. Count independent support by lines, not by hypotheses.*

**Terms:**
- **Held-out:** new items from the same generator.
- **Replicated:** a new generator written from a frozen specification, **and** a model family not used in development. Nothing is replicated yet.

## Count of confirmed or supported hypotheses by line

| line | n | share |
|---|---|---|
| A | 19 | 43% |
| B | 6 | 14% |
| C | 5 | 11% |
| D | 1 | 2% |
| E | 3 | 7% |
| F | 9 | 20% |
| G | 1 | 2% |
| total | 44 | |

## Line A: in-context rules: rule states and rule codes (transplants, contrastive mean-difference vectors at query/label/final positions); invented-rule generators in lab/data/rules.py; Qwen-1.5B/3B, SmolLM-1.7B, OLMo-1B

| id | status | statement |
|---|---|---|
| H-017 | supported | In-context classification rules are not re-encoded at later rule positions: the label-property binding is read from the label tokens at answer time (late lookup |
| H-018 | confirmed_heldout | When a rule and an entity are in context, models attach the rule's property to the entity mostly by association, whether or not the entity satisfies the rule; l |
| H-020 | confirmed_heldout | Across models, transplanted rule states carry the label assignment at the label position, not the rule digested onto later tokens. |
| H-024 | confirmed_heldout | A rule whose label is a single token: its in-context state transplanted at the label positions changes another model's answer (label identity transfers across m |
| H-029 | confirmed_heldout | Within Qwen, the operator's processed state is linearly shareable across models once the map covers arithmetic text; earlier digested-part nulls (stitch S3, H-0 |
| H-031 | confirmed_heldout | Measured by replacement (carried information, not override), the digested operator state transplants across model families with arithmetic-covering maps. |
| H-037 | confirmed_heldout | At 75% depth the rule-dependent part of the query-token state transfers between Qwen models when the map is fit on twin differences of other rules (not with a w |
| H-038 | confirmed_heldout | At 75% depth the rule-dependent part of the query-token state transfers between model families (Qwen, SmolLM, OLMo) through a linear map fit on other rules' twi |
| H-039 | refuted | The late rule-dependent difference on query tokens transfers across models via a difference-fitted map for contrasts of kind (add vs multiply, operand order), n |
| H-040 | supported | The larger a rule's late rule-dependent difference relative to the state, the better an ordinary whole-state map carries it across models. |
| H-046 | confirmed_heldout | Within a model, the late (f 0.75) rule-identity code from invented-operator twins switches the same contrast stated in plain language |
| H-047 | confirmed_heldout | The late larger/smaller code from invented-operator number twins switches everyday comparison questions (size, weight, speed, height, duration) |
| H-048 | supported | A one-dimension-per-position rule-code direction at the query positions is necessary for an in-context invented rule: swapping only that component to its flippe |
| H-049 | alive | Swapping only the in-notation rule-code direction over the late band at a plain-language prompt's differing positions removes most of the plain-language contras |
| H-050 | dropped | Argument-swap rules (2a+b/a+2b, a*a+b/a+b*b, 10a+b/10b+a, ab+a/ab+b) share a code component that swaps a and b in OTHER swap rules' formulas (computational tran |
| H-051 | confirmed_heldout | A rule code carries the rule's textual edit more than its computation: codes from rules whose flipped text changes the same way (operator moves vs variables swa |
| H-052 | dropped | An in-context invented rule is read from the rule tokens into the query positions by attention in a narrow band (one eighth of depth) at a similar relative dept |
| H-053 | refuted | The in-context rule is read into the query positions by attention within a window of two adjacent eighths of depth located between 37.5% and 87.5%, across model |
| H-057 | confirmed_heldout | Across model families, an in-context rule's code (late query-position direction) transfers to other wordings of the same computation (max/min, sum/product parap |
| H-058 | dropped | When a question about one rule's symbol is answered with an adjacent other rule (capture), the queried rule is still represented at the question and can be stat |
| H-060 | confirmed_heldout | Where a model follows max/min worded through the opposite concept ('whichever is not smaller'), its rule code points the way of the computation (max), not of th |
| H-064 | supported | Selecting which in-context rule applies and computing its result are carried by different bands, selection first: the selection band restores the rule with the  |
| H-067 | alive | Selecting an in-context rule and computing its result happen at different depths, selection first, across model families (no capture needed). |
| H-068 | alive | The b4 attention (selection) and b6 MLP (computation) bands found sufficient in SC-1 are also necessary in uncaptured runs: mean-ablating them at post positions |
| H-069 | refuted | Asymmetric containment of rule codes: concept-worded max/min codes switch procedurally worded max/min rules (ratio 0.98-2.7), but the procedural rules' own code |
| H-070 | confirmed_heldout | A rule code that switches 'the first of a and b' to 'the second of a and b' acts by operand position when added to max/min rules: it moves max->min where a>b an |
| H-071 | confirmed_heldout | In competent models, the max/min rule code acts as a size criterion over the candidates present: it transfers to two-digit numbers and to animals ordered by wor |
| H-073 | supported | In competent models the size-criterion and position-criterion rule codes are separately necessary (double dissociation under ablation), and the size code acts o |
| H-074 | alive | Held-out confirmation of H-073: double dissociation under rank-3 ablation (C1/C2) and the size code shifting a neutral rule (C3). |
| H-075 | refuted | The size and position rule codes converge on a shared low-rank (rank 1-3) late final-position selection stage that mediates both. |
| H-076 | alive | By depth 0.85 each rule code effect is carried in the final-position state as an item-specific change partly aligned with the answer token unembedding, not a sh |
| H-077 | alive | After depth 0.75 the size codes are never mediated by the position code late direction, and by 0.95 are carried at the final position partly as the specific ans |

## Line B: language, form and word senses: cross-form patching, translation/paraphrase/sense sets; same LMs

| id | status | statement |
|---|---|---|
| H-014 | supported | There is a mid-depth band where a word state is closer to its translations than to other concepts, in every trained model >=1B. |
| H-015 | supported | Word senses are separated in mid layers of trained models (same-sense closer than other-sense). |
| H-041 | confirmed_heldout | A layer band exists where content is invariant across forms of expression geometrically and functionally (cross-form patch >= 0.8 of same-form). |
| H-042 | confirmed_heldout | Output language/register steering and task computation are doubly dissociable in 1-3B Transformers. |
| H-045 | confirmed_heldout | Stored fact differences are form-independent across formats within English but language-specific (German) before retrieval |
| H-062 | alive | Retrieved content at the answer position is free of the input's language (facts, question); the output language is a separate component of that state. |
| H-065 | confirmed_heldout | The last retrieval step writes the value as worded in the recipient's own facts (language-specific copy); a foreign-output-language donor escapes being overwrit |

## Line C: vision -> LM: DINOv2/ViT/CLIP + LMs; RSA, ridge maps, injection; rendered scenes, Tiny-ImageNet, flags

| id | status | statement |
|---|---|---|
| H-027 | confirmed_heldout | Vision encoders trained without text (DINOv2-small, supervised ViT) share class-level similarity structure with language models beyond low-level image statistic |
| H-028 | confirmed_heldout | For conventional symbols (flags), image-only vision models share little geometry with LMs (far less than for objects); a text-trained vision model (CLIP) recove |
| H-033 | alive | Image-only vision encoders and language models share relational organisation (layout types: vertical-gap, contact, horizontal, size) beyond what pixel layout gi |
| H-034 | confirmed_heldout | At shallow depth a relation's object can be passed between model families as mapped internal states, as well as the recipient's own states, object-specifically; |
| H-035 | confirmed_heldout | LMs use relation-kind information mapped from image-only vision encoders: injected at mid depth it shifts their verbal relation choice toward the depicted relat |
| H-056 | refuted | Within one photo domain (Tiny-ImageNet), image-only vision models share less class geometry with language models for convention-defined classes (uniforms, role  |
| H-063 | confirmed_heldout | Image-only vision encoders bind spatial role to the object: an object's own patch features carry whether it is the top or the bottom one, beyond its absolute he |
| H-066 | dropped | Language models use the spatial role that image-only vision encoders bind to an object: mapped into the object's token, it decides which object the LM names as  |

## Line D: conflict/resistance: rule generator shared with A; steering and conflicting statements

| id | status | statement |
|---|---|---|
| H-036 | confirmed_heldout | A recipient's resistance to a conflicting foreign rule state is a strength threshold, not opposition: nothing pushes B back past its own rule, and B's own confl |
| H-054 | alive | When two conflicting in-context rule statements precede a question, the later one wins, and the final-layer internal rule coordinate at the question tracks the  |
| H-055 | refuted | Within a model family, larger models discount a conflicting rule attributed to hearsay ('Rumour has it', 'Someone claimed') more than smaller ones do. |
| H-059 | alive | Symbol capture (a question answered with the adjacent other rule) arises where the question reads in its rule through attention, in one mid-to-late band: patchi |
| H-061 | refuted | Symbol capture is an adjacency effect: a question about symbol T is captured by the rule stated right before it; it disappears when T's rule is adjacent and fal |

## Line E: communication between models: text vs mapped latent channels; synthetic worlds and attribute tasks

| id | status | statement |
|---|---|---|
| H-022 | confirmed_heldout | Through a text channel, how much model B updates toward model A's information depends on what A's message says, not on which model sent it (no compatibility eff |
| H-023 | confirmed_heldout | Through a linearly mapped late final-position state, another model's content moves B much less than B's own state does (latent channel is source-dependent, unli |
| H-025 | confirmed_heldout | With a linear map fit on same-format prompts from other worlds, a late final-position state moves another model (incl. cross-family) nearly as much as its own s |
| H-043 | refuted | A narrator with access to the doer's internal state predicts the doer's correctness better than the doer's own confidence and better than a text-only narrator. |
| H-044 | proposed | Latent communication beats verbal reports only for graded content, not for discrete facts. |

## Line F: shared vs private facts (Phase 1, Plato's Key line): Procrustes/ridge/decomposition on subject-token states

| id | status | statement |
|---|---|---|
| H-005 | supported | Text majority voting is a better reliability tool than pooled latent states; text disagreement detects errors better than state spread. |
| H-006 | confirmed_heldout | A linear next-token head trained on one model's layer transfers to a same-family sibling through a Procrustes rotation with >= 0.70 retention. |
| H-007 | confirmed_heldout | Deep donor states deliver the donor's retrieved knowledge, not only subject identity (transfer on facts B does not know, including truly unknown ones). |
| H-008 | supported | 'Transfer > self-swap' in some M1 pairs is a layer effect (deep state into shallow layer), not a donor effect. |
| H-009 | supported | Facts given in context are not carried by the subject token's state (counterfactual in-context facts do not transfer through it). |
| H-010 | supported | For discrete facts a short text hint transfers more than an aligned latent state of any size. |
| H-011 | supported | Self-swap and transfer depend on a low-dimensional readout subspace of the recipient's subject state; Procrustes R^2 ~ 0 because alignment is good inside that s |
| H-012 | supported | Layer-wise geometric agreement (CKA/RSA/mKNN) ranks layer pairs by cross-model swap transfer, but its optimum differs from the transfer optimum. |
| H-013 | confirmed_heldout | The phase-1 deep-donor -> shallow-recipient offset is functional, not geometric: geometric best partners sit at equal relative depth. |
| H-072 | alive | Model-specific residuals of subject-token states (beyond what other models predict) are reliable across contexts and relevant to the model's own idiosyncratic b |

## Line G: affect words vs human ratings (NRC VAD)

| id | status | statement |
|---|---|---|
| H-021 | confirmed_heldout | Affect (valence, arousal, dominance as rated by humans) is linearly present in word states of trained models, valence most; models share affect-word geometry wi |

## Unassigned (proposed, dropped or refuted early hypotheses)

| id | status | statement |
|---|---|---|
| H-001 | replicated | A rotation + scale fit on centred subject-token states lets a recipient 1-3B model use a donor's subject state for factual recall (Plato's Key replication). |
| H-002 | alive | At 1-3B scale transfer is closer to self-swap (ratio ~0.95) and lower-dimensional (PCA-128 keeps 0.89) than at the paper's scale, because shallow recipient laye |
| H-003 | refuted | The part of B's subject state not predictable from A carries B-specific recall failures. |
| H-004 | refuted | Pooling mapped donor states repairs recipient misses better than the best single donor. |
| H-016 | dropped | Nature-tagged concepts have more cross-model neighbourhood agreement than convention-tagged ones (or the reverse). |
| H-019 | replicated | Models trained on different data by different teams grow more alike over training; the alignment is absent at initialisation. |
| H-026 | refuted | Cross-family alignment is mostly built by the transformer blocks while the input embedding is still near its initialisation. |
| H-030 | dropped | With arithmetic-covering maps, the digested operator state (restw) transplants across model families (SmolLM/OLMo <-> Qwen), not only within Qwen. |
| H-032 | dropped | Image-only vision models and LMs organise relations (spatial, support/contact, size) alike, such that a vision->LM mapping fit on some relations generalises to  |

## Independent replications to date

None. Every held-out confirmation reuses the development generator lineage and model set. The only external result reproduced is Plato's Key (line F, Phase 1), and that was reproduced by us, not independently of us.
