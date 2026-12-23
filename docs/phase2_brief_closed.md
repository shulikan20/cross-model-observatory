> **Closed.** This was the brief for the Plato's Key / Phase 2 project, kept as a source of old ideas. It is not the current goal. See `CLAUDE.md`.

# Phase 2: new direction for the lab

**How to read this brief:** it gives directions, not a checklist. The experiment families below are starting points and examples. Follow what the results make interesting, invent experiments that aren't listed, drop ones that turn out uninformative, and change the order whenever the evidence suggests it. You have the freedom of a researcher. The only things I ask you to protect are honesty of the evidence (§2) and the short ask-list. Record your reasoning in `DECISIONS.md` as you go. Nothing waits for my review: M1-X was held, but there's no need for that. Decide yourself.

**Ask me only before:**
- spending money or using cloud compute;
- gated model access, or anything that needs my accounts;
- deleting anything outside the repo.

---

## 1. The direction

Phase 1 replicated Plato's Key in depth. That was a solid foundation, but it was narrow: one token, single facts, one kind of intervention.

Phase 2 turns the project into **an experimental laboratory for how representations form, change, interact, and influence what a model computes.** Similarity is a starting point, not the goal.

### The working hypothesis (to investigate, not to prove)
There may be relatively stable structures for representing reality that don't depend entirely on one model, language or dataset. Different models may implement them in different coordinate systems, and learning and reasoning may involve gradually reorganising them.

Convergence, divergence, partial or domain-specific overlap, and "same function, different geometry" are all real outcomes. Build the lab to discover *what*, if anything, models share, and what happens when those structures are changed or brought into contact. Don't build it to demonstrate that they share a world-picture.

### Five questions that form a cycle
New observations feed new hypotheses:

1. **Structure:** what do representations have in common, and what differs? This covers concepts, relations, rules and causal structure.
2. **Formation:** how do representations get built as information arrives? Does new information, especially a rule, reorganise what was already there?
3. **Dynamics:** how do representations change during processing and reasoning?
4. **Intervention:** what do representations actually *do*? When we modify, remove, exchange or combine them, does the model's processing change?
5. **Integration:** when models with different representations interact, does something new appear? What survives, and what gets overwritten?

**Intervention is the centre of gravity.** Geometry tells you where to look; causal intervention tells you what matters computationally. The strongest findings will likely come from intervention.

### Background: a theory of mine
These questions come from a working theory of how world-pictures interact, compete, adapt and merge. Treat its concepts as **experimental variables** only:

| concept | what it could mean experimentally |
|---|---|
| world-picture | the task-dependent structure of represented concepts, relations and rules |
| structural resonance | similarity between representational organisations |
| formation / adaptation | how representations are built and reorganised when new information arrives |
| resistance | how long existing representations persist against conflicting information |
| competition | which representation wins when explanations conflict |
| integration / emergence | change or new capability after interaction |
| convergence | growing similarity over training or interaction |

My own view is that the overall direction is **unification**: compatible structures survive and spread, incompatible ones die out. Alternatives are that integration preserves useful differences, or that incompatibility forces productive reorganisation. Test these against each other; assume none.

My original distinction, **"truth by nature" vs "truth by human convention"**, belongs in the data as a variable from the start. Examples: physical regularities and biological kinds vs capitals, laws and game rules. It stays a variable, not an established classification.

---

## 2. What makes the evidence trustworthy

These aren't restrictions on what to explore. They're what lets us believe what you find.

- **Three modes of work:**
  - **Exploratory:** cheap and broad, to find patterns. Anything goes; label it exploratory.
  - **Investigative:** follow-ups to understand a promising pattern.
  - **Confirmatory:** a prediction and kill criterion written before running, then tested on held-out stimuli or held-out models.

  Let results from one area generate experiments in another. Don't finish a family before moving on.
- **Every investigative or confirmatory experiment asks a question that could plausibly come out negative.**
- **Definitions stay fixed after seeing results.** If you need to change a definition, metric or criterion after looking, that's fine. Say so openly, and treat what follows as exploratory.
- **A failed experiment produces a diagnosis, not just a failed run.** Which of these happened?
  - no detectable structure;
  - insufficient measurement sensitivity;
  - the intervention didn't reach the intended representation;
  - the representation changed but behaviour didn't;
  - behaviour changed but didn't generalise.
- **Interventions come with controls:**
  - sham (same hook, no change);
  - random directions or rotations;
  - norm-matched noise;
  - several layers;
  - dose-response curves.

  Without these we may only be measuring damage to the network.
- **Fix causes, not numbers.** Debug until you can name the cause. Never tune until something "works".
- **Keep three things distinct:**
  - (1) internal computational states: activations, features, attention, KV;
  - (2) interpretations: hypotheses about what those states encode, from probes, interventions or behaviour;
  - (3) external knowledge structures: the explicit graph of entities, relations and rules we used to *describe* a task.

  Never present (3) as if it were what the model contains. A successful probe is evidence that information is decodable, not proof the model uses it.
- **"Confirmed on held-out" ≠ independently replicated.** Say which one applies.

---

## 3. Close out phase 1 (briefly, then move on)

- Finish B3 and B4.
- Run M1-X: all pairs, plus the "dark" split separating half-known facts from truly unknown ones.
- **Cross-layer self-swap control.** Patch the recipient's *own* deep state at ℓB. Is "transfer > self-swap" a layer effect or a donor effect?
- **Readout subspace.** Which directions of the recipient's subject state does self-swap actually depend on? Measure alignment and transfer inside that subspace vs outside it. This is the puzzle of R² ≈ 0 while transfer ≈ self-swap.
- Update `REPORT.md`.

### Lessons to carry forward
- **Outliers.** Attention-sink and outlier states (position 0, rare tokens, up to 200× median norm) break fits. Filter them everywhere, per D-012b and D-014.
- **Templates.** Check greedy continuations before trusting a stimulus set.
- **Controls.** Define "chance" per design. A control should destroy only the information under test.
- **What phase 1 found:**
  - the subject token carries identity, not in-context facts;
  - errors are shared across models;
  - text beats latent for discrete facts;
  - text voting beats pooled states.
- **Similarity ≠ function.** Pair every geometric measure with a functional one.

---

## 4. Directions to explore

Treat these as a map, not a route. The order is a suggestion.

### A. Structure (cartography)
- **Layer × layer agreement maps** across model pairs, with several metrics plus one functional measure each. Is phase 1's "deep donor → shallow recipient" offset general?
- **Objects vs relations.** Are relations, such as relation offsets, roles and negation, more shared across models than individual concepts?
- **How many dimensions are truly shared** (GCPA space across models), per layer band? What are the top shared directions about?
- **Stability.** Does a representation survive paraphrase, context and language changes?
- **Language independence and word senses.** Is there a band where a concept sits closer to its translations (EN/DE/UK/RU/FR) than to other concepts, across models? Do senses ("bank" the river vs the institution) align across models better than surface words?
- **Stimuli** span objects, properties, relations, causal structures, mathematical and logical rules, institutional and social concepts, ambiguous words, fictional concepts and invented systems, contradictions, and false-but-plausible statements. All of them are tagged with the nature/convention variable.

### B. Formation of representations (new, central)
- **Feed a model information piece by piece** and record internal states at every step:
  1. a new entity;
  2. a relation between it and another entity;
  3. a rule governing that relation.
- **Permute the order:** entity → relation → rule, rule → entity → relation, and so on.
- **Questions:**
  - Are representations built incrementally?
  - Does a rule reorganise earlier representations?
  - Does the same final information give the same internal structure regardless of order?
  - Is the earlier representation preserved alongside the new one, or replaced?
  - Do some layers accumulate information while others reorganise it?
- **Compare across models:** same formation process, different coordinates?

### C. Dynamics during processing and reasoning
- **Per-token trajectories** through multi-step synthetic problems, with these conditions:
  - incremental facts;
  - a contradiction;
  - a correction;
  - a new rule;
  - "reconsider this";
  - order effects.
- **Questions:**
  - Is change gradual, abrupt, or staged?
  - Does a contradiction cause a local change or a broad restructuring?
  - How long does the old state persist?
- **Cross-model trajectories in a shared space** (e.g. DTW): corresponding intermediate states, or different internal paths to the same conclusion?

### D. Intervention (centre of gravity)
- **Methods:** ablation, patching (layer × position maps), steering with dose-response, transplantation.
- **Targets:** treat each of these separately:
  - entity tokens;
  - other context positions;
  - the final position;
  - residual stream vs attention outputs;
  - KV cache.

  Information may be distributed. Phase 1 showed the subject token isn't where in-context facts live.
- **Order of difficulty:** within one model → same family → cross-family, with learned alignment.
- **Key experiment: rule transplantation.**
  1. Model A learns an invented rule in context: a fictional physical law, a cipher, a made-up operator, a classification rule.
  2. Find where the rule lives.
  3. Transplant it into a model that never saw it.
  4. Compare against giving the rule as text, and as structured data.
- **Distinguish three outcomes:**
  - **Fact transfer:** the recipient produces the answer for the source instance.
  - **Rule transfer:** the recipient applies the rule to *new* instances.
  - **Computational transfer:** the recipient's processing changes in a way that generalises beyond that rule or task.

  Each is a separate claim; don't assume one implies the next.
- **Persistence:** how far does an intervention's effect generalise? Does it stay local?
- **Model stitching across depth** (run A's first k layers, map, continue in B) is a valuable but demanding side investigation. Pursue it if and when it seems worth it.

### E. Integration between models
- **Synthetic worlds with hidden rules.** A and B each get different information, and the task needs both.
- **Channels:** natural language; structured data; aligned latent states; alternating interventions; repeated rounds.
- **"Emergence" counts only if all hold:**
  1. neither A nor B alone solves the held-out task;
  2. a simple combination of their information doesn't either;
  3. the interacting system does;
  4. the capability persists after the interaction context is removed;
  5. ideally, it transfers to new situations.
- **Measure what is lost too.** Is information unique to each model preserved, or does one model's representation overwrite the other's? That's what my unification view makes predictions about.
- **Accuracy, not just agreement.** Interaction can produce confident wrong consensus.

### F. Convergence and divergence
- **Over training:** Pythia and OLMo checkpoints. Does cross-model alignment rise? Do non-shared directions shrink?
- **Over scale:** are stronger models more alike? (The "Anna Karenina" prediction: all good models are alike, each weak one is weak in its own way.)
- **Through interaction** (from E): do models converge, and what do they lose?
- **Compatible vs deliberately incompatible pairs:** which produces better results after integration?
- **Track separately:** geometric, relational, behavioural, functional, and preserved model-specific capability.

### G. Across modalities (later, with care)
Do vision encoders that never saw text organise physical concepts like language models do, and institutional concepts differently?

- Raw hidden states aren't directly comparable across architectures and input spaces, so build a common evaluation:
  - images and text of the *same* objects;
  - matched visual and textual stimuli for institutional concepts (flags, banknotes, buildings);
  - compare relational judgements and held-out transfer, not just proximity.
- Analyse DINOv2 and supervised ViTs separately from CLIP, which has seen text.

### H. Experience as data
- Do emotion and experience words have the same geometry across models?
- Does that geometry match human ratings (e.g. the NRC VAD lexicon)?
- Do different descriptions of the same experience cluster together across models?

Measurement only; no philosophy in code.

### I. Whatever you find
Anything unexpected becomes a hypothesis on the board and gets investigated.

---

## 5. Models

A structured population works better than "everything". Use the group that answers the question at hand; not every model needs to be in every experiment.

| group | purpose | examples |
|---|---|---|
| same family, different sizes | scale effects | Qwen2.5 0.5B / 1.5B / 3B, Pythia 70M–1.4B, SmolLM2 360M / 1.7B |
| different families, similar size | family-independent structure | Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B |
| same model, training checkpoints | formation during training | Pythia, OLMo |
| random initialisation | negative control / floor | 2 architectures |
| other modalities | modality-independent structure | DINOv2-small, a supervised ViT, CLIP (separately) |

- **Hooks:** check that the exact checkpoints support the extraction and intervention hooks you need.
- **Gated models** (Llama, Gemma) need my access; ask.
- **Compute:** the CPU container. The activation cache makes analysis cheap, but interventions need new forward passes, so spend those where they answer the most. Ask before cloud compute. The phase 1 B6 proposal stays pending.

---

## 6. The lab

### Engine (Python), separate from the UI
The UI displays recorded data and submits jobs; it never computes the science. This makes it easy to move computation to GPUs later.

- **Stimulus bank** with metadata: family, category, nature/convention, language, sense, frequency, synthetic or real.
- **Activation cache** per model × stimulus set, extended incrementally: states at all layers, per-token trajectories where needed, and attention/KV summaries where needed.
- **Analysis and intervention library:**
  - similarity and alignment: CKA, CCA, mKNN, RSA, Procrustes, ridge, GCPA;
  - structure: probes, subspaces, relation offsets;
  - interventions: patching, ablation, steering, stitching, transplantation.
- **Experiment registry in SQLite:** every config, model revision, input, tokenisation, layer, intervention parameter, seed and result. Keep the `runs/` folders too.
- **Hypothesis board:** statement, mode (exploratory / investigative / confirmatory), prediction, kill criterion, status, linked runs, status history.

### UI (Next.js/React + FastAPI + SQLite)
Build it **as experiments need it**, starting small. Plotly and/or WebGL for large point clouds; Apple's `embedding-atlas` can be embedded for big scatter views. Design it as a scientific instrument:

- **Centre: the Experiment Workspace.** One experiment, several linked perspectives: geometry, trajectories, features, behaviour, causal effect. Selecting a concept, layer, token, feature or intervention updates every view together.
- **Perspectives** (as tabs or panels):
  - **Atlas:** projections (PCA, UMAP and others; switchable, so no single 2D picture is treated as truth); layer × layer matrices with switchable metrics; the same concept linked across models; a layer slider.
  - **Formation and dynamics:** state trajectories as information arrives; several models overlaid.
  - **Intervention:** pick model → layer → target → intervention → parameters, then queue it. The result shows baseline vs intervened side by side (activations, output, trajectory, held-out performance) with the controls next to it.
  - **Integration:** interaction runs, what each model's states became, and what was preserved or lost.
  - **Relations between models:** a graph of models, layers and structures, with edges for similarity, alignment, transfer, causal influence and divergence.
- **Always visibly separated:**
  - raw observations;
  - derived metrics;
  - interpretations;
  - hypotheses;
  - external task graphs vs internal states.
- **Hypothesis board and run browser**, linked from every view, each run with its "reproduce" command.

---

## 7. Reporting

- Keep the phase 1 habits:
  - run folders with config, results, git hash and pip freeze;
  - one-command reproduction;
  - commits after meaningful steps;
  - `FINDINGS.md` as a dated notebook that is never edited retroactively;
  - `DECISIONS.md`.
- **`REPORT.md`** is what I read; rewrite it periodically. Plain language first, then numbers:
  - which hypotheses are alive, dead or confirmed, and why;
  - diagnoses of failures;
  - the most surprising findings;
  - what you'd explore next;
  - pointers to UI views.

Keep going for as long as there are interesting questions you can answer locally. When something needs an item from the ask-list, make sure `REPORT.md` is current, then ask.

---

## Standing rules carried over from phase 1
- Branch `claude/loving-noether-e0d8bo` only; no PR unless asked; commit and push after each run.
- bf16 PyTorch, one model loaded at a time, float64 numpy for analysis, ungated models only.
- Cache under 50 GB; delete my own intermediate caches when done.
- Predictions in dated FINDINGS entries before running; never edit past entries.
- Label claims Observation / Result / Hypothesis / Speculation. No philosophy in code or reports.
- Sanity checks are unit tests. One look at test; choose everything on train/val.
