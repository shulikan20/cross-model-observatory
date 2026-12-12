# Phase 2 execution outline (written 2026-12-12 14:10 UTC)

This is a map with time estimates, not a fixed route (CLAUDE.md). The order will change if results point elsewhere. Every block follows the same pattern:
1. explore cheaply on cached activations;
2. write predictions and kill criteria in FINDINGS;
3. run the intervention with its controls (sham, random direction or rotation, norm-matched noise, several layers, dose-response);
4. diagnose failures;
5. update the hypothesis board and REPORT.md.

**Compute:** this 4-core CPU container, 15 GB RAM, one model loaded at a time.
- Rough costs: a 1.5B forward pass over 1,000 short prompts takes about 1–2 min; greedy patching runs take about 3–5 s per 64 prompts.
- Cache-only analysis takes minutes. Interventions take hours, so the plan spends them where they answer most.
- Wall-clock estimates assume one experiment at a time. Infrastructure work (UI, stimulus authoring) overlaps with running experiments.

---

## Step 0. Close out phase 1 — today, until about 22:30 UTC

| item | what | status / estimate |
|---|---|---|
| B3 | Are facts read in context carried by the subject token? | running, done ≈ 14:15 |
| B4 | Latent state vs text hint for discrete facts | ≈ 2 h, done ≈ 16:15 |
| M1-X | Knowledge vs identity, all 12 pairs, plus dark split (half-known vs unknown) and cross-layer self-swap control | ≈ 4–5 h, done ≈ 21:00 |
| R1 | Readout subspace: which directions of B's subject state self-swap depends on (gradient subspace vs PCA vs random, k = 8/32/128); alignment and transfer inside vs outside it | ≈ 1.5 h, done ≈ 22:30 |
| REPORT | Phase-1 final rewrite | ≈ 23:00 |

In parallel, with no CPU contention:
- experiment registry + hypothesis board (**done**);
- stimulus bank v1;
- UI skeleton.

## Step 1. Lab infrastructure — day 2 (mostly overlapping with step 0)

- **Stimulus bank v1** (`data/stimuli/`, JSONL plus metadata):
  - about 300 concepts across objects, properties, physical regularities, biological kinds, institutions, laws, game rules, mathematical and logical rules, emotions, fictional and invented items.
  - Each is tagged: nature/convention (plus "mixed/unclear"), category, frequency band, synthetic/real.
  - EN/DE/UK/RU/FR translations for about 100 concepts.
  - About 40 ambiguous words with 2 sense contexts each.
  - Relation triples for offset tests.
  - Contradictions and false-but-plausible statements.
  - Each template's greedy continuations are checked before use (phase-1 lesson).
- **Activation cache v2:** all-layer states per stimulus (several token positions), for about 8 models: Qwen2.5 0.5/1.5/3B, SmolLM2 360M/1.7B, OLMo-2-1B, Pythia 160M/410M/1.4B, and 2 random-init models. About 10–30 min per model; ≈ 3–4 h CPU in total.
- **Analysis library:** CKA (linear and RBF), CCA/SVCCA, mKNN, RSA, Procrustes, ridge, GCPA, relation offsets, probes. Each gets unit tests against known synthetic answers.
- **UI v1** (FastAPI + Next.js + SQLite, read-only on the engine):
  - run browser with "reproduce" commands;
  - hypothesis board with history;
  - Atlas: layer×layer matrices with switchable metrics, switchable projections, the same concept across models, a layer slider.

## Step 2. A — Structure cartography — about 1–1.5 days

Mostly on the cache, so cheap. Functional checks use patching on a few cells.

- Layer×layer agreement maps for all pairs, with 4 metrics and one functional measure (transfer at sampled cells). Is "deep donor → shallow recipient" general?
- Objects vs relations: alignment of relation offsets vs single concepts; negation and roles.
- Shared dimensions: GCPA across models per layer band. Find out what the top shared directions separate (probe against stimulus metadata, nature/convention included).
- Language and sense band: translations vs other concepts; senses vs surface words.
- Stability under paraphrase and context.
- The random-init models give the floor for every metric.

## Step 3. D — Intervention and rule transplantation (centre of gravity) — about 3–4 days

1. **Invented-rule tasks:**
   - synthetic, procedurally generated, so held-out instances are unlimited;
   - kinds: a fictional physical law, a cipher, a made-up operator, a classification rule;
   - first check that each model learns them in context, using behavioural accuracy on new instances.
2. **Where does the rule live?** Within one model:
   - layer × position activation patching (clean ↔ corrupted context);
   - targets: residual stream vs attention outputs vs KV cache, and entity, rule-token and final positions;
   - full controls.
3. **Steering and ablation** with dose-response curves; norm-matched noise and random directions as controls.
4. **Transplantation:**
   - order: within model (different context) → same family (Qwen 1.5B→3B) → cross-family, using a learned alignment;
   - comparison channels: rule as text, and rule as structured data;
   - each outcome scored separately: fact transfer, rule transfer (new instances), and computational transfer (a related but different rule or task).
5. **Persistence:** does an effect generalise beyond the patched prompt, or stay local?
6. **Model stitching across depth:** only if steps 2–4 make it look informative (about +1 day).

## Step 4. B + C — Formation and dynamics — about 2 days

- **Formation:**
  - incremental stimuli: new entity → relation → rule, in all 6 orders, with matched final information;
  - record states after each piece;
  - measures: incremental build-up vs reorganisation (similarity of earlier states before and after the rule arrives); order invariance of the final structure; accumulate-vs-reorganise layer profile;
  - an intervention check: ablate or patch the "before-rule" state and see if the rule's use changes.
- **Dynamics:**
  - per-token trajectories through multi-step synthetic problems with these conditions: incremental facts, contradiction, correction, new rule, "reconsider", order effects;
  - measures: gradual / abrupt / staged change; local vs broad restructuring; persistence of the old state (the theory's "resistance");
  - cross-model trajectories in a shared space (GCPA + DTW).

## Step 5. E — Integration between models — about 2 days

- **Synthetic hidden-rule worlds:** A and B each see different evidence, and the held-out task needs both.
- **Channels:** text, structured data, aligned latent states, alternating interventions, repeated rounds.
- The emergence criteria 1–5 from CLAUDE.md are checked explicitly, with accuracy reported, not agreement.
- What is lost is measured too: unique-to-A and unique-to-B information before vs after. This is where the theory's unification view makes predictions, against its alternatives (useful differences preserved, or productive reorganisation).

## Step 6. F — Convergence and divergence — about 1.5 days

- **Over training:** Pythia checkpoints (160M/410M/1.4B, about 10 checkpoints each) and OLMo checkpoints. Cache-based alignment curves plus a functional transfer measure at a few checkpoints.
- **Over scale:** the Qwen and Pythia size ladders (the "Anna Karenina" prediction).
- **Compatible vs deliberately incompatible pairs**, feeding back into step 5.
- Geometric, relational, behavioural, functional and preserved-specific-capability measures are tracked separately.

## Step 7. H — Experience as data — about 0.5 day

- Emotion and experience words: geometry across models vs NRC VAD human ratings (research-use lexicon), plus clustering of paraphrased experience descriptions.
- Cache-only, cheap; it can slot in anywhere.

## Step 8. G — Across modalities — about 1.5 days, later

- DINOv2-small and a supervised ViT, analysed separately from CLIP. Images of the same objects as the text stimuli, from an ungated dataset, plus flags, banknotes and buildings for institutional concepts.
- Compare relational judgements and held-out transfer, not raw proximity.

---

## Total

| | estimate |
|---|---|
| Phase-1 close-out | today |
| Steps 1–8 | ≈ 12–15 working days of container time |

**Report cadence:**
- an hourly progress update;
- REPORT.md rewritten after steps 0, 2, 3, 5 and at the end;
- each result first appears in FINDINGS and on the hypothesis board.

**Likely ask-list points (cloud or gated):**
- checking a striking 1–3B result on a 7B+ model;
- large-scale model stitching;
- the pending B6 pretraining proposal.

I will raise these only when a local result makes them worth it, with REPORT.md up to date first.
