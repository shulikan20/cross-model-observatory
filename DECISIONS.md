# DECISIONS

Each non-obvious choice, with its reason. Newest at the bottom. IDs are stable.

## D-001 (2026-12-11) Compute: this container's CPU, not the MacBook
The session runs in a Linux container (4 Xeon cores with bf16 support, 15 GB RAM, no GPU), not on the M3 Pro.
Code is device-agnostic (`lab.models.default_device()` picks mps > cuda > cpu). Measured throughput on CPU in
bf16: OLMo-2-1B ≈ 50 prompts/s and Qwen2.5-3B ≈ 19 prompts/s (batch 64–256, ~9 tokens, 4 new tokens). bf16
was 4× faster than fp32 on this CPU, so bf16 is used everywhere, matching the lab spec.

## D-002 (2026-12-11) Layer index convention
`layer l` = `output_hidden_states[l]`: l=0 is the embedding output, l=1..L the residual stream after block l-1.
Tested: for l<L, hidden_states[l] equals the forward-hook output of that module exactly. hidden_states[L] is
after the final norm in transformers 5.x, so layer L is never patched. Sweeps run over 1..0.8L.

## D-003 (2026-12-11) Patch only in the prefill pass
The hook overwrites one position at one layer only when seq_len > 1. Decoding then continues from the patched KV
cache. This is "swap a single hidden state". A unit test checks that earlier positions and layers are untouched.

## D-004 (2026-12-11) One canonical template per relation
CounterFact gives each record one of several templates, chosen at random. If S and S' had different templates,
the key for S' would come from a different context than the S prompt it is inserted into. That confound is not in
the paper's description ("The capital of Germany is"). So each relation gets one template, picked by hand from
CounterFact's own set before any model was run (`lab/data/counterfact.py: CANONICAL_TEMPLATES`). The rule was to
pick an unambiguous phrasing that ends right before the answer. No model behaviour was looked at.

## D-005 (2026-12-11) Filters
- Dedup by (relation, subject).
- Leak filter: drop a fact if its answer string occurs in its prompt (2,016 dropped, e.g. "Apple A5 → Apple").
- Diversity filter: drop a relation if its top answer covers >35% of facts or it has <15 distinct answers. This
  dropped 13 of 34 relations. Low-diversity relations let a broken key hit the donor's answer by chance.
- Swaps additionally require: same relation, different normalised answer, different subject, and the S' answer
  must not occur in the S prompt.
- Relation selection: of the 21 eligible relations, keep the 16 with the most facts that all four models recall.
  This uses only the recall pass, never transfer.

## D-006 (2026-12-11) Recall and success rule
Greedy decoding for (answer tokens + 2) new tokens, capped at 12. A hit is when the normalised continuation, with
one leading article optionally stripped, starts with the normalised answer at a word boundary (`lab.metrics.matches`,
unit-tested). The same rule is used for recall, transfer and every control.

## D-007 (2026-12-11) Scale for semi-orthogonal maps
The post's formula for s is garbled in extraction. Its stated intent is to "roughly match the recipient's overall
spread". I use s = ||X̃_B||_F / ||X̃_A Rᵀ||_F. This equals ||X̃_B||/||X̃_A|| when d_A ≤ d_B. When d_A > d_B, it
corrects for the norm R discards. The least-squares scale is reported as a secondary condition.

## D-008 (2026-12-11) Controls, all at the chosen layers with the same swap list
- random_rotation: Haar (semi-)orthogonal R, same centring and spread scale.
- shuffled_fit: Procrustes fit on donor rows permuted relative to recipient rows.
- unmapped: identity (pad/truncate) instead of R, same centring and scale.
- mean_key: the recipient's train-mean key. This removes subject identity and measures the answer-prior fallback.
- no_patch: the rate of the S' answer without intervention.

## D-009 (2026-12-11) Layer search
Coarse grid over layers 1..⌊0.8L⌋ with steps qwen1.5b 2, smollm 2, olmo 1, qwen3b 3, on 300 validation swaps.
Then every unevaluated cell within ±2 of the best is added. The chosen cell is the val-argmax. Self-swap is
reported at the chosen recipient layer (the paper's convention), and also at the recipient's own best self-swap
layer, which is chosen on val.

## D-010 (2026-12-11) Splits
60/20/20 by normalised subject string, across all relations, seed 0. A subject never crosses splits.

## D-011 (2026-12-11) Template revision v2 after the v1 recall pass
Triggered by v1 recall (FINDINGS 2026-12-11, "extraction v1"). The named cause is zero-shot templates that admit a
non-entity continuation, such as a year. Changes:
- P19 and P740 get "… in the city of".
- P1412 uses "{} speaks the language".
- P407 uses "The language of {} is".
- P131, P276 and P138 are excluded because their answers mix entity types.
- Selection requires ≥ 20 all-model recalled facts.

This was decided on recall only, which is a filter and not the measured outcome. It was done before any patching.

## D-012 (2026-12-11) Document-boundary prefix token + outlier-key exclusion
Cause: position-0 subject tokens become attention sinks with norms ~200× the median, which corrupts the map fit
(FINDINGS "v2 sweep aborted"). Fix:
- All prompts become `<|endoftext|>` + prompt (`lab.models.encode`).
- Facts with any key norm > 5× the layer median (layers 1..L-1, any model) are excluded from map fitting and
  swaps (`selection.json: outlier_ids`).
- The cache directory name now includes `prompt_format` so stale caches cannot be reused.

## D-013 (2026-12-11) pyarrow added
Used only to read the wikitext-103 validation parquet (HF dataset Salesforce/wikitext, revision pinned in
configs/b5.yaml), which is the general-text corpus for the draft-head experiment. It is a standard, widely used
data library. `datasets` is not used.

## D-012b (2026-12-11) Revision of D-012: native prompts + exclusion
The `<|endoftext|>` prefix degraded Qwen2.5-3B (recall 33.7 → 14.9%, degenerate text), so it was removed.
Contaminated keys are handled by excluding facts with the subject at position 0 in any model, plus keys above
5× the layer-median norm (any model, any layer 1..L-1). The cache key is `prompt_format: native`.

## D-014 — B5 fixes from the smoke run (2026-12-12)
- **Sink tokens.** Tokens with norm > 5× the layer median in either model, at any analysed layer, are dropped from fitting and scoring. This is the same rule as D-012b. Reason: two Qwen2.5-1.5B tokens with norm ≈ 12,000 (median ≈ 50) made the Procrustes portable head score ≈ 0.
- **Ridge strength.** Chosen per head and per map on a validation slice (the last 20% of train chunks), by next-token agreement, from the grid {1e-4 … 10} × mean Gram eigenvalue. Reason: the fixed tiny alpha overfit, putting own heads below the unigram baseline.
- **Sanity check in code.** Cached final states times the LM head must reproduce the model's own argmax on > 97% of tokens. Observed 0.979 / 0.981; the gap is fp16 caching of bf16 states.
- **Cache keyed by config.** Reason: the smoke cache would otherwise have been reused by the full run.
- None of this used test data: the smoke test chunks are a code check only and are not reported.

## D-015 — Restart-safe runs (2026-12-12)
The container restarted once mid-sweep and killed the runs. Resume already worked per pair, but the pair in progress was lost: up to ~1 h for pairs into Qwen2.5-3B. Changes:
- **`lab/memo.py`.** Every batch of patched generation (`lab/swaps.run_patched`, used by the M1 sweep and test, M1-X and B2–B4) is checkpointed under a SHA-256 of all its inputs: model id, revision, dtype, layer, decode length, prompts, positions and patch vectors. A rerun with identical inputs loads the stored batch, so a resumed run gives exactly the numbers an uninterrupted one would. A restart now costs at most one batch, a few seconds. Writes are atomic; a truncated file is ignored. Disable with `LAB_MEMO=0`. Tested in `tests/test_memo.py`, including a real-model resume test.
- **`lab/runs.dump` is atomic.** A kill mid-write can no longer leave a truncated per-pair file that resume would treat as done.
- **`scripts/resume_all.sh`.** One idempotent command runs the remaining queue in order. It skips finished runs, refuses to start while an experiment is already running, and logs to `runs/queue_log.txt`.
- **Limit.** `cache/` (activations, checkpoints) is on the container disk and gitignored. It survived the restart. A brand-new container would need re-extraction (~1 h); all results are committed after each run.
- **Timing.** The jobs running when this was written keep their old code. The queue takes over when they finish.

## D-016 — SVD fallback (2026-12-12)
At 03:20 the sweep crashed with `LinAlgError: SVD did not converge`. It happened in the shuffled-fit control for qwen3b→smollm1.7b at the chosen val cell. All cached states are finite (checked every layer of both models). The cause is LAPACK's divide-and-conquer driver (gesdd, numpy's default), which occasionally fails to converge on valid matrices.
- **Fix.** `align.svd_robust` retries with the QR-iteration driver (gesvd, scipy) on that error. Non-finite input still raises. Results are mathematically identical; this is tested against the default driver.
- **Scope.** Used for every SVD in the code (Procrustes, PCA-Procrustes, B4 PCA).
- **Cost.** The qwen3b→smollm1.7b pair's in-memory grid, about 2 h with CPU sharing, was lost. It reruns from scratch, now with per-batch checkpoints (D-015).

## D-017 — Phase 2 starts; M1-X un-held (2026-12-12)
The user replaced the brief (now CLAUDE.md) and released M1-X. Of the options in docs/m1x_plan.md I run: all 12 pairs, plus the dark split (option 3), plus the cross-layer self-swap control the brief asks for. Not run: deeper recipient layer (option 4) and more X relations (option 5). The self-deep control answers the layer question more directly than option 4, and option 5 adds extraction time for a test that val already showed is clean (no X leak).

## D-018 — M1-X runtime cap and additions (2026-12-12, before test output)
- Val took 37 min per pair. both_recall swaps are capped at 250 per pair (seeded), so 12 pairs fit in about 4–5 h.
- CI half-width at n = 250 is about ±0.06, enough to compare same/cross and self conditions.
- The donor_only set is not capped; it is the scarce one.
- Debug flags `--limit` and `--set` were added for smoke runs on val only.

## D-019 — Middle scope, two machines (2026-12-12)
The user asked for a scope between minimal and full, on cloud + Mac, with a cloud GPU decision after one day.
- Kept: steps 0–7, with reduced variants as listed in docs/phase2_plan.md v2.
- Deferred: images (step 8), OLMo checkpoints, model stitching, and 6-order formation.
- Coordination is git-based: scripts/worker.py + jobs/queue.yaml. Claims and partial results are pushed, so any machine, including a future GPU box, resumes the queue without redoing work.
- The hypothesis board is now committed as hypotheses.json, because SQLite does not merge. lab.db is a local index rebuilt from runs/ and hypotheses.json.

## D-020 — Phase-2 model population (2026-12-12)
- Added: Qwen2.5-0.5B, SmolLM2-360M, Pythia-160M/410M/1.4B (revisions pinned in lab/models.py).
- Random-init floor: `rand:<base>` gives the same architecture and tokenizer with seeded config-only weights.
- Pythia checkpoints: `<name>@step<N>`.
- Gated models: none.

## D-021 — Checkpoint series and disk budget (2026-12-13)
- OLMo-2-1B checkpoints are named branches. `olmo1b@step<N>` maps to the stage-1 branch through `OLMO_BRANCHES` in lab/models.py.
- Checkpoint weights are deleted from the HF cache after extraction (`scripts/extract_prune.py`). Only non-pinned revisions are deleted. The activation caches are kept.
- Phase-1 caches (cache/b3, b5, m1x) were deleted at 19:58 UTC on 12 Dec. They are regenerable from their run configs.
- The disk had 14 GB free before that.

## D-022 — Emergence test with the formation worlds is not run (2026-12-13)
- **Planned design.** A gets E + U (entity + rule), B gets E + R (entity + relation). Rule application needs R and U together.
- **Why it can't qualify.** Brief criterion 2 requires that a simple combination of their information doesn't solve the task. Every model in the population applies the rule when given the concatenated text (H-018: application index 0.71–1.59 on held-out), so concatenation already solves it. No interaction result could meet criteria 1–3 in this paradigm.
- **What emergence would need.** A task that no single model solves even with all the text: beyond-capacity composition, long chains, or information that can't be serialised. That isn't feasible with 0.5–3B models on CPU now. It goes on the list as an open question.
- **Instead.** Integration results stay framed as competition and transfer (H-022, H-023, H-025): what survives and what gets overwritten, not emergence.

## D-023 — H-016 test words (2026-12-13)
- New words in balanced categories (6 × 10 per basis), chosen by category before any states were computed.
- Emotion words are excluded: they were the highest-agreeing group in the bank, and their nature tag is debatable (H-021 studies them separately).
- Frequency could not be fully matched with whole categories (Zipf 4.20 against 4.47). It enters as a pre-specified covariate rather than by trimming items after the fact.

## D-024 — Vision stimuli (2026-12-13)
- **Images.** CIFAR-100 (HF uoft-cs/cifar100), downloaded to data/external (git-ignored, not redistributed). The first 50 test images per class are used.
- **Why CIFAR.** It is ungated and small, and its 100 nameable classes have superclasses. ImageNet needs an account.
- **Limits.** 32 × 32 images are upscaled to 224. There are no institutional concepts (flags, banknotes); the brief's institutional part needs other stimuli.
- **Class split.** Seeded, per superclass: 3 classes explore, 2 held out (60 / 40).
- **Ambiguous class words renamed** for the language side: ray → stingray, plain → grassland.
- **CLIP** saw text, so it is analysed separately from DINOv2 and the supervised ViT, as the brief asks.

## D-025 — Flag stimuli for institutional symbols (2026-12-13)
- **Source.** The flag-icons 7.8.0 npm package (MIT licence), copied to data/external/flags (git-ignored).
- **Selection.** 232 flags: ISO entries, no Antarctica, names of at most 3 words without commas. Byte-identical flags are kept once (e.g. territories that use their sovereign's flag).
- **Rendering.** 4:3 SVG rendered to 224 × 168 and white-padded to 224 × 224.
- **Split.** Seeded 50/50 within continent.
- **External structure.** The continent RDM is a description of the task (category 3), not a model state.

## D-026 — Course adjustments after the user's review (15:27 UTC, 2026-12-13)
The user reviewed the big-picture plan and asked for adjustments; the plan is not restructured.
- **Four levels of evidence, tagged throughout:** (G) geometric similarity, (S) shared semantics / decodability, (F) shared functionality (a transferred state works in the other model), (C) causal effect of interventions.
  - Evidence at one level is not read as evidence for the next.
  - The REPORT board gets a level tag per hypothesis.
- **No expected destination.** Convergence, partial overlap, complementarity, incompatibility and reorganisation are equally open. Predictions are no longer phrased as "the unification view predicts…".
- **Block A (finish, don't overinvest).** H-031 is done. Its scope is stated:
  - a formal, artificial domain, so it bears on shared *computation*, not on representations of the external world;
  - the maps cover the task format;
  - transfer is functional (behaviour on new queries) with self / family / cross / random controls;
  - the answer cannot leak, because restw positions precede the query.
  - The late-depth result is documented as exploratory and not pursued further unless it changes the picture.
- **Block B (keep, reinterpret).** The add-vs-replace difference is *not* evidence of resistance by itself; it is a phenomenon to explain. Competition runs now separate:
  - **signal strength:** matched-norm random controls and a dose curve;
  - **compatibility:** an *agreeing* (compatible) donor state vs a *conflicting* one, at the same positions and strength;
  - **interference / damage:** the answer-mass drop dm;
  - **competition:** conflicting donor vs B's own rule, scored by behaviour.
  - "Ineffective" (conflicting ≈ compatible ≈ noise) is distinguished from "opposed" (conflicting moves B less than its matched-strength signal predicts).
  - Persistence is scored as *use* of the old rule on held-out queries, never as decodability.
- **New, high priority: G3 cross-modal relations.** Do image-only vision models and LMs organise *relations* (spatial, physical contact/support, containment, structural) alike, and does a mapping generalise to unseen object–relation combinations?
  - Causal relations are only attempted if a defensible image format exists (static images can't show causation well). Otherwise they are text-only and stated as a limitation.
- **Block C** waits for A and B. When run, latent exchange is compared fairly against text and structured exchange; emergence needs all five criteria plus "exceeds the best conventional channel".
- **Block D** runs only in parallel and only if cheap; one question: does functional transfer emerge together with geometric convergence over training?
- **Block E** waits for a construct-matched design.

## D-027 — G3 relational stimuli (15:32 UTC, 2026-12-13)
- **Source.** Twemoji 15.0 SVGs (@twemoji/svg 15.0.0 on npm; graphics CC-BY 4.0), git-ignored under data/external/twemoji.
- **Objects.** 60 single-object icons, 30 natural and 30 artifact. Split 18 / 6 / 6 per group into fit / explore / confirm objects.
- **Relations.**
  - 8 pair relations: above / below / left / right with a gap; on / under with contact, differing from above / below only by contact; bigger / smaller.
  - A jar block: inside / beside a drawn open-top jar.
- **Scenes.** 160 fit pairs, 40 explore pairs and 40 confirm pairs (both objects unseen), 2 position jitters each. 4,080 scenes and the matching sentences (2 templates).
- **Causal relations are not rendered.** A still image cannot show causation defensibly. That is a stated limitation, not a finding.
- **Known simplifications.**
  - Icons are flat clip-art, not photos.
  - Contact is a 2-px overlap of cropped icon boxes.
  - "under" vs "below" are near-synonyms in English while the images differ by contact. That is part of what is tested.

## D-028 (2026-12-13) — Block C starts with complementary halves and plain channels
- Task: formation worlds split so A holds the relation and B holds the rule. Only the combination determines the property, and each half alone is at chance by construction (b_alone exactly; a_alone via twin cancellation).
- Order: C1 plain channels (text, text-first, structured, A-written summary) → C2 latent channel (A's R-sentence states mapped into B in place of a placeholder R, replacement patch as in H-031) → C3 rounds / persistence (does B keep using A's information once the channel text is removed) and loss (does B's own rule survive).
- Reason: the user asked for a fair comparison with text and structured channels before any claim about latent integration. Emergence requires beating simple combination, which text already is.

## D-029 (2026-12-13) — G3b: redesigned relational scenes
- G3's scenes put two icons on a blank canvas at fixed places, so the relation's layout type was a linear pixel feature (pixels decoded it at 0.49 of 8, matched trained encoders at every level). Role binding transferred for no encoder.
- G3b keeps objects, pairs, splits and sentences, and randomises scale, absolute position, gap and background, adding a distractor. A pixel check before any model confirmed that pixels lose the layout type (0.18 / 0.40 vs chance 0.125 / 0.25).
- Primary functional measure: leave-two-relations-out 2v2, chance exactly 0.5, centred per fold on the kept relations. LORO retrieval is retired: its chance level is not 1/8 under a linear map.
- The confirm pairs were never analysed in G3, so they remain valid held-out material for H-033.

## D-030 (2026-12-13) — G4: from "decodable and mappable" to "used" for cross-modal relations
- H-033 established cross-modal relational structure at the geometric/decodable level only.
- The four-level rule (D-026) asks for a functional/causal test. The cheapest one that could come out negative: inject vision-mapped relation vectors into an LM at the last token of a neutral sentence ("The x is near the y") and read the LM's own verbal choice among relation phrases.
  - Uses the same leave-two-relations-out maps as the 2v2, so relations absent from the map fit are the test.
  - The contrast (matched minus mismatched injection) cancels the LM's priors over phrases.
- **Layer:** chosen on fit pairs by the oracle (the LM's own state of the true sentence injected the same way).
  - Smoke test, qwen1.5b, 4 fit pairs: oracle cross-type 0.66 / 1.00 / 0.86 at depth 0.25 / 0.5 / 0.75.
  - So the readout can see relation information at mid depth; it is not insensitive by construction.
- **Cost:** about 9 min per pair per LM on the busy cloud CPU, so it runs on the Mac (where the v2 vision cache is). Doses are trimmed to α ∈ {1, 3}.
- **Base vector:** the LM's own mean state over the pair's kept relations (from text). It carries object identity, not relation. Only the relation vector comes from vision.
- **2026-12-13 ~19:30 fix (G4):** the first Mac run leaked memory and reached 17 GB, pushing the Mac into heavy swap at ~9 min per pair. It was stopped with the user's approval after 14 explore pairs of qwen1.5b. No results were written or looked at.
  - Cause: full-vocabulary log-probs kept for every position of each batch (float32, ~1.4 GB per batch), plus MPS cache growth under varying shapes.
  - Fix: left padding with explicit position ids; `logits_to_keep` = candidate span only; cache freed after each pair.
  - Check: batched vs one-row scoring differ by ≤ 0.16 nats with or without a patch (bf16 batch-shape rounding), against patch effects of 2–7 nats. An own-state patch reproduces the unpatched scores within 0.1.
  - Design and criteria are unchanged.

## D-031 (2026-12-13) — Memory guard on every run, and a smoke-run memory check
- **Why:** the G4 leak (D-030 fix) went unnoticed for ~45 min and pushed the user's Mac into swap. On macOS, plain RSS hid it: it read 186 MB while the footprint was 17 GB of unified/MPS memory.
- **What:** `lab/memguard.py`, started by every `lab.runs.Logger`.
  - It logs the process footprint every 2 min ("[mem]" lines): `top`'s footprint on macOS, VmRSS on Linux.
  - **Revised twice the same evening, by the user's decision: observe only.** No automatic stop: a job may use the memory it needs. Growth (footprint > 1.5 × the value settled after 10 min + 2 GB) logs a WARNING on every check, and I decide on a restart from the log. A hard stop exists only for a job that sets LAB_MEM_LIMIT_GB explicitly (tested: exit 86 with a log line).
- **Standing rule:** before queuing a new script on the Mac, its smoke run must show the [mem] footprint flat across at least 3 iterations of its main loop. When checking a long run, read its [mem] lines first.
- **Restart decisions are mine (user, 2026-12-13); the user is not in this loop.** A restart is a last resort: only when a problem cannot be solved without one (e.g. a leak that will exhaust memory, or a bug that corrupts results). Growth alone, slowness or size are not reasons. Fix the cause first, then restart; results saved per unit limit the loss.
## D-032 (2026-12-13) — After H-039: test the footprint explanation instead of building a better map
- H-039 (difference maps carry rules that differ in kind) was refuted on held-out twins: 0.45 vs a 0.5 threshold. Ordinary maps did better (0.70).
- I could keep improving the map (mixed whole-state + difference fits, non-linear maps) until "rules transfer" holds. I chose not to: that would be tuning toward a number.
- The scientific question is *why* map type matters. The candidate cause is the size of the rule's late footprint, which is measurable without any map.
- H-040 tests that directly: 6 new operator contrasts chosen before measuring transfer, footprint and transfer logged per cell, and a rank correlation with a kill criterion, on test twins.
- **Items are opt-in** (`contrast_items`, `footprint_items`), so the corpora and maps of every earlier run stay byte-identical.
- **Reuse of test twins:** the 5 earlier rules' test twins were already seen once, and that is recorded in the expectations. The 6 new rules are fully unseen.

## D-033 (2026-12-13) — New direction: meaning-first organisation (Block M), added without restructuring
- **Request:** investigate whether meaning can be formed and organised without depending on sequence generation, with a Doer–Narrator decomposition and non-linguistic communication between components as *starting hypotheses*. Details in `docs/meaning_first.md`.
- **How it fits:** as Block M, parallel and cheap. Existing priorities are unchanged: A (cross-family rule transfer) > G (cross-modal relations) > B > C > D/E.
- **Reuse, not duplication:**
  - M4 *is* Block C extended to graded content.
  - M2 reuses the H-037 rule patch as its content intervention.
  - M5 adds models to existing analyses.
- **Starting position from our own evidence:**
  - For discrete content, language ≥ structured > latent (phase 1, H-022/H-023/H-034, C1).
  - The one place information was lost in communication was the *sender's choice of what to say* (C1).
  - So the latent-protocol idea is tested where it could still win (graded content), and isn't assumed.
- **Separability criterion:** "distinct function" requires a double dissociation beyond norm-matched random directions. Geometric separation alone does not count.
- **Kept conceptual:**
  - full architecture, trained narrator, persistent narrative, latent protocol design: until M2/M3/M4 say which functions separate and whether a narrator is grounded;
  - training anything new needs cloud compute and goes on the ask-list.
- **Order:** M1 (cheapest, uses existing patching) → M2 → M3 → M5; M4 after Block C controls. Each gets dated predictions and kill criteria before running.

## D-034 · 2026-12-14 · Narrator line closed for now; patch-level role binding not pursued; M5 via relations
- **Narrator (M3/M3b):** a separate reader of the doer, whether a state probe or a second LM reading the text, was redundant with the doer's own answer probability, overall and with difficulty held fixed.
  - Further narrator variants (nonlinear readers, other tasks) are deferred until there is a task where the doer's own probability is known to be a poor error signal.
  - A narrator that can only re-derive the doer's confidence is not worth building.
- **Patch-level role binding (pending since G4):** not pursued.
  - With object boxes known from the renderer, "which object is on top" is trivially readable from local patch tokens: each patch encodes its own object. A probe would do the binding for the model, mixing an external task description (3) with internal states (1).
  - The informative version needs a readout that does not know where the objects are. That is a larger design, parked until a question needs it.
- **M5** is run through the G3b relation test (encoders as extra target LMs), connecting Block M with G, rather than through the translation band first.

## D-035 (2026-12-14): what the rule-code line has established, and where it stops

- **Necessity is now tested with a size-matched noise control.** A-nec's first random control was not size-matched.
  I caught this through the matched-share check and logged it before rerunning. From now on, every intervention gets a
  noise control of the same per-layer size, with a fixed direction across layers, as well as the usual random-direction
  control. A random direction that changes from layer to layer piles up over a band, and that is not a fair comparison.
- **What the code encodes:** the textual edit between the two rule wordings, not the computation (H-051, Qwen only).
  So the cross-family "transfer of processed rules" found earlier (A-cov, A-gen-xf) is transfer of a text-level
  contrast that the receiver then computes with. That is a substantive answer to the D-026 priority-1 question. I
  stop extending this line here. Further variants would only refine a description that is already clear.
- **α 1 is the primary dose for between-rule comparisons from A-edit on.** At α 2, norm-matched codes of unrelated rules push
  hard in both directions (A-swap). Chosen before the A-edit run.
- **OLMo-1B and SmolLM cannot test composite invented rules;** they do not follow them (too few usable items). Qwen-3B
  is used instead where rule-following is needed. This limits family coverage, and the reports say so.

## D-036 · 2026-12-14 · Direction refined by the user (not restructured): represent → transform → interpret → use → communicate

The user's message of 14 Dec, about 09:25 UTC, gives five adjustments. How I take them:

1. **Block M stays and goes deeper.** H-041, H-042 and H-045 are read as three stages with different language
   dependence: encoding (stored content: form-bound, H-045), retrieval (retrieved content: form-invariant, H-041), and
   expression (output language separable from content, H-042). The next M work tests the stages *functionally*, by
   cross-language patching. It no longer treats "meaning" as one language-independent thing.
2. **Doer/narrator is reopened as a hypothesis (revises D-034).** H-043 only showed that a *second model* did not beat
   the doer's own confidence on arithmetic errors. New line, three functions kept apart:
   - **observer:** is error or state information decodable inside the model beyond its output confidence?
   - **interpreter:** does the model's own verbal report about its processing track that information?
   - **self-monitor:** does that internal signal causally change behaviour (report, revision)?
   These need not be separate modules or models.
3. **Internal communication is a direction in its own right.** Latent vs text vs structured, compared fairly: the same
   information, the same receiver, the same budget where definable, and per content type. Latent superiority is not
   assumed. Earlier evidence: C2 shallow latent was about 0.37 of text; M4 was blocked by receiver resolution;
   A-gen-xf rule codes cross families when the map covers them.
4. **Functional differentiation:** rule selection (which rule binds to which symbol), rule computation, interpretation,
   and expression (language and format). Tested by dissociation (patch one, measure all) and by locus (band /
   component). Dyn-2's symbol capture, where the latest rule answers another symbol's query, is a first handle on
   *selection* as a separable function.
5. **Strengthen before claiming:**
   - wording vs computation for the rule code, in families beyond Qwen;
   - meaning/form separation on new tasks;
   - vision → language relational transfer with **role binding** (revises D-034's "not pursued"; it needs a readout
     that does not know object positions).

**Priority rule:** prefer experiments where two live explanations predict different outcomes. Further confirmations
of settled observations come second. Blocks G, B, C and D/E keep their earlier priorities under this.

## D-037 (2026-12-14): long jobs on the Mac worker; cloud only within a turn
- **Cause:** the cloud container can be reclaimed while no turn runs. At about 13:12 a restart killed COM-1's
  receivers mid-run.
- **Rule:**
  - any job expected to outlast the current turn goes to `jobs/queue.yaml` for the Mac worker;
  - the cloud runs short jobs (≤ about 30 min) that I wait on.
- **Code:** experiments that run longer than about 30 min should write partial results. That is a to-do for new
  experiments.

## D-038 (2026-12-14): the Mac worker is started by the user, from Terminal
- **Incident:**
  - At about 14:00 UTC both machines appended to the same run log, and a merge conflict on the Mac crashed the worker
    mid-claim.
  - My restarts from this session failed in two ways:
    - one was launched without the venv on PATH, so a job ran with the system Python (no numpy);
    - background commands on the Mac are sandboxed and stopped after 30 min. A `nohup` copy lost its stdio when my
      command ended, and its next job crashed with "Bad file descriptor".
  - No result was affected. The donor stage reran and COM-1 was reset twice.
- **Rule:**
  - the user starts the worker from Terminal (venv active, `caffeinate`);
  - I don't start workers on the Mac;
  - I may fix git state there and run short analyses.
- **Prevention:** run logs are written by one machine per run. When a run moves between machines, the second machine
  writes to a new log file name. That is a to-do for `lab.runs`.
- **Prevention, done (same day):** `lab.runs.per_machine` gives the files every run appends to (log, git_commit,
  pip_freeze) a `.mac` suffix on macOS, so the two machines never edit the same file. Unit test added.

## D-039 (2026-12-14, user direction): shared vs system-specific organisation; literature track in parallel
The user's mid-turn message sets the next-phase question: how much internal organisation is shared, how much is specific to each system, and how the two interact to produce different behaviour and evolving representations.
- No universal representation is assumed. The Platonic Representation Hypothesis and the five-stage decomposition stay working hypotheses.
- **Phase 2 continues unchanged.** Running now: SC-2 (Mac, queued), SC-3 (cloud) and COM-1 (Mac). No large additions to the schedule.
- **In parallel:** a literature investigation (`docs/literature_next_phase.md`). Sources are verified where possible and labelled peer-reviewed / preprint / theory / speculation. Each connection is given as: shows → borrow → link to our results → experiment → controls.
- When Phase 2 results are in, combine the two and reassess priorities into a ranked trajectory. Methodological ambiguities take priority over scale.

## D-040 (2026-12-14): a worker no longer exits after a failed job
- **What happened:** the Mac worker stopped at 17:12 UTC when SC-2 failed on Pythia. The attention/MLP hook helper did not know GPT-NeoX module names; that is now fixed and tested. Because the worker returned on any failure, the rest of the queue waited unnoticed.
- **Change:** a failed job keeps its `failed` status and is never retried automatically (`runnable()` only picks open jobs, or claims it holds itself). The worker then carries on with other runnable jobs. To retry, delete the job's status and claim files, as before.
- **Effect:** the change applies the next time the worker is started. SC-2's remaining four models run manually on the cloud; its queue entry is marked `where: cloud` so that a restarted Mac worker does not duplicate them.

## D-041 (2026-12-14, user direction): resolve methodological ambiguities before the atlas; revised order and criteria
The user approved the trajectory in `docs/next_phase_picture.md` with eight adjustments. They apply before any new experiment is scheduled.
1. **Headline stays provisional.** SC-2/SC-3 show that related functions can sit in different component/depth arrangements. They do not establish "models converge on *what* more than *how*" as a general principle. Every statement of it carries the exact counts:
   - SC-2: 5/8 eligible cells strictly (6/8 by the scorer's reading), from 2 of 3 eligible families;
   - SC-3: 2/3 for P1, Qwen only, after two post-look design amendments;
   - the pre-registration/scorer discrepancy is stated wherever SC-2 is cited.
2. **Geometry recalibration first**, with Gröger et al. (ICML 2026) alongside Koepke et al. and Herbst et al.:
   - permutation null-calibration;
   - k-sweeps;
   - non-bijective correspondences;
   - same-modality ceilings.

   Existing vision–language results are not assumed invalid. The aim is to establish which claims survive.
3. **The rule-content factorial moves ahead of the causal-profile atlas.** First establish what the H-057/H-060 codes track: mathematical function, procedure, interpretation, wording or output space. Todd et al.'s function vectors are the methodological reference. Only then compare causal implementations.
4. **Causal-profile comparisons are competence-controlled**, test necessity *and* sufficiency, and use the same behavioural function in every model. A different component assignment counts as a different implementation only after the high-level function is shown to be equivalent.
5. **Shared/specific decomposition is a pilot.** Test reliability and held-out behavioural relevance of residuals before scaling. A stable residual is not by itself a meaningful private representation.
6. **COM-1 is revisited against Ramesh & Li (ICML 2025),** who replace the receiver's last-token activation at an intermediate layer. Our noun-position transplant is not that design. Test before concluding anything about latent communication:
   - receiver-relevant positions;
   - replacement vs addition;
   - same-family vs cross-family pairs.
7. **Optional, small: supervised error probing** (starting point Sun et al., EMNLP 2025). Distinguish three claims:
   - error information is encoded;
   - an external observer can decode it;
   - the model monitors and corrects itself.
8. **Reorganisation criteria revised:**
   - separate functional, representational and causal novelty;
   - out-of-linear-span is no longer a necessary condition for every form of reorganisation;
   - distinguish persistent parameter change from external memory and retained state.

**Not now:** large-scale training, crosscoder/USAE, 7–8B scaling.

## D-042 (2026-12-15, user direction): next-round adjustments; H-070 becomes the main line
The user's "Next-round adjustments" (advisory; my judgment applies):
1. **H-070 is the main priority.** What do the codes encode: mathematical function, abstract decision criterion, procedure, or task-specific computation? New tests:
   - reversed operand order;
   - changed values that preserve order;
   - non-numeric ordered candidates;
   - equal operands;
   - procedurally different, equivalent rules.

   No "shared output-selection mechanism" until it is causally shown. Working phrase: *different internal codes can control distinct selection criteria over a shared set of candidate outputs.* The "shared 'which operand is emitted' stage" reading in the H-070 result entry (2026-12-14 23:26) is withdrawn as an interpretation. The entry itself stays unedited.
2. **Procedure vs function:** competence-screen every target rule first. A model that cannot execute a rule tells us nothing about its representation.
3. **Dose-response is standard** (α 0.5 / 1 / 2) for every cross-transfer comparison. Direction alignment (cosine) is kept apart from functional equivalence (same effect across dose). H-069 is phrased narrowly: the asymmetry is explained by target sensitivity, which does not establish that private components are absent.
4. **H-033 stays alive, unconfirmed.** A redesign is to be specified:
   - more relation kinds;
   - independent examples;
   - balanced object-role combinations;
   - a null that keeps low-level layout but breaks semantic correspondence.

   The aim is to tell relational correspondence from stimulus-induced structure, not to win significance.
5. **COM-2:** run the cross-layer sender → receiver pairing once, with a stopping rule written beforehand. If it is negative, stop the discrete-attribute latent-channel line and move to a reasoning or graded-information task.
6. Representational and computational correspondence are separate, possibly related phenomena: a hypothesis, not a frame.
7. No scaling yet.

**Order:**
1. RF-2 (the H-070 factorial, with equal-operand and non-numeric tests).
2. Competence-controlled causal comparison with dose curves.
3. H-033 redesign.
4. Decomposition pilot.
5. COM-2b once, then move on.

COM-2b runs after RF-2 on the same CPU, because only one model may be loaded at a time.

## D-043 (2026-12-15): stop COM-2b at 2/3 receivers once the verdict could not change
The pre-registered positive criterion needs ≥ 2/3 receivers. Qwen-1.5B (best 0.11) and SmolLM (best 0.05) both failed, so the OLMo result could not flip the verdict. Its first run was killed by the 30-min background limit. A rerun would cost ~1 h of the only CPU, and H-071 (priority 1) was waiting. I stopped it and recorded the deviation in FINDINGS. Also killed a stale wait-loop of mine whose `pgrep -f` matched its own command line, so it would never have exited. Lesson: chain runs through a script file, not `bash -c "...pattern..."`.

## D-044 (2026-12-15): strategic review — adjudicate line A before deepening it; add model organisms; stricter evidence rules
Full reasoning: `docs/strategic_review_2026-12-15.md` (written at the user's request for an independent assessment).
- **Evidence ledger:** the ~20 held-out confirmations reduce to about six lines of evidence. Line A (in-context rule codes: one vector construction, one generator lineage, 3 families) holds about 60% of them. Those confirmations are held-out within one paradigm, not independent.
- **Untested rival for line A:** the "size code" may be injection of the ordinary magnitude concept, not a computed criterion. RQ1 tests it:
  - stated-rule codes versus example-induced codes (no criterion word) versus concept vectors from non-rule sentences;
  - interchange interventions as the primary readout;
  - TOST for null claims; development on the current 3 models, one look on test and on 2 new families.
- **Pause:** all further line-A mechanism work (SS-3, criterion interaction, answer-token counterbalancing, H-049/067/068), conflict and capture lines, H-062/065, DP-1 scale-up.
- **Abandon:** the shared late-selection-stage search; single-state communication on discrete attributes; adaptive computation and multi-model cooperation as goals.
- **New methodology:** a CPU-trainable model-organism pilot (synthetic world, known latents, shared versus disjoint vocabulary, 5 seeds).
  - **Kill:** < 90% held-out accuracy within 2 CPU-hours per model, or interchange alignment < 0.8 in more than 1/5 seeds.
- **New rules:**
  - effect sizes with CIs are always reported alongside pass/fail;
  - TOST for "does nothing" claims;
  - families, not models, are the replication unit;
  - "replicated" requires a generator written from a frozen specification plus a family not used in development;
  - after a failed prediction, write which hypothesis loses support before designing any follow-up.
- **Stopping rule:** if RQ1 finds concept injection, the criterion vocabulary is retired and line-A mechanism work stops.
- **G3c:** finishes its single pre-registered look unchanged.

## D-045 (2026-12-15): new held-out families for RQ1, screened before use
RQ1 confirmation could not be read in Pythia-1.4B or OLMo-1B: they fail even the stated rules on the test items. Choosing them on an S2-only pilot was a design error.
- **Decision:** screen ungated, hook-compatible families on the TRAIN split for competence on every RQ1 rule before any effect is measured.
  - Candidates: StableLM-2-1.6B, Falcon3-1B, Falcon3-3B (Llama-architecture).
  - Excluded: Llama and Gemma (gated; ask-list), Phi-2 (lm_head bias; our log-prob readout ignores it), Granite (logit scaling).
- **Next:** pre-register a held-out-family confirmation of H-081 on the test split (lab and independent stimuli) in the families that pass the size gates.
- **Note:** this is a new test chosen after seeing RQ1, aimed at the one clause that could not be read. It is not a re-run of a failed test.

## D-046 (2026-12-15): gated families Gemma-2 and Llama-3.2 join the held-out-family screen
The user granted gated access on the Mac (HF login there only; the token is never read by this session). Gemma-2-2B downloads; Llama-3.2-3B is still awaiting Meta's licence approval.
- **Readout fix, model-aware:** `last_logprobs` computes log-probs as fp32 `h @ W^T`, which skips any post-unembedding transform. That was why Granite was excluded (D-045). It would also skip Gemma-2's final-logit soft-capping (`30·tanh(z/30)`).
  - `_logit_transform` now applies `final_logit_softcapping` and `logits_scaling` when the config has them. It is a no-op for every model used so far, whose configs lack both fields; unit test `tests/test_logit_transform.py`.
  - `scripts/check_readout.py` compares our readout with the model's own forward logits before any Gemma run. The job aborts on a mismatch (> 0.15 nat on the reference top-20).
- **Procedure:** same as D-045. Screen on TRAIN for competence on every RQ1 rule (lab and independent stimuli). No effects are measured. Only families passing the size gates get a pre-registered test-split confirmation of H-081 / H-078.
- **Llama-3.2-3B** (sha pinned) is registered in `lab/models.py` and is screened once access is granted.
- Phi-2 stays excluded: the lm_head bias is a different readout gap, and we have enough families.

## D-047 (2026-12-16): random-init donor audit of every confirmed cross-model map claim
ORG-5 (organisms) and the H-038 audit (LLMs, val) showed that a linear map from an untrained network can reproduce much of a "transfer". The recipient's decision is read off a few dominant or contrast directions that any consistent donor-side difference can be mapped onto. Floors based on random *directions* did not catch this.
- **Decision:** every confirmed cross-model *map* claim gets a multi-seed random-init donor floor on its val split before it is cited again.
  - Same scripts and maps; seeded random-init donors `rand<k>:<base>`.
  - Reading per claim: generic if random ≥ 0.5 × trained, donor-specific if ≤ 0.2 ×, otherwise intermediate.
  - A generic reading rewords the claim (what transfers is a generic component); it does not delete the measured effect.
- **Order, by risk** (binary or label outcomes through fitted maps first): H-038 (done: generic), H-024/H-020, H-025, H-029/H-031, H-034, H-057 (cross-family part).
- **Low risk, audited last:** claims whose outcome is a specific fact out of many (H-001, H-006, H-007), and H-023, which is itself a negative result.
- **Process rule from now on:** a random-init donor floor (≥ 3 seeds) is part of every new cross-model map experiment.
- **Addendum (same day, after the H-025 audit):** subtracting an other-content donor through the same map, as H-025 does, also protects against the artefact. Claims built that way are lower priority in the audit.

## D-048 (2026-12-16): the D-047 audit statistic is optimistic for random donors; re-audit H-024 and H-031 with cross-validated layer choice
- **Observation (post-look, val):** the H-024 and H-031 audits took the best of 4 layer pairs on the same split they scored. Random donors' effects are spread more unevenly across layers, so a maximum favours them.
  - H-024 diffw: best-of-4 ratio 0.78, against 0.37 from the median over all layer cells.
  - H-031 restw: 0.56 against 0.24.
- The original confirmations did not have this bias: they chose layers on val and read test once. The audit should match that.
- **Decision:** re-audit both on the test twins, one look.
  - Same donors (3 random-init seeds), recipients and maps.
  - Layer pair chosen per (rule, donor, recipient) on the val randdonor run.
  - Scorer `experiments/p2_randdonor_xval_score.py`. Pointed at val, it reproduces the D-047 numbers exactly.
- **Unaffected audits:**
  - H-038 used one fixed layer, so its generic verdict stands.
  - H-029 (donor-specific) and H-034, H-035 (intermediate) could only move toward donor-specific if the selection bias were removed.
- **Rule from now on:** random-donor floors use the same selection procedure as the claim they test (selection on one split, reading on another). Never a maximum on the scored split.

## D-049 (2026-12-16): programme reassessment — information vs learned organisation
In answer to your request for an independent reassessment; full reasoning in `docs/strategic_review_2026-12-16.md`.
- **Central question revised.** Old: "what do models share". New: *when does learning turn information that is present into a variable the model computes with; is it the same across independently trained systems, judged by causal role rather than a fitted map; does it compose?*
  - Why: D-047/D-048, ORG-5 and H-084 show untrained donors reproduce much of map-based transfer. A fitted map acts as a supervised probe onto the recipient's low-dimensional readout.
- **Paper-level lines:**
  - **P1:** untrained-donor floors for cross-model transfer (methods; nearly ready, waits on H-085).
  - **P2:** criterion variable (RQ1); needs DAS identification, a composition test and a second implementation.
  - **P3:** learned format vs information over training and across objectives.
  - All else exploratory.
- **Dropped as explanatory variables or evidence:**
  - nature/convention (kept as a tag only);
  - raw global geometric convergence;
  - single-direction cross-model steering without untrained floors;
  - organism map-transfer claims.

  The organisms are kept, for formation and weight-level integration.
- **New standing method rules:**
  - every cross-model number carries a multi-seed untrained-donor floor, a token one-hot donor floor and the sham/noise set, with selection matched to the claim;
  - token-visible and processed positions are reported separately;
  - interchange interventions come before additive steering for "uses X" claims;
  - TOST for nulls;
  - the board counts lines of evidence.
- **Your unification view:** not testable with frozen models in context. It is tested by merging and distilling organisms (E5).
- **Order:** H-085 → token one-hot donor → P1 package (external method + H-001) → E3 Pythia pilot → E5 organism pilot → P2 DAS and composition.

## D-050 (2026-12-16): Research Direction Review, one primary programme ("Calibrated Correspondence")
- **Document:** `docs/research_programme_v2_2026-12-16.md`, written at the owner's request for an independent review.
- **Primary programme:** which causally used variables are learned and shared across independently trained LMs after subtracting the floor ladder:
  - sham;
  - random direction;
  - shuffled map;
  - token identity (embedding-only donor);
  - corpus statistics (PPMI-SVD donor, new);
  - multi-seed random-init architecture;
  - trained same-family;
  - trained cross-family.
- **Reserve:** line T (format before behaviour), gated by R4. R4 applies Kim, Raj & Vosoughi's controls (NeurIPS 2026: task reassignment, fixed-step alarm, grid dependence) plus a corpus floor. Kill: unrelated ordered variables reach format at the same step and a fixed alarm predicts as well → H-086 relabelled as a generic early format.
- **Why not T as primary:**
  - Tigges et al. 2024 already date greater-than emergence on Pythia;
  - He et al. 2026 explain decodable-before-expressed by readout lag (window 0.4–1.1% of training);
  - Kim et al. 2026 show such leads often survive task reassignment;
  - our t_format = 512 is identical in all 8 runs.
- **Evidence honesty:** the registry's "replicated" for H-086 contradicts the ledger definition (new generator from frozen spec plus held-out family). Action: introduce `replicated_seeds`.
- **Stopped:**
  - new rule-code band mechanics;
  - integration and emergence;
  - vision, affect and the communication lines (archive with closing summaries);
  - nature/convention as a headline;
  - UI features;
  - new organism worlds before R2.
- **Order:** registry relabel → V-1 val/test → H-089 scoring → R4 pilot → `lab/floors.py` and the R1 pre-registration → corpus donor → independent stimuli spec (R2) → P1 outline.
- **Supersedes:** the order in D-049. D-049's paper lines remain, with P1 first.

## D-051 (2026-12-16): plan rev. 2 after the owner's review of D-050
- **Document:** `docs/research_programme_v2_2026-12-16.md`, rev. 2. Sections 3, 4 and 6–10 rewritten; the evidence and literature sections are unchanged.
- **Scientific object:** learned computational variables, classified as functionally shared, private, apparent (baseline-explained) or undetermined. Transfer, steering and interchange are measurement techniques.
- **R1:**
  - a fairness protocol across baselines (information content, dimensionality, normalisation, alignment, per-donor layer selection on val, identical validation);
  - absolute effects with CIs first;
  - D-047 bands become operational, with a sensitivity grid (specific 0.1/0.2/0.3, generic 0.4/0.5/0.6);
  - the candidate pool is historical claims plus an open screen of computed variables;
  - the advancement rule is fixed in advance, and R1 data are never reused in R2.
- **R1-X:** a written selection rule for external claims and faithful reproduction before any baseline. Own-history audits are kept separate from statements about the literature. V-1/H-091 is reclassified as an audit of our own construct, not a reproduction of Chen et al.
- **R2:**
  - frozen spec with hash;
  - stimuli from a separate session with no repo or results access (same underlying model, a stated limit);
  - a never-used family (Granite/Phi-2/StableLM-2/Falcon3); Llama-3.2 is now a development family;
  - independent scoring implementation;
  - verdicts: shared / not confirmed / unreadable.
- **R3:** within-model necessity, sufficiency, counterfactual consistency and restoration, then cross-model. Controls: random subspaces, label-shuffled DAS, untrained-model DAS, held-out items and values, OOD checks, dormant-pathway split, dose-response.
- **H-081:** one candidate among several.
- **H-086:** reserve, with reopening conditions.
- **Publication:** conditional bars (methods paper needs generality over ≥ 2 families and ≥ 2 techniques plus a faithful external reproduction). Time estimates are no longer plans.
- **Data-driven addition:** the trained-embedding baseline (R_token-t), because of H-091.

## D-052 (2026-12-16): R1 protocol frozen; XS-1 first; corrections to D-050/D-051
- **R1 protocol:** `docs/r1_protocol.md` (candidate pool, fairness protocol, reporting, classification, advancement rule, R1-X selection rule), frozen before any R1 measurement.
- **First R1 experiment:** XS-1, the cross-family size code. It is the only candidate with within-model causal use in several families and no cross-model test.
- **Correction 1:** H-081/H-071 are within-model results replicated across families, not cross-model transfers (plan rev. 2b).
- **Correction 2:** StableLM-2, Falcon3 and Gemma-2 were already used in the RQ1 screens and tests, so they are not R2 held-out candidates. Never-used candidates are Granite, Phi-2 and Danube2. `data/indep_rq1` is development material (plan rev. 2c).
- **H-089:** the coupling claim is not supported (within-size ρ ≈ 0.1); the descriptor holds. The training-dynamics line stays in reserve.

## D-053 (2026-12-16): R1-X qualifying list (rule: `docs/r1_protocol.md` §6)
- **Searches** (2026-12-16):
  - firecrawl: "transferring steering vectors features between language models affine mapping residual stream NeurIPS 2025";
  - firecrawl: "cross-model transfer of representations language models shared features universal sparse autoencoder model stitching 2025 2026 arXiv";
  - arXiv API: `abs:"steering vector" AND abs:transfer AND abs:"across models"`.
- **Qualify** (3, so no random draw is needed):
  1. Chen, Merullo, Stolfo & Pavlick, arXiv 2506.06609 (NeurIPS 2025): an affine map between residual streams transfers SAEs, probes and steering vectors. Ungated ≤ 3B settings: Pythia-70m → 160m and GPT-2 small → medium. **Reproduce first:** it is closest to V-1/H-091, which already showed that a trained embedding-only donor beats the full model in our version of this construct.
  2. Oozeer et al., arXiv 2503.04429 (ICML 2025): steering-vector transfer for backdoor removal and refusal. Public code (withmartian). Ungated setting: Qwen2.5 0.5B → 1.5B.
  3. Lan et al., arXiv 2410.06981: SAE feature-space similarity (SVCCA/RSA) across Pythia and Gemma. No venue verified, so it qualifies only through the "≥ 1 major revision" clause (v1 Oct 2024 → v4 May 2025). I cannot verify how large the revisions are. **Included on the literal version count, flagged as borderline.** It is a similarity claim, not a transfer claim, so its R1 test is the floor ladder applied to its similarity metric.
- **Excluded:**

  | paper | reason |
  |---|---|
  | Armstrong et al. 2603.20406 | all source models ≥ 7B |
  | Bello et al. 2506.00653 | arXiv only; v2 and v3 were corrections within days |
  | Agarwal 2608.05164 | v1 only |
  | SharedSAE 2609.04344 | v1 only |
  | Universal Activation Bus 2608.09521 | v1 only |
  | Master Key 2604.06377 | no venue; models 4B–14B |
  | Zhuang 2604.02113 | v1 only |
  | Armstrong et al. 2611.12675 ("Interpretability Is Not Model-Specific") | v1 only (Nov 2026) |

  2611.12675 is substantively close: 110 pairs from 1B to 72B, and control directions recover ≤ 1%. It goes in the literature notes, not in R1-X.
- **This is not a claim about the literature.** R1-X asks whether *these specific results*, reproduced faithfully, survive our floor ladder (random-init donors, embedding-only donors, shuffled maps). A failed reproduction is reported as a failed reproduction, not as a refutation.

## D-054 (2026-12-16): bf16 degrades small Pythia models; fp32 for them from now on, plus an audit
- **Observation** (12 held-out OpenWebText docs, 512-token context, next-token CE in nats):

  | model | bf16 | fp32 | Δ |
  |---|---|---|---|
  | pythia-70m-deduped | 5.60 | 3.75 | +1.85 |
  | pythia-160m | 3.82 | 3.31 | +0.51 |
  | pythia-410m | 2.95 | 2.92 | +0.03 |

  The fp32 values match Chen et al. Table 1 (3.60 / 3.14 on their own sample). The degradation is uniform over positions 0–511, so short prompts are affected as well.
- **Cause (not yet localised):** Pythia was trained in fp16. Small models have outlier activations, and bf16 (8-bit mantissa) loses precision on them. Where exactly the error enters is not examined.
- **Decision:**
  - `LAB_DTYPE=float32` overrides the bf16 default in `lab/models.py`.
  - R1-X-1 runs in fp32.
  - Every Pythia ≤ 160m experiment from now on runs in fp32.
- **Audit:** Pythia-160m results produced in bf16 ran on a model 0.5 nats worse than the real one. This covers V-1/H-091, E3/R4/H-086 and H-089 (160m seeds).
  - H-091 is the most exposed: degraded deep states and intact embeddings would bias it in exactly its own direction (embedding-only ≥ trained).
  - V-1 test is re-run in fp32 as an audit (FINDINGS entry). Nothing else changes, and no new test look is used for selection.
  - The other Pythia results are listed as "bf16-exposed" in REPORT until re-run.

## D-055 (2026-12-16): R1-X-1 stage 1 failed narrowly; stage 2 runs as exploratory
- Under protocol §6.2, baselines are added only after a successful reproduction. Stage 1 failed the accuracy criterion (−0.066 vs −0.05), but:
  - the stitch fidelity reproduces the paper's Table 1;
  - the shortfall is a pure offset error (AUC preserved within 0.02 on every task).
- Running the floors anyway is informative about the R1 question (does a random-init donor's stitch also preserve the ranking?), so stage 2 runs, labelled **exploratory**.
- AUC is added after the look, as secondary. The stage-1 verdict stays "failed reproduction (accuracy criterion)".

## D-056 (2026-12-16): R1-X-2 (Oozeer et al.) setting and deviations
- **Setting:** the I-HATE-YOU backdoor, Qwen2.5-0.5B-Instruct (IHY fine-tune, exp 23.1) layer 13 → Qwen2.5-1.5B-Instruct (exp 24.1) layer 8, following their notebook and `steering.py`. Scoring is by string match, as their notebook does; the LLM judge (a paid API) is not used.
- **Their mapper checkpoint is not public** (HF 401). It is retrained with their architecture and objective (Linear–ReLU–Linear, masked MSE, AdamW 1e-4, effective batch 64).
- **Deviations:**
  - a 7k-text subset (≤ 700k tokens) with activations cached once;
  - epochs set so the number of optimiser steps matches theirs (~3,660);
  - patching during prefill with the KV cache, which is equivalent to their per-step patching without cache;
  - fp32;
  - n = 200 eval prompts, with their first-50 setting reported separately.
- **R1 floors:**
  - norm-matched noise;
  - the target's own clean-trigger states (pure 5× scaling);
  - the mapped source clean-trigger states (right map, wrong content);
  - a random-init source through the same mapper, norm-matched.
- The paper itself reports that noise on the trigger activations removes the backdoor, so the noise and scale floors are the decisive comparisons.

## D-057 (2026-12-16): R_stats becomes a required rung for pooled-representation transfer claims
- **Trigger:** R1-X-1c. A static PPMI-SVD donor (no network) reaches 0.94 of the trained donor's AUC in the Chen Pythia setting; embedding-only reaches 0.98.
- **Rule:** any transfer claim measured on sequence-pooled states (probe transfer, pooled similarity, retrieval) must report R_stats (`lab.floors.ppmi_vectors`, same tokenizer, same stitch) next to R_token-t and R_arch. "Trained-specific" is judged against the *strongest* rung, which in that setting is R_token-t.
- **Scope:** position-specific interventions on twin items (XS family, rule codes) are not pooled. There the twins share all tokens except the rule word, so R_stats is not a meaningful donor, and the existing floors stay (other-code, shuffled map, random direction, random-init).
- **Not changed:** the protocol's class definitions and cut grids. This adds a baseline; it does not move a threshold.

## D-058 (2026-12-16): reassessment after R1 interim results
- **Context:** the owner asked for an independent reassessment. Full text: `docs/reassessment_r1_2026-12-16.md`.
- **Readings corrected:**
  - "donor-specific against random-init" is not "learned and shared" (H-090, H-091, Chen);
  - a failed transfer is "undetermined by instrument", not "private";
  - H-037/H-038 are no longer the primary positive case.
- **Experiment order adopted:**
  - E1: lexical audit of H-025 and H-029 (input and output token identity, other-content code);
  - E2: PPMI baseline for H-019 and H-027;
  - E3: cross-seed functional equivalence (H-089 follow-up);
  - E4: a proper test of H-096 (recipient susceptibility);
  - E5: conditional.
- **Programme document:** rev. 3 is proposed in §8 of the reassessment. It is not applied until the owner has compared the reassessment with the other input.

## D-059 (2026-12-17): pause at the owner's request; Mac cleanup limited to regenerable project data
- **Pause:** pending Mac jobs are set to `paused-mac`, so no work runs until resumed.
- **Cleanup:** `scripts/mac_cleanup.sh` deletes only what the repo's .gitignore marks as caches, plus this project's Hugging Face downloads. ORG-4 organism weights and all tracked files are kept.
- **Lesson recorded:** long jobs must checkpoint and respect the one-model rule; the Mac queue needs regular checks, not "wait for the result".
