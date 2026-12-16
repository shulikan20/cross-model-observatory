# Cross-Model Representation Lab: master report

*Consolidated 2026-12-16, ~14:20 UTC. It replaces `docs/intermediate_results_2026-12-16.md` (morning) as the single file to hand to anyone, or to another AI, who needs the current state. The day-by-day notebook is `FINDINGS.md` (never edited retroactively), decisions are in `DECISIONS.md`, and the plan is in `docs/strategic_review_2026-12-16.md` (D-049).*

**Labels used throughout:**
- **Result:** pre-registered, one look at held-out items or held-out models.
- **Observation:** exploratory.
- **Hypothesis:** an untested explanation.
- **Held-out ≠ replicated.** "Replicated" is used only where the result was reproduced in an independent setting, and the kind of independence is stated each time.

**Contents:**
- §1 the master report: status, results, corrections, plans;
- §2 how to read the registry, which is appended in full (Appendix A, also `docs/registry_export.csv`);
- §3 what is new since the 16 December morning reports;
- §4 architecture and resources.

---

## 1. Master research report

### 1.1 The research question now (D-049, 16 December)
The project began as "what do different models share in their internal representations?" (Phase 2 brief). The results of the last three days changed the question:

> **When does learning turn information that is merely present into a variable the model computes with? Is that variable the same across independently trained systems, judged by causal role rather than by a fitted map? Does it compose?**

**Why the question changed (Result, D-047/D-048, ORG-5):**
- Untrained, randomly initialised networks used as "donors" reproduce a large share of our cross-model transfers. A fitted linear map acts as a supervised probe: it lands any consistent difference on the recipient's few readout directions.
- So "B can use A's state" mostly measures whether the information is *decodable*, not whether A and B *organise* it alike.

**What learning adds lies in three things:**
- **format:** linear, abstract, invariant;
- **causal use;**
- **composition.**

The first direct evidence on this comes from the Pythia training curves (§1.3, line T).

### 1.2 Status counts (registry, 89 hypotheses)

| status | n | meaning |
|---|---|---|
| replicated | 3 | H-001 (our replication of an external paper), H-019 (agrees with published convergence-over-training), **H-086 (new; replicated across 7 independent training runs, same code and family)** |
| confirmed on held-out | 29 | pre-registered, one look at new items; mostly one generator lineage |
| supported | 17 | investigative evidence, not a full confirmation |
| open (alive or proposed) | 21 | |
| refuted | 12 | |
| dropped | 7 | design or definition no longer valid |

**Independence:** about seven lines of evidence (Appendix A legend). Line A, in-context rule codes, still holds the largest share of confirmations, and its confirmations are not independent of each other. Nothing has been reproduced with a second implementation (fresh code).

### 1.3 Results by line of evidence

**Line P: untrained-donor audits (method; the main correction of this phase)**
- **D-047:** every confirmed cross-model *map* claim was re-run with multi-seed random-init donors.
- **D-048:** the floor must use the same selection as the claim (layer chosen on val, read on test).

| claim | random / trained | verdict |
|---|---|---|
| H-038 rule component across families | 0.61 / 0.99 | generic → downgraded to alive |
| H-024 one-word label transplant | 0.77 / 1.03 (test) | generic → downgraded to alive |
| H-082/083 organism codes (20 random nets) | ≈ half of trained | generic-to-partial → alive |
| H-031 operator, processed part (replacement) | 0.05 / 0.14 (test) | intermediate → stands; **scope narrowed today** (below) |
| H-034 object at shallow depth | 0.15 / 0.38 | intermediate → stands |
| H-035 vision → LM relation kind (6 random ViTs) | 0.64 / 0.80 (chance 0.5) | intermediate → stands, margin +0.15 |
| H-025 latent channel, late final position | 0.04 / 0.44 | donor-specific → stands |
| H-029 operator stitched within Qwen | 0.00 / 0.34 | donor-specific → stands |

- **H-084 (supported):** a single random seed is not a valid floor when the recipient's target subspace is low-dimensional. Across seeds the floor ranges from 0 to 1.
- **H-085 (today): untestable as pre-registered.** Details in §3.
  - Trained donors themselves transfer almost nothing through token-identical positions on 8 new rules.
  - At token-differing positions, random donors reach 0.47 of trained.
  - A new confound appeared: random-donor states placed in replacement mode also *damage* the recipient.
- **E2 (running):** token-identity-only donors (an embedding lookup with no network) test whether an untrained network adds anything beyond token identity.

**Line T: formation over training (new today)**
- **H-086 (replicated across 7 Pythia training runs):** on the greater-than task ("from the year 1732 to the year 17__"):
  - the year's identity is perfectly readable at initialisation;
  - a linear magnitude code that generalises to unseen years and sentence frames is absent at init and appears by step 512, while behaviour is at chance;
  - behaviour follows at steps 2000–4000;
  - once behaviour exists, swapping only the rank-1 magnitude direction moves 35–58% of a full swap (random direction ≈ 0).
- **H-088 (supported, 6/6 held-out seeds):** the early code is partly *reorganised* between steps 512 and 1000, exactly when behaviour appears, and is stable afterwards.
- **H-087 (supported):** the code is computed in the middle layers first and written into the input embedding later.
- **H-089 (open; test queued):** independent seeds reach the same behaviour with different read-out depths (dependence at half depth 0.29–0.94). That is "same function, different routing" within one architecture.

**Line A: in-context rules and rule codes (Qwen, SmolLM, OLMo; one generator lineage)**
- **Within-model findings stand** (no maps involved, so the audits do not touch them):
  - **H-018:** models attach a rule's property by association, whether or not the rule applies; larger models add some real application.
  - **H-017:** classification rules are looked up at answer time, not compiled.
  - **H-046/H-047:** rule codes switch plain-language questions.
  - **H-057/H-060:** the max/min code transfers across wordings and follows the computation, not the concept word.
  - **H-071:** the size code acts across domains: two-digit numbers, animals.
  - **H-073:** size and position codes are separately necessary.
- **H-081: the stated max/min code is not reducible to an injected size concept.**
  - Confirmed in two held-out families (Falcon3-3B, Gemma-2-2B), on lab stimuli and on independently written stimuli from a frozen specification.
  - Llama-3.2-3B agrees on the independent set; its own-stimulus test was unreadable (0.28 < 0.30 gate).
  - This is the strongest line-A result.
- **Unreconciled:** H-051 (codes track the textual edit more than the computation; Qwen only) vs H-057/H-060.
- **Corrections on 15 December:**
  - H-071's "inert inside first/second rules" and H-073's "position overrides size" hold only for named candidates with stated quantities, not for digits. Cause: averaging over operand order.
  - H-075 refuted: there is no shared rank-1–3 late selection stage.
- **Cross-model parts:**
  - H-038 and H-024 downgraded (generic).
  - H-031 narrowed to operator-identity swaps (H-085 test: 7 of 8 new rule kinds show no processed-part transfer).
  - H-029 and H-025 stand (donor-specific).

**Line B: language and form**
- **H-041:** a band exists where retrieved content is form-invariant, geometrically and functionally; cross-form patch 1.01–1.05 of same-form in 3 families.
- **H-042:** output language/register and task computation are dissociable (two families fully; Qwen one-way).
- **H-045:** narrowed. Stored fact differences are shared only across forms with the same value order; the "language-specific" reading is not supported.
- **H-062:** open. **H-065:** confirmed.
- This line overlaps published work and stays exploratory.

**Line C: vision ↔ language**
- **H-027:** image-only encoders share class-level similarity with LMs beyond low-level statistics. It survives permutation calibration against the Gröger et al. confounds; cross-modal similarity is 0.41–0.57 of the same-modality ceiling.
- **H-028:** conventional symbols (flags) are much less shared, and CLIP recovers more. A domain confound remains.
- **H-033 refuted** (G3c redesign): relational organisation beyond pixel layout is explained by the stimulus.
  - The REPORT's earlier "plain words" item 13 said "confirmed"; that has been superseded since 15 December.
- **H-035 (intermediate on the floor):** relation kind mapped from image-only encoders shifts LM relation choice, +0.15 over random ViTs.
- **H-063:** image-only encoders bind spatial role to the object.

**Line D: conflict and resistance**
- **H-036:** resistance to a foreign rule state is a strength threshold, not opposition.
- **H-054:** open (the later rule wins).
- **H-055 refuted:** larger models do not discount hearsay more.
- **H-061 refuted:** symbol capture is not adjacency.

**Line E: communication between models**
- **H-022:** through text, B updates by message content, not by sender.
- **H-023 / H-025:** the latent-channel deficit was a map limit. With task-fitted maps the latent channel works and is donor-specific.
- **H-010, H-005 (supported):** for discrete facts a one-token text hint beats an aligned latent state; text voting beats pooled states.
- **H-004 refuted:** pooling mapped states does not beat the best donor.
- **H-043 refuted:** a narrator with internal-state access does not beat self-confidence.

**Line F: shared vs private; phase 1; convergence**
- **H-001 replicated:** subject-state transfer after rotation works at small scale.
- **H-007:** deep donors carry retrieved knowledge.
- **H-011:** transfer runs through a low-dimensional readout subspace. This is the root of the later "map-as-probe" diagnosis.
- **H-012/H-013:** geometric agreement ranks layers, but its optimum is not the functional optimum.
- **H-019 replicated:** cross-family alignment grows early in training (Pythia, OLMo).
- **H-026 refuted.**
- **H-072:** open; model-specific residuals are behaviourally tiny.

**Line G: affect words**
- **H-021:** human affect ratings are linearly present (valence most), and models share affect-word geometry with each other much more than with the 3-D human space.

**Line O: model organisms (small transformers trained from scratch on synthetic worlds)**
- The ORG-1 to ORG-5 map-transfer claims (H-082, H-083) were downgraded by the 20-network floors.
- H-080 is proposed.
- The organisms are kept for formation and integration studies (D-049), not for transfer claims.

**Dropped as an explanatory variable: nature vs convention.**
- H-016 dropped and H-056 refuted.
- It is confounded with frequency, visual arbitrariness and domain.
- It stays as a stimulus tag only.

### 1.4 Corrections and changed interpretations (most recent first)

| date | what changed | why |
|---|---|---|
| 16 Dec, afternoon | **H-031 scope narrowed** to operator-identity swaps | H-085 test: no processed-part transfer on 7 of 8 new rule kinds |
| 16 Dec, midday | **New confound: damage asymmetry in replacement designs** | random-donor states replacing B's positions drop transfer (0.31 → 0.11) even where they carry no contrast; trained-vs-random gaps there are upper bounds on shared content |
| 16 Dec, midday | H-085 untestable as pre-registered | its precondition failed (trained restw 0.021 < 0.05) |
| 16 Dec, morning | **Central question revised** (D-049) | untrained donors reproduce much of map transfer |
| 16 Dec, morning | **H-031 restored to confirmed**, after briefly being "generic" | D-048: the first audit took the best layer on the scored split, which favoured random donors |
| 16 Dec, morning | H-024 stays generic out of sample | D-048 test re-audit 0.77 / 1.03 |
| 15 Dec, night | H-038, H-024, H-082, H-083 downgraded | D-047 random-donor floors |
| 15 Dec | H-082/H-083 one-seed floors invalid (H-084) | 20-net floors range 0–1 |
| 15 Dec | H-033 refuted after redesign | stimulus-induced structure |
| 15 Dec | H-071 and H-073 clauses narrowed | averaging over operand order |
| earlier | H-016 dropped, H-056 refuted; H-045 language reading withdrawn; H-023 model-specific reading withdrawn | see FINDINGS |

### 1.5 Plans and queue

**Running or queued now:**

| id | where | what | status / ETA |
|---|---|---|---|
| p2-h085e2-test (E2) | Mac | token-identity donors on the H-085 pairs; scored with the H-085 runs | running; about 15:00 UTC |
| p2-h089 | Mac | read-out depth vs identity across 12 unseen PolyPythia seeds (finals) | queued after E2; about 1 h |

**Next, in order (D-049; my current priorities):**
1. **P1 methods paper (untrained-donor floors):**
   - finish E2;
   - add a distribution-matched replacement control for the damage confound;
   - apply the audit to one external transfer method (affine stitching, Chen et al. NeurIPS 2025) and to H-001;
   - write up.
2. **Line T:**
   - a second variable with no magnitude prior;
   - map-free comparison of the learned variable across PolyPythia seeds (same causal role, different coordinates or routing?);
   - the mundane-mechanism control for H-086: trace when the read-out circuit forms.
3. **E5 integration pilot:** merge or distil two organisms trained on different rules of one world, plus one deliberately incompatible pair. This is the first direct test of your unification view, which needs weight change, not in-context interaction.
4. **P2 criterion variable (H-081):**
   - DAS-style interchange identification;
   - a composition test (size × position);
   - a second implementation.
5. **Paused:** new vision, affect, form/language, conflict and communication experiments.

**Asks outstanding:** none. Everything planned fits on the container plus your Mac.

---

## 2. Experiment registry: how to read Appendix A

**What each row contains:**
- hypothesis ID and statement;
- line of evidence;
- status and evidence level;
- the pre-registered prediction and kill criterion as stored;
- linked runs, with models and design size read from each run's config where available;
- the latest status note, which usually holds the main numbers;
- other hypotheses citing it (dependencies).

**Honest limits of the export:**
- **Uncertainty intervals:** bootstrap 95% CIs over items exist for the RQ1 cluster (`docs/retrofit_ci.md`) and appear in individual FINDINGS entries where computed. Most other results are medians over cells, with no CI. This is a known gap; the P1 and P2 write-ups will add CIs.
- **Sample sizes:** given as design parameters, e.g. rules × pairs per rule, splits and seeds. Exact counts of usable items, after competence gates, are in each run's `score.txt`.
- **Models:** for about half the hypotheses, the models are not machine-readable from the configs, because older configs use different keys. They are stated in the FINDINGS entry.
- **Dependencies:** "cited by" is computed from the text of statements and notes. Conceptual dependencies are summarised in §1.3 and in `docs/evidence_ledger.md`.

---

## 3. New since the 16 December morning reports

1. **H-085, untestable.** Run `runs/p2-h085-test`: 8 held-out rules, 5 trained and 4 random-init donors, 2 recipients, 60 cells per kind.

   | positions | trained median | random median | ratio |
   |---|---|---|---|
   | token-differing (diffw) | 0.659 | 0.311 | 0.47 |
   | token-identical (restw) | **0.021** | 0.027 | n/a |
   | both | 0.613 | 0.106 | 0.17 |

   - The precondition (trained > 0.05 in both groups) failed, so no verdict was read.
   - Per rule, only operator-identity swap (opswap, 0.19) shows processed-part transfer. Hence H-031's scope note.
   - "Both" looks donor-specific, but trained donors are unchanged by adding restw, while random ones drop (0.31 → 0.11). Their mapped states there carry no contrast, so the drop is damage.
   - **Hypothesis:** replacement designs partly measure distribution match. A control is needed.
2. **E2 (token-identity donors).** Pre-registered and running. Smoke test: an embedding-only donor gives exactly 0 at token-identical positions, as it must. Prediction: if the embedding lookup reaches ≥ 0.8 of the random-init donor's ratio, then the untrained floor is token identity alone.
3. **E3 and E3b, Pythia checkpoints.**
   - Original seed: P1, P2, P3 and P5 met in both sizes; P4 met in 410M and missed in 160M by 0.001.
   - 6 new seeds: R1, R2 and R3 met in 6/6.
   - Numbers in §1.3, line T.
   - Drift follow-up and read-out depth observations: H-087, H-088, H-089.
4. **No new random-donor audits** beyond H-085. The audit list (D-047) is complete.
5. **No new decision-criterion (RQ1) experiments** since the Llama-3.2-3B result in the morning reports.
6. **Plan change:** D-049. Strategic review: `docs/strategic_review_2026-12-16.md`.
   - The central question was revised.
   - Three paper-level lines:
     - **P1:** untrained-donor floors;
     - **P2:** criterion variable;
     - **P3:** learned format vs information over training.
   - Retired as evidence: nature/convention, raw geometric convergence, single-direction cross-model steering without floors, organism map transfer.
   - New method rules:
     - multi-seed untrained floors plus a token-identity floor;
     - selection-matched reading;
     - token-visible and processed positions reported separately;
     - interchange interventions before additive steering;
     - TOST for nulls.

---

## 4. Architecture and resources

**Repository** (`shulikan20/cross-model-observatory`, branch `claude/loving-noether-e0d8bo`):

| path | contents |
|---|---|
| `lab/` | engine: `models.py` (registry with pinned revisions, random-init and checkpoint names), `extract.py`, `patch.py`, `align.py`, `similarity.py`, `probes.py`, `swaps.py`, `registry.py` (SQLite registry), `memguard.py`, `organisms.py`, `data/` (stimulus generators) |
| `experiments/` | 174 experiment and scoring scripts, one per design |
| `configs/` | 182 YAML configs |
| `runs/` | 413 run folders, each with config, results, git hash and pip freeze, plus a `score.txt` against the pre-registration |
| `lab.db` | registry: 89 hypotheses with status history, 155 registered runs, hypothesis↔run links |
| `jobs/` | shared job queue (`queue.yaml`), claims and status for the workers |
| `scripts/` | `worker.py` (job worker), `report_board.py`, `dashboard_data.py`, `export_registry.py`, `retrofit_ci.py`, `train_organisms.py`, … |
| `ui/` | FastAPI + Next.js lab UI (displays recorded data; computes nothing) |
| `tests/` | sanity checks as unit tests |
| `FINDINGS.md`, `DECISIONS.md`, `REPORT.md` | notebook, decisions, the report you read |

**Experiment infrastructure:**
- Every investigative or confirmatory experiment has a dated FINDINGS pre-registration with predictions and a kill criterion, written before running.
- Selection happens on val; test is read once.
- Long jobs go into `jobs/queue.yaml`. A worker on the Mac claims them through git and pushes results back.
- A live dashboard artifact shows the work board, hypotheses and log.

**Models available** (all ungated unless noted):
- **Qwen2.5:** 0.5B, 1.5B, 3B.
- **SmolLM2:** 360M, 1.7B.
- **Others:** OLMo-2-1B, StableLM-2-1.6B, Falcon3-1B and 3B.
- **Pythia:** 160M, 410M, 1.4B, with all training checkpoints. PolyPythia seeds 1–9 for 160M and 410M are now pinned.
- **Gated, via your Hugging Face login on the Mac:** Gemma-2-2B, Llama-3.2-3B.
- **Vision:** DINOv2-small, a supervised ViT, CLIP ViT-B/32.
- **Random-init versions** of any of these, seeded (`rand<k>:<model>`).
- **Organisms:** small transformers trained here on synthetic worlds.

**Hardware and constraints:**
- **Cloud container:** 4 CPU cores, 15 GB RAM, about 6 GB free disk after today's cleanup. The 25 GB `cache/` holds phase-1 activations.
- **Your Mac:** M-series, 11 cores, 18 GB RAM, about 42 GB free. It runs the worker: `.venv/bin/python scripts/worker.py --name mac`.
- No GPU. Rule: one model in memory at a time, bf16 weights, float64 analysis.
- Practical ceiling: about 3B-parameter models for interventions. Memory guard fixed today: maps are freed per rule, corpus states stored as float16, verified lossless.

**Status of experiments:**
- **Completed today:** D-048 re-audits, H-085, E3, E3b, the E3 drift follow-up.
- **Running:** E2 on the Mac.
- **Queued:** H-089 on the Mac.
- **Planned:** §1.5.

---

# Appendix A: experiment registry

*Generated by `scripts/export_registry.py` from `lab.db` (89 hypotheses, 155 registered runs). Full untruncated text: `docs/registry_export.csv`.*

**Lines of evidence** (results within one line share models, generator lineage and method, so they are not independent): **A** in-context rule codes and rule-state transplants; **B** language and form; **C** vision to LM; **D** conflict and resistance; **E** communication between models; **F** shared vs private; phase-1 transfer; convergence; **G** affect words; **P** untrained-donor audits / method (D-047, D-048, D-049); **T** formation over training (Pythia checkpoints; E3/E3b); **O** model organisms (synthetic worlds).

**Evidence levels:** replicated > held-out confirmation (pre-registered, one look at held-out items) > investigative support > open. *Held-out ≠ replicated.* Uncertainty: bootstrap 95% CIs exist for the RQ1 cluster (`docs/retrofit_ci.md`) and are quoted in FINDINGS where computed; most other results are medians over cells without CIs (stated as a limitation).

## Summary by status

- **replicated** (3): H-001, H-019, H-086
- **confirmed_heldout** (29): H-006, H-007, H-013, H-018, H-020, H-021, H-022, H-023, H-025, H-027, H-028, H-029, H-031, H-034, H-035, H-036, H-041, H-042, H-045, H-046, H-047, H-051, H-057, H-060, H-063, H-065, H-070, H-071, H-081
- **supported** (17): H-005, H-008, H-009, H-010, H-011, H-012, H-014, H-015, H-017, H-040, H-048, H-064, H-073, H-078, H-084, H-087, H-088
- **alive** (18): H-002, H-024, H-037, H-038, H-049, H-054, H-059, H-062, H-067, H-068, H-072, H-074, H-076, H-077, H-082, H-083, H-085, H-089
- **proposed** (3): H-044, H-079, H-080
- **refuted** (12): H-003, H-004, H-026, H-033, H-039, H-043, H-053, H-055, H-056, H-061, H-069, H-075
- **dropped** (7): H-016, H-030, H-032, H-050, H-052, H-058, H-066

## Table (one row per hypothesis)

| id | line | status / evidence | statement | prediction & kill (pre-registered) | models · design | runs | latest note | cited by |
|---|---|---|---|---|---|---|---|---|
| H-001 | G | replicated<br>*independently replicated (our replication of an external paper)* | A rotation + scale fit on centred subject-token states lets a recipient 1-3B model use a donor's subject state for factual recall (Plato's Key replication). | median transfer/self 0.55-0.90; every pair above every control; controls <= 5% **Kill:** median ratio < 0.4, or transfer not above controls for most pairs | qwen1.5b, smollm1.7b, olmo1b, qwen3b<br> | runs/2026-12-11_m1-platos-key-v4 | seeded from phase-1 FINDINGS |  |
| H-002 | G | alive<br>*open* | At 1-3B scale transfer is closer to self-swap (ratio ~0.95) and lower-dimensional (PCA-128 keeps 0.89) than at the paper's scale, because shallow recipient layers leave little to reconcile. | - **Kill:** - | qwen1.5b, smollm1.7b, olmo1b, qwen3b<br> | runs/2026-12-11_m1-platos-key-v4 | seeded from phase-1 FINDINGS |  |
| H-003 | G | refuted<br>*refuted* | The part of B's subject state not predictable from A carries B-specific recall failures. | T2 remainder AUROC exceeds shared by >= 0.03 in >= 8/12 pairs **Kill:** remainder no better than shared on T2 | <br> | runs/2026-12-11_b1-shared-specific | seeded from phase-1 FINDINGS |  |
| H-004 | G | refuted<br>*refuted* | Pooling mapped donor states repairs recipient misses better than the best single donor. | pool3 >= best single donor + 0.03 on donor-known misses **Kill:** pool3 below the best single donor on misses | <br> | runs/2026-12-11_b2-pool-repair | seeded from phase-1 FINDINGS |  |
| H-005 | F | supported<br>*investigative support* | Text majority voting is a better reliability tool than pooled latent states; text disagreement detects errors better than state spread. | vote beats best single by 0.01-0.05; text AUROC >= 0.70 and > state spread **Kill:** - | <br> | runs/2026-12-11_b2-pool-repair | seeded from phase-1 FINDINGS |  |
| H-006 | F | confirmed_heldout<br>*held-out confirmation* | A linear next-token head trained on one model's layer transfers to a same-family sibling through a Procrustes rotation with >= 0.70 retention. | retention >= 0.70 **Kill:** retention < 0.5 | <br> | runs/2026-12-11_b5-draft-heads | seeded from phase-1 FINDINGS |  |
| H-007 | F | confirmed_heldout<br>*held-out confirmation* | Deep donor states deliver the donor's retrieved knowledge, not only subject identity (transfer on facts B does not know, including truly unknown ones). | unknown facts: same_deep - self_same > 0 (CI) in >= 8/12 pairs **Kill:** CI includes 0 in >= 7/12 pairs or median diff < 0.05 | <br> | runs/2026-12-11_m1x-knowledge-vs-identity | M1-X test: unknown-fact same_deep-self_same CI>0 in 9/12, median +0.23 (FINDINGS 2026-12-12 16:45) |  |
| H-008 | F | supported<br>*investigative support* | 'Transfer > self-swap' in some M1 pairs is a layer effect (deep state into shallow layer), not a donor effect. | self_deep_map within 0.05 of same_chosen in the 4 pairs **Kill:** self_deep_map below same_chosen by > 0.05 in >= 3/4 | <br> | runs/2026-12-11_m1x-knowledge-vs-identity | M1-X test: own deep state matches/exceeds transfer in the 4 pairs; kill 0/4; literal 'within 0.05' 2/4 (exceeded) (FINDINGS 16:45) |  |
| H-009 | F | supported<br>*investigative support* | Facts given in context are not carried by the subject token's state (counterfactual in-context facts do not transfer through it). | see FINDINGS B1-B5 pre-registration (B3) **Kill:** - | <br> | runs/2026-12-11_b3-incontext | B3 test: transfer_ctx - noctx median 0.015/0.009, max 0.076 (< 0.10 failure line); self-reference <= 0.041 |  |
| H-010 | F | supported<br>*investigative support* | For discrete facts a short text hint transfers more than an aligned latent state of any size. | see FINDINGS B1-B5 pre-registration (B4) **Kill:** - | qwen1.5b, smollm1.7b<br> | runs/2026-12-11_b4-latent-vs-text | B4 test: 1-token text hint 0.74-0.85 vs latent at <= hint bits 0.12-0.20 (control level) and full latent 0.30-0.45 |  |
| H-011 | F | supported<br>*investigative support* | Self-swap and transfer depend on a low-dimensional readout subspace of the recipient's subject state; Procrustes R^2 ~ 0 because alignment is good inside that subspace and poor outside. | to be written before the run **Kill:** to be written before the run | smollm1.7b__qwen1.5b, qwen3b__olmo1b, olmo1b__smollm1.7b, qwen1.5b__qwen3b<br> | runs/2026-12-12_r1-readout-subspace | R1 test: subspaces of ~128 dims carry 70-75% of self-swap (random: 0); R2 inside 0.3-0.7 vs -0.06 full; but PCA >= gradient subspace (prediction 2 failed) (FINDINGS 17:30) |  |
| H-012 | F | supported<br>*investigative support* | Layer-wise geometric agreement (CKA/RSA/mKNN) ranks layer pairs by cross-model swap transfer, but its optimum differs from the transfer optimum. | median Spearman 0.2-0.7 vs M1 grid, none >0.8; argmax differs in >=8/12 pairs **Kill:** median Spearman <=0 for all three metrics | <br> |  | FINDINGS 19:57: medians 0.55-0.62, argmax differs 12/12; one mKNN pair 0.83>0.8 |  |
| H-013 | F | confirmed_heldout<br>*held-out confirmation* | The phase-1 deep-donor -> shallow-recipient offset is functional, not geometric: geometric best partners sit at equal relative depth. | mean /offset/<=0.15 (CKA) in >=8/12 pairs **Kill:** geometric best partners shifted shallow by >0.2 on average | <br> |  | FINDINGS 19:57: geometric /offset/ 0.09, <=0.15 in 10/12 |  |
| H-014 | B | supported<br>*investigative support* | There is a mid-depth band where a word state is closer to its translations than to other concepts, in every trained model >=1B. | EN->de/fr retrieval peaks at 0.2-0.8 depth, >=0.40; uk/ru lower; random-init <=0.05 **Kill:** peaks <0.40 or outside band, or random-init comparable | <br> |  | FINDINGS 19:57: band+peaks met; random floor missed narrowly (cognates at layer 1) |  |
| H-015 | B | supported<br>*investigative support* | Word senses are separated in mid layers of trained models (same-sense closer than other-sense). | sense margin >0.05 at peak in trained >=1B; within +-0.02 for random-init **Kill:** margin <=0.05 in trained models | <br> |  | FINDINGS 19:57: margins 0.43-0.65; random -0.04; peaks late not mid |  |
| H-016 | G | dropped<br>*dropped* | Nature-tagged concepts have more cross-model neighbourhood agreement than convention-tagged ones (or the reverse). | two-sided; report difference with CI **Kill:** n/a (exploratory) | <br> |  | confirmatory on 120 new words: diff +0.042 (P1 met) but category-cluster CI [-0.002,0.082] includes 0 -> kill rule; diagnosis: insufficient sensitivity at category level (6 clusters/side); random-init +0.007 (FINDINGS 2026-12-13 05:12) |  |
| H-017 | A | supported<br>*investigative support* | In-context classification rules are not re-encoded at later rule positions: the label-property binding is read from the label tokens at answer time (late lookup), whereas an arithmetic operator is partly re-encoded on following tokens. | Other models show the same pattern (restw/rule_rest effect <0.15 for classify, >0.3 for operator at mid depth); transplant of restw states transfers nothing for classify. **Kill:** rule_rest/query positions carry >0.3 for classify in >=2 of 4 other models | <br> |  | FINDINGS 2026-12-13 00:40: late lookup in 5/5 models (train, exploratory) |  |
| H-018 | A | confirmed_heldout<br>*held-out confirmation* | When a rule and an entity are in context, models attach the rule's property to the entity mostly by association, whether or not the entity satisfies the rule; larger models add a growing application component. | Test worlds: application index CI>0 in qwen1.5b/qwen3b/smollm; association ratio >=0.6 in all 5; Qwen ordering 0.5b<1.5b<3b; probe gap >=0.10 in qwen3b, <0.10 in qwen0.5b. **Kill:** Qwen ordering fails, or association ratio <0.6 in >=2 models. | qwen0.5b<br>n_worlds=40; split train/val | runs/p2-formation-debug | FINDINGS 2026-12-12 19:20: P1-P4 met on 10 held-out worlds |  |
| H-019 | G | replicated<br>*agrees with published convergence-over-training results* | Models trained on different data by different teams grow more alike over training; the alignment is absent at initialisation. | Pythia 160M/410M checkpoints: Spearman(step, cross-family CKA) >=0.8 and gain >=0.2; step0 ~ random floor; 160M-410M CKA rises; senses before translations; 410M > 160M at the end. **Kill:** Spearman(step, xfam) <0.5 or gain <0.1 in either size. | <br> |  | FINDINGS 2026-12-13 00:57: OLMo checkpoints R1-R4 met |  |
| H-020 | A | confirmed_heldout<br>*held-out confirmation* | Across models, transplanted rule states carry the label assignment at the label position, not the rule digested onto later tokens. | Test twins: cross-model restw transfer <=0.1 even with an operator-family-fitted map, while within-model restw in qwen1.5b/qwen3b >=0.3; a transplanted classify1 label generalises to new query items (>=0.5 of the within… **Kill:** Cross-model restw >=0.3 with an operator-fitted map (then the earlier null was the map's fault). | <br> |  | interpretation superseded within Qwen by H-029: null was map coverage (no arithmetic text in the fit) |  |
| H-021 | G | confirmed_heldout<br>*held-out confirmation* | Affect (valence, arousal, dominance as rated by humans) is linearly present in word states of trained models, valence most; models share affect-word geometry with each other more than with the 3-D human space. | Held-out words: valence probe Spearman >=0.6 in all trained models, <=0.3 random; V>A>D in >=4/6; cross-model RSA > human RSA for every pair; partial RSA >=0.3. **Kill:** Valence probe <0.6 in >=2 trained models. | <br> |  | FINDINGS 2026-12-13 01:15: E1,E3,E4 met; E2 (A>D) refuted |  |
| H-022 | E | confirmed_heldout<br>*held-out confirmation* | Through a text channel, how much model B updates toward model A's information depends on what A's message says, not on which model sent it (no compatibility effect). | Test worlds: given a correct message, /self - cross/ <=0.10; correct - incorrect >=0.25; last > first in >=14/16 pairs. **Kill:** /self - cross/ > 0.10 given a correct message. | <br> |  | FINDINGS 2026-12-13 01:58: P1-P3 met on test worlds |  |
| H-023 | E | confirmed_heldout<br>*held-out confirmation* | Through a linearly mapped late final-position state, another model's content moves B much less than B's own state does (latent channel is source-dependent, unlike text). | Test worlds, f=0.9: self T>=0.30; non-self T<=0.5*self; non-self T>0.05 **Kill:** non-self T >= 0.75*self T | qwen1.5b, qwen3b, smollm1.7b, olmo1b<br>n_worlds=40; split test / n_worlds=40; split train/val | runs/p2-integration-latent; runs/p2-integration-latent-test | diagnosis (FINDINGS 2026-12-13 04:45): deficit disappears with task-fitted maps (cross 0.45 vs self 0.47 on val) - holds for bank maps only; model-specific reading withdrawn; see H-025 | H-025 |
| H-024 | A | alive<br>*open* | A rule whose label is a single token: its in-context state transplanted at the label positions changes another model's answer (label identity transfers across models). | Test twins, val-chosen layers: classify1 diffw cross-model median >= 0.60 **Kill:** median < 0.30 | qwen1.5b, smollm1.7b, qwen0.5b, qwen3b, olmo1b, rand0:qwen1.5b, rand1:qwen1.5b, rand0:smollm1.7b<br>5 rules; max_pairs_per_rule=24; n_random=3; split test / 5 rules; max_pairs_per_rule=24; n_random=3; split val | runs/p2-rule-transplant; runs/p2-rule-transplant-randdonor; runs/p2-rule-transplant-randdonor-test; runs/p2-rule-transplant-test | D-048 cross-validated audit (test, one look): random 0.77 vs trained 1.03, ratio 0.75 generic; downgrade stands |  |
| H-025 | E | confirmed_heldout<br>*held-out confirmation* | With a linear map fit on same-format prompts from other worlds, a late final-position state moves another model (incl. cross-family) nearly as much as its own state does: the H-023 deficit is a map limit. | Test twins: self T>=0.30; cross-family task-map T >= 0.75*self; task - bank cross T >= 0.15 **Kill:** cross-family task T < 0.5*self T | qwen1.5b, qwen3b, smollm1.7b, olmo1b / qwen1.5b, qwen3b, smollm1.7b, olmo1b, rand:qwen1.5b<br>n_worlds=40; split test / n_worlds=40; split val | runs/p2-integration-latent-randdonor; runs/p2-integration-latent-taskmap; runs/p2-integration-latent-taskmap-test | D-047 audit (val, one random-init seed): random donor (a1-shuffled)/d 0.04 vs trained 0.44 on the task map -> donor-specific; claim stands. | H-023 |
| H-026 | G | refuted<br>*refuted* | Cross-family alignment is mostly built by the transformer blocks while the input embedding is still near its initialisation. | OLMo: emb0>=0.85 at first step with xfam>=0.8*final; emb0(300)>=0.99; init(300)<0.95 **Kill:** emb0 < 0.85 when xfam first reaches 0.8*final | <br> | runs/p2-dip | OLMo: xfam reaches 0.8*final (step 10k) with emb0 0.59 < 0.85 (kill); P2/P3 met: dip with frozen embedding in both families; resolution caveat 300->10k (FINDINGS 2026-12-13 05:26) |  |
| H-027 | C | confirmed_heldout<br>*held-out confirmation* | Vision encoders trained without text (DINOv2-small, supervised ViT) share class-level similarity structure with language models beyond low-level image statistics. | 40 held-out CIFAR classes, CLS, LM depth 0.5: partial RSA (vs random ViT) >= 0.25 in all 10 cells; perm p<0.01; random LM /RSA/<0.1; natural>artifact in >=8/10 **Kill:** partial RSA < 0.1 in >= 5 of 10 cells | <br> | runs/p2-geo-calib; runs/p2-vision | GC-1 audit (permutation null-calibration, Gröger et al.): survives on RSA, partial, CKA, mKNN k=5 and non-bijective I2C, Holm 10/10 on test and explore; cross-modal = 0.41-0.57 of same-modality ceiling. Audit, not a new confirmation. |  |
| H-028 | C | confirmed_heldout<br>*held-out confirmation* | For conventional symbols (flags), image-only vision models share little geometry with LMs (far less than for objects); a text-trained vision model (CLIP) recovers more. | 114 held-out countries, CLS, depth 0.5: image-only partial mean <=0.15; CLIP >=0.10 and >= image-only+0.05; random LM /RSA/<0.05 **Kill:** image-only mean partial >= 0.20, or CLIP condition fails | <br> | runs/p2-flags; runs/p2-geo-calib | GC-1 audit: survives calibration (flags image-only s_cal 0.08 vs objects 0.38; CLIP partial s_cal 0.17-0.20 > image-only 0.06 in 5/5 LMs). Domain confound (G5) still applies. |  |
| H-029 | A | confirmed_heldout<br>*held-out confirmation* | Within Qwen, the operator's processed state is linearly shareable across models once the map covers arithmetic text; earlier digested-part nulls (stitch S3, H-020a) were map coverage. | test twins: operator cross full f0.5 >=0.3 (CI lo >0.15); rest f0.5 >=0.12 (CI lo>0.05); fidelity >=0.93 **Kill:** fidelity >=0.93 and (C1 or C2 fails) | qwen0.5b, qwen1.5b, qwen3b / qwen0.5b, qwen1.5b, qwen3b, rand0:qwen0.5b, rand1:qwen0.5b, rand0:qwen1.5b<br>5 rules; max_pairs_per_rule=12; split val | runs/p2-stitch-arith; runs/p2-stitch-arith-randdonor | D-047 audit (val): random-init Qwen donors map_full 0.00 vs trained 0.34 (ratio 0.01) -> donor-specific; claim stands. | H-020 |
| H-030 | G | dropped<br>*dropped* | With arithmetic-covering maps, the digested operator state (restw) transplants across model families (SmolLM/OLMo <-> Qwen), not only within Qwen. | M: qwen-qwen restw >=0.15; H: cross-fam restw >=0.15 and >=0.5x qwen-qwen **Kill:** M holds and cross-fam restw <=0.08 | <br> | runs/p2-rule-transplant-op-arith | manipulation check failed: qwen-qwen restw 0.07 with arith maps (word-final transplant format); uninformative about families |  |
| H-031 | A | confirmed_heldout<br>*held-out confirmation* | Measured by replacement (carried information, not override), the digested operator state transplants across model families with arithmetic-covering maps. | M: qwen-qwen restw rep>=0.15; H: cross-fam >=0.15 and >=0.5x qwen-qwen; repsh<=0.05 **Kill:** M holds and cross-fam <=0.08 | qwen1.5b, qwen0.5b / qwen1.5b, smollm1.7b, qwen0.5b, qwen3b, olmo1b, rand0:qwen1.5b, rand1:qwen1.5b, rand0:smollm1.7b / qwen1.5b, smollm1.7b, qwen0.5b, qwen3b,…<br>3 rules; max_pairs_per_rule=20; n_random=1; split test / 3 rules; max_pairs_per_rule=20; n_random=1; split val / 8 rule… | runs/p2-h085-test; runs/p2-rule-transplant-op-rep-debug; runs/p2-rule-transplant-op-rep-randdonor; runs/p2-rule-transplant-op-rep-randdonor… | Scope note (H-085 test, exploratory): processed-part transfer absent on 7 of 8 new rule kinds; present only for operator-identity swap (opswap 0.19). Confirmation holds for its own rules only. |  |
| H-032 | G | dropped<br>*dropped* | Image-only vision models and LMs organise relations (spatial, support/contact, size) alike, such that a vision->LM mapping fit on some relations generalises to a held-out relation on unseen objects. | R3: LORO v2l acc (image-only x trained LMs) >=0.25, > pixels +0.05, > rand-LM +0.1; R1 contact beyond pixels; R2 proto RSA >=0.3, partial>=0.2 **Kill:** R3 fails on confirm pairs | <br> | runs/p2-relations | G3 explore: trained vision = pixels at every level (S, G, F, 2v2); random ViT close. Stimuli are layout-determined; LORO retrieval biased below chance. Untestable with this design; not refuted; confirm pairs unused (FINDINGS 2026-12-13 G3 observation). |  |
| H-033 | C | refuted<br>*refuted* | Image-only vision encoders and language models share relational organisation (layout types: vertical-gap, contact, horizontal, size) beyond what pixel layout gives, generalising to unseen objects. | B2: cross-type 2v2 vision->LM >= 0.75, >= pixel floor + 0.10, >= vit-rand + 0.10; trained LMs >= rand LM + 0.10 (FINDINGS 2026-12-13 G3b). **Kill:** B2 fails on the confirm pairs. | <br> | runs/p2-g3c; runs/p2-geo-calib; runs/p2-relations/results_v2_confirm.json | G3c confirm (one look): stimulus-induced. Holm vs layout-matched null 1/16; box-only beats object images (-0.091); label null 16/16. |  |
| H-034 | C | confirmed_heldout<br>*held-out confirmation* | At shallow depth a relation's object can be passed between model families as mapped internal states, as well as the recipient's own states, object-specifically; gone by mid depth | P1 cross lat E(f0.08)>=0.25; P2 minus third >=0.20; P3 >=0.85x self and own_R; P4 cross lat E(f0.5)<=0.10; each >=3/4 recipients (test worlds) **Kill:** P1 or P2 fails on test worlds | qwen1.5b, smollm1.7b, olmo1b, qwen3b / qwen1.5b, smollm1.7b, olmo1b, qwen3b, rand0:qwen1.5b, rand1:qwen1.5b, rand0:smollm1.7b<br>n_worlds=40; split test / n_worlds=40; split val | runs/p2-complement-latent-randdonor; runs/p2-complement-latent-test | D-047 audit (val): f0.08 lat-third random 0.15 vs trained 0.38 (ratio 0.39, intermediate). Trained donors match own states (0.44/0.42, 0.37/0.37); random do not. Stands with caveat: ~40% of the specificity margin is reachable from token identity. |  |
| H-035 | C | confirmed_heldout<br>*held-out confirmation* | LMs use relation-kind information mapped from image-only vision encoders: injected at mid depth it shifts their verbal relation choice toward the depicted relation, for relations and objects not used to fit the map | P1 image-only cross-type functional 2v2 >= 0.70 and >= best floor + 0.10 (oracle >= 0.85 sanity) **Kill:** P1 fails on confirm pairs | <br> | runs/p2-relations-stitch; runs/p2-relations-stitch-randdonor | D-047 audit: 6-seed random-ViT floor 0.64 vs trained 0.80 (explore); ratio 0.46 intermediate; trained margin +0.15 over best seed; stands, quote margin |  |
| H-036 | D | confirmed_heldout<br>*held-out confirmation* | A recipient's resistance to a conflicting foreign rule state is a strength threshold, not opposition: nothing pushes B back past its own rule, and B's own conflicting direction at the foreign norm switches B at least as fully | T1 no median E > 1.05; T2 add_ownN <= add_conf at f 0.25 and 0.5 (test items, operator, cross) **Kill:** T1 or T2 fails | qwen0.5b, qwen1.5b, qwen3b<br>6 rules; max_pairs_per_rule=8; split test | runs/p2-compete-test | Test items: T1-T4 met (max median 0.999; ownN 0.03/0.29 vs conf 0.34/0.58; proj x1 0.89 -> x2 0.04). FINDINGS 2026-12-13 H-036 RESULT |  |
| H-037 | A | alive<br>*open* | At 75% depth the rule-dependent part of the query-token state transfers between Qwen models when the map is fit on twin differences of other rules (not with a whole-state map) | Q1 diff_out x2 >= 0.5 and >= rand x2 + 0.3; Q0 own >= 0.8; Q2 ridge x1 <= 0.15; Q3 each recipient >= 0.4 (test twins) **Kill:** Q1 fails with Q0 met | qwen0.5b, qwen1.5b, qwen3b / qwen1.5b, smollm1.7b, olmo1b, rand0:qwen1.5b, rand1:qwen1.5b, rand2:qwen1.5b, rand0:smollm1.7b, rand1:smollm1.7b, rand0:olmo1b<br>3 rules; max_pairs_per_rule=12; split test / 3 rules; max_pairs_per_rule=12; split val | runs/p2-late-patch-test; runs/p2-late-patch-xf-randdonor | H-084 audit (val, exploratory): random-init donors through the same difference-fitted map reach 0.61 vs trained 0.99 at x2 (0.27 vs 0.69 at x1); random directions 0.06. Transfer is mostly a generic contrast direction; trained donors add ~+0.4. Family-independ… |  |
| H-038 | A | alive<br>*open* | At 75% depth the rule-dependent part of the query-token state transfers between model families (Qwen, SmolLM, OLMo) through a linear map fit on other rules' twin differences | R1 cross-family diff_out x2 >= 0.5 and >= rand x2 + 0.3; R0 own >= 0.8; R2 each recipient (n>=10) >= 0.4 (test twins) **Kill:** R1 fails with R0 met | qwen1.5b, smollm1.7b, olmo1b / qwen1.5b, smollm1.7b, olmo1b, rand0:qwen1.5b, rand1:qwen1.5b, rand2:qwen1.5b, rand0:smollm1.7b, rand1:smollm1.7b, rand0:olmo1b<br>3 rules; max_pairs_per_rule=12; split test / 3 rules; max_pairs_per_rule=12; split val | runs/p2-late-patch-xf-randdonor; runs/p2-late-patch-xf-test | H-084 audit (val, exploratory): random-init donors through the same difference-fitted map reach 0.61 vs trained 0.99 at x2 (0.27 vs 0.69 at x1); random directions 0.06. Transfer is mostly a generic contrast direction; trained donors add ~+0.4. Family-independ… | H-084 |
| H-039 | A | refuted<br>*refuted* | The late rule-dependent difference on query tokens transfers across models via a difference-fitted map for contrasts of kind (add vs multiply, operand order), not only offset sign. | N1: diff_out best alpha >=0.5 and >= rand+0.3 (val) **Kill:** N1 fails on val | qwen0.5b, qwen1.5b, qwen3b<br>5 rules; max_pairs_per_rule=20; split test / 5 rules; max_pairs_per_rule=20; split val | runs/p2-contrast-patch; runs/p2-contrast-patch-test | Held-out test: diff_out x2 0.45 < 0.5 (N1 fails; rand 0.12, ridge 0.70). Kind contrasts cross late via whole-state maps; difference maps generalise only partly. FINDINGS 2026-12-13 H-039 RESULT |  |
| H-040 | A | supported<br>*investigative support* | The larger a rule's late rule-dependent difference relative to the state, the better an ordinary whole-state map carries it across models. | F1: Spearman(footprint, ridge x1) >= 0.5 over >=7 rules (test twins) **Kill:** Spearman < 0.2 | qwen0.5b, qwen1.5b, qwen3b<br>11 rules; max_pairs_per_rule=14; split test | runs/p2-footprint-patch | Test: Spearman 0.62 (criterion met) but fragile: leave-one-out 0.45-0.81, new rules only -0.80 (n 4); only add-vs-multiply carried by ordinary maps; difference maps carry offset-type rules only. FINDINGS 2026-12-14 H-040 RESULT |  |
| H-041 | B | confirmed_heldout<br>*held-out confirmation* | A layer band exists where content is invariant across forms of expression geometrically and functionally (cross-form patch >= 0.8 of same-form). | prediction set before the M1 run **Kill:** no band where cross-form patch >= 0.5 of same-form | <br> | runs/m1-forms-confirm | Confirm entities: retrieved content on question tokens at 0.9 is form-independent (cross/same 1.01-1.05 in 3 families; German facts work as well as English). Narrow: post-retrieval only; stored content = M1b. FINDINGS 2026-12-14 |  |
| H-042 | B | confirmed_heldout<br>*held-out confirmation* | Output language/register steering and task computation are doubly dissociable in 1-3B Transformers. | prediction set before the M2 run **Kill:** accuracy drops at every dose where style shifts beyond random | qwen1.5b, smollm1.7b, olmo1b<br>split confirm / split explore | runs/m2-dissociation; runs/m2-dissociation-confirm | Confirm entities: dissociable in SmolLM and OLMo (style 4-7.6 nats with answer >=0.87), Qwen one-way (near miss); content swap moves language <=0.65 nats in 3/3. Graded at high doses. FINDINGS 2026-12-14 |  |
| H-043 | E | refuted<br>*refuted* | A narrator with access to the doer's internal state predicts the doer's correctness better than the doer's own confidence and better than a text-only narrator. | prediction set before the M3 run **Kill:** state-access narrator <= doer self-confidence | <br> | runs/m3-narrator-v2; runs/m3b-narrator | M3b: within difficulty, self 0.83 > state probe 0.73 > narrator 0.68; stacking adds nothing |  |
| H-044 | E | proposed<br>*open (not yet tested)* | Latent communication beats verbal reports only for graded content, not for discrete facts. | prediction set before the M4 run **Kill:** no content type where latent > verbal | <br> | runs/m4-graded; runs/m4-graded-v2-check | Untestable at this scale: receivers lack graded resolution even with the full record (M4 v2 pre-check: r(q>=0.6) -0.69 / 0.55 / -0.05). M4 parked. |  |
| H-045 | B | confirmed_heldout<br>*held-out confirmation* | Stored fact differences are form-independent across formats within English but language-specific (German) before retrieval | Held-out entities, norm-matched: JSON/story >= 0.8 of prose level (K1); German < 0.6 with cos <= min(json,story,list)-0.15 (K2), in >= 2 of 3 models **Kill:** K2 fails in >= 2 of 3 models | qwen1.5b, smollm1.7b, olmo1b<br>split confirm / split explore | runs/m1b-stored-nm; runs/m1b-stored-nm-confirm | criterion met 2/3 (Qwen K2 miss); BUT language reading not supported: English value-first paraphrase as misaligned as German (cos 0.36-0.43). Narrowed: stored span difference shared only across forms with the same value word in the same clause position |  |
| H-046 | A | confirmed_heldout<br>*held-out confirmation* | Within a model, the late (f 0.75) rule-identity code from invented-operator twins switches the same contrast stated in plain language | Held-out (a,b), f 0.75 alpha 2 fixed: nl code E >= 0.3 and >= max(other, rand)+0.2 for >= 2 of maxmin/opswap/pk5 in >= 2 of 3 models **Kill:** Criterion not met | <br> | runs/p2-code-generalise; runs/p2-code-generalise-confirm; runs/p2-code-generalise-models | held-out items: confirmed (2/3). Held-out MODELS: NOT confirmed (1/4: Qwen-3B). opswap passes in 4/4 new models (7/7 overall); maxmin untestable in small models (not followed); pk5 fails in all |  |
| H-047 | A | confirmed_heldout<br>*held-out confirmation* | The late larger/smaller code from invented-operator number twins switches everyday comparison questions (size, weight, speed, height, duration) | 18 new object pairs, 2-shot, f0.75 a2: code >= 0.3 and >= max(other, rand)+0.2 (>=10 items) in >= 2 of 3 models **Kill:** fewer than 2 models pass | qwen1.5b, smollm1.7b, olmo1b<br>3 rules; max_pairs_per_rule=14 | runs/p2-code-obj2; runs/p2-code-objheld | criterion met (Qwen, SmolLM) BUT post hoc order split: SmolLM effect mostly when the larger item is mentioned second (0.39 vs 1.51); order-independent only in Qwen |  |
| H-048 | A | supported<br>*investigative support* | A one-dimension-per-position rule-code direction at the query positions is necessary for an in-context invented rule: swapping only that component to its flipped-rule value over the late layer band removes most of the rule. | band code-direction interchange median E <= 0.6 on in-format items in >=2/3 models, >=2/4 rules; random >= 0.9; other-rule clearly higher **Kill:** band code E >= 0.85 (median) in >=2/3 models | qwen1.5b, smollm1.7b, olmo1b<br>3 rules; max_pairs_per_rule=8 / 4 rules; max_pairs_per_rule=14 | runs/p2-code-necessity; runs/p2-code-necessity-matched | Survives size-matched noise (A-nec2 v2: noise 0.75-1.24 in-format vs code -0.15-0.18). Caveat: in-format the code holds 84-91% of the difference. |  |
| H-049 | A | alive<br>*open* | Swapping only the in-notation rule-code direction over the late band at a plain-language prompt's differing positions removes most of the plain-language contrast, specifically (code <= 0.6, other >= code+0.3, random >= 0.9). | held-out (a,b): >=2/3 models pass (>=2 of maxmin/opswap/pk5 with n>=5); held-out models: >=2/3 of eligible models (>=2 eligible) **Kill:** nl band code median >= 0.85 in most eligible models in either test | qwen1.5b, smollm1.7b, olmo1b / qwen3b, qwen0.5b, smollm360m, pythia1.4b<br>3 rules; max_pairs_per_rule=14 / 3 rules; max_pairs_per_rule=8 | runs/p2-code-necessity-confirm; runs/p2-code-necessity-matched; runs/p2-code-necessity-models | Not confirmed on held-out models (2/4). Plain-language effect is not size damage (noise 0.87-1.04 vs code 0.20-0.59); beyond a same-overlap direction only in Qwen (and OLMo maxmin). |  |
| H-050 | A | dropped<br>*dropped* | Argument-swap rules (2a+b/a+2b, a*a+b/a+b*b, 10a+b/10b+a, ab+a/ab+b) share a code component that swaps a and b in OTHER swap rules' formulas (computational transfer within a model). | f0.75 a2: >= half of eligible swap->swap cells E >= 0.4, non-swap mean <= 0.15, random <= 0.1, in >= 2/3 models **Kill:** median swap-source E <= 0.15 in >= 2/3 models | qwen1.5b, smollm1.7b, olmo1b<br>max_pairs_per_rule=14 | runs/p2-code-roleswap | Not supported: R1 not met (Qwen 5/9 cells but non-swap 0.22; SmolLM 2/9); kill not met at the primary alpha 2 (met at alpha 1); OLMo not evaluable. One reciprocal pair (ordswap<->sqswap, 0.79/0.40 Qwen, 0.89/0.93 SmolLM; cos 0.27-0.38 in all 3), possibly a sh… |  |
| H-051 | A | confirmed_heldout<br>*held-out confirmation* | A rule code carries the rule's textual edit more than its computation: codes from rules whose flipped text changes the same way (operator moves vs variables swap) switch each other more than codes of the same computation edited differently. | test twins, qwen1.5b {ordswap,tens}, qwen3b {ordvar,tens}, f0.75 a1: same-edit minus other-edit source E > 0 in >= 6/8 comparisons, mean >= 0.2 **Kill:** mean difference <= 0 | qwen1.5b, qwen3b / qwen1.5b, smollm1.7b, qwen3b<br>max_pairs_per_rule=20 | runs/p2-code-edit; runs/p2-code-edit-test | Test split, one look: same-edit minus other-edit source E > 0 in 8/8 comparisons, mean 0.46 (qwen1.5b, qwen3b). Same models (Qwen family only); not replicated. Qwen-3B ordvar own code weak on test (0.23); without it 6/6, mean 0.55. |  |
| H-052 | A | dropped<br>*dropped* | An in-context invented rule is read from the rule tokens into the query positions by attention in a narrow band (one eighth of depth) at a similar relative depth across model families, then processed by the query positions' MLPs in the following layers. | K1: one eighth b* with KV@rule E<=0.3, all others >=0.7, for >=2/3 rules in >=2/3 models (b* in 37.5-75% depth); K2 attn@query at b* <=0.3; K3 MLP@query after b* <=0.3 and >=0.7 before; noise at b* >=0.7 **Kill:** in >=2/3 models, >=2/3 rules have no single eighth below 0.7 | qwen1.5b, smollm1.7b, olmo1b<br>4 rules; max_pairs_per_rule=12 | runs/p2-kv-locus | Correction: status 'dropped', not 'refuted'. The kill was not met; the strict K1 failed because the kv_rule target was not a clean measure of the query read-in (design flaw), so the data neither support nor refute it. Superseded by H-053. |  |
| H-053 | A | refuted<br>*refuted* | The in-context rule is read into the query positions by attention within a window of two adjacent eighths of depth located between 37.5% and 87.5%, across model families. | per rule: min attn@query E in window <=0.5, all outside >=0.6, window in b3-b6, size-matched noise in window >=0.7; >=2/3 rules per model; test split: all 3 main models pass; held-out models: >=2/3 of eligible pass **Kill:** in >= half of eligible models, most rules have no eighth with attn@query <= 0.5 | qwen1.5b, smollm1.7b, olmo1b / qwen3b, qwen0.5b, smollm360m<br>4 rules; max_pairs_per_rule=12 | runs/p2-kv-locus-models; runs/p2-kv-locus-test | Test split 3/3 models (9/10 rules); held-out models 1/2 eligible (Qwen-0.5B pass, Qwen-3B 0/3: read-in spread over b4-b6, each eighth partial). General form refuted by Qwen-3B; holds in 4/5 eligible models (1-2B, 3 families). | H-052 |
| H-054 | D | alive<br>*open* | When two conflicting in-context rule statements precede a question, the later one wins, and the final-layer internal rule coordinate at the question tracks the answer. | XY_plain median E <= 0.35 and YX_plain >= 0.65, and corr(final-layer coordinate, E) >= 0.6; test split: all 3 main models; held-out models: >= 3/4 of those with >= 8 usable items **Kill:** in either test, a majority of eligible models show primacy (XY_plain >= 0.65 and YX_plain <= 0.35) | qwen1.5b, smollm1.7b, olmo1b / qwen3b, qwen0.5b, smollm360m, pythia1.4b<br>2 rules; n_items=16 | runs/p2-dyn-conflict-models; runs/p2-dyn-conflict-test | Not confirmed: test split 3/3; held-out models 2/4 (needed 3/4). Recency holds in 7/7 models; internal tracking fails in Pythia-1.4B (r 0.23) and SmolLM-360M (0.22). Kill not met. |  |
| H-055 | D | refuted<br>*refuted* | Within a model family, larger models discount a conflicting rule attributed to hearsay ('Rumour has it', 'Someone claimed') more than smaller ones do. | new rules (firstsecond, plusminus), new wordings; >= 4 of 5 within-family size pairs ordered and qwen3b - qwen0.5b discount >= 0.15 **Kill:** <= 2 of the pairs ordered | qwen0.5b, qwen1.5b, qwen3b, smollm360m, smollm1.7b, pythia410m, pythia1.4b<br>2 rules; n_items=20 | runs/p2-dyn-hearsay | Not confirmed: 3/4 eligible size pairs ordered (all 4 needed), Qwen-3B minus Qwen-0.5B +0.06 (needed 0.15); discounts small (-0.09 to +0.10) except SmolLM-1.7B +0.24. Kill not met; the scale ordering does not hold up, SmolLM-1.7B's habit does. |  |
| H-056 | C | refuted<br>*refuted* | Within one photo domain (Tiny-ImageNet), image-only vision models share less class geometry with language models for convention-defined classes (uniforms, role vehicles, monuments, shops) than for natural kinds. | image-only partial sub-RSA natural minus convention >= 0.10 (16-class groups, size-matched); CLIP advantage larger on convention by >= 0.05; random LM /sub-RSA/ < 0.1 **Kill:** natural minus convention <= 0 | <br> | runs/p2-geo-calib; runs/p2-tin-convention | GC-1 audit: refutation stands after calibration (natural - convention = -0.12 RSA s_cal); local measures (mKNN, I2C) show no group difference, consistent with G5b spread reading. |  |
| H-057 | A | confirmed_heldout<br>*held-out confirmation* | Across model families, an in-context rule's code (late query-position direction) transfers to other wordings of the same computation (max/min, sum/product paraphrases). | same-computation paraphrase code / own code >= 0.5 and exceeds other-computation codes by >= 0.20 in >= 2 of 3 models (Qwen-1.5B, SmolLM-1.7B, OLMo-1B) **Kill:** surface-wording pattern (ratio <= 0.25 or margin < 0.10) in >= 2 of 3 models | qwen1.5b, smollm1.7b, olmo1b / qwen3b, qwen0.5b, smollm360m, pythia1.4b<br>max_pairs_per_rule=16 | runs/p2-code-para; runs/p2-code-para-models; runs/p2-code-para-test | Test split 3/3 (same/own 0.94-1.01, margin +0.65..+0.77); held-out models 4/4 eligible (Qwen-3B, Qwen-0.5B, SmolLM-360M, Pythia-1.4B; Pythia via sum/product only) |  |
| H-058 | A | dropped<br>*dropped* | When a question about one rule's symbol is answered with an adjacent other rule (capture), the queried rule is still represented at the question and can be stated; what fails is selection (binding symbol to rule). | report own-wording share >= 0.6 AND Tonly-direction decoding on the captured question exceeds the text-presence floor by >= 0.15 (layers >= 50%), in >= 3 of 4 eligible model x rule cells **Kill:** the Tonly-direction gap < 0.15 in most eligible cells (rule displaced, not unselected) | qwen1.5b, smollm1.7b, olmo1b, maxmin/opswap, opswap/maxmin<br>n_items=16 | runs/p2-dyn-select | Correction of the status set a minute earlier: not refuted, since the pre-registered kill (O1 gap < 0.15 in most cells) was not reached. Dropped because O1 cannot separate the explanations (floor at ceiling) and R1 fails in 3/4 cells; reformulated as a locali… |  |
| H-059 | D | alive<br>*open* | Symbol capture (a question answered with the adjacent other rule) arises where the question reads in its rule through attention, in one mid-to-late band: patching that band's attention outputs from a T-only context restores T. | one attention band in 37.5-75% depth raises T share by >= 0.40 over captured (controls < 0.15) and gives >= 50% of the all-layer gain, in Qwen-1.5B and SmolLM-1.7B (application) **Kill:** no single attention band reaches 0.40 in either model | qwen1.5b, smollm1.7b<br>n_items=16 | runs/p2-dyn-locus-b | Dyn-4b: Qwen-1.5B S1+S3 met (attn b4 0.53/all 0.70, controls<=0.02) but MLP b6 equally restores (0.54); SmolLM fails the applicability gate -> criterion (both models) not met; one-model evidence |  |
| H-060 | A | confirmed_heldout<br>*held-out confirmation* | Where a model follows max/min worded through the opposite concept ('whichever is not smaller'), its rule code points the way of the computation (max), not of the concept word. | on held-out items and models that follow a negated wording (>= 50% of pairs pass): median ratio of negated-code E to own E on positive max/min targets >= 0.5 and mean cosine > +0.3, in >= 2/3 eligible models; kill: rati… **Kill:** ratio <= 0 or cosine < 0 in >= 2/3 eligible models | qwen1.5b, smollm1.7b, qwen3b, qwen0.5b, smollm360m<br>max_pairs_per_rule=16 | runs/p2-code-neg-test | Test split: N1 in 3/3 eligible (Qwen-1.5B 0.76/+0.45, Qwen-3B 0.66/+0.42, SmolLM-1.7B 0.80/+0.40); Qwen-0.5B and SmolLM-360M do not follow negated wordings |  |
| H-061 | D | refuted<br>*refuted* | Symbol capture is an adjacency effect: a question about symbol T is captured by the rule stated right before it; it disappears when T's rule is adjacent and falls with inserted neutral sentences. | in >= 75% of capture cells (eligible model x rule pair, test split, 7 models, 4 rule pairs incl. a held-out pair): capture with T adjacent <= baseline + 0.1 AND capture after 2 neutral sentences < adjacent capture - 0.1… **Kill:** capture persists with T adjacent in >= 50% of capture cells | <br> | runs/p2-dyn-distance | Dyn-5: kill met (C1 failed in 3/6 capture cells); strong adjacency pattern only in Qwen-1.5B maxmin; elsewhere small, model/pair-specific, SmolLM-1.7B rises with distance |  |
| H-062 | B | alive<br>*open* | Retrieved content at the answer position is free of the input's language (facts, question); the output language is a separate component of that state. | P1: at the layer of max same-language content transfer, cross-fact-language and cross-question-language transfer >= 0.8x same; P2 (exploratory): some layer moves content without moving output language (shift <= 0.2) **Kill:** cross-language transfer < 0.5x same-language at every layer where same >= 0.5 | <br> | runs/p2-lang-stages | LS-1: P1 met 4/4 at l* (near ceiling; fact-language 0.83-0.98x at first good layer), question language irrelevant; P2 0/4: output language moves with content and earlier; foreign-frame donors move content earlier (4/4, unexplained) |  |
| H-063 | C | confirmed_heldout<br>*held-out confirmation* | Image-only vision encoders bind spatial role to the object: an object's own patch features carry whether it is the top or the bottom one, beyond its absolute height. | gap scenes, unseen objects: height-binned AUROC >= 0.75 and >= max(vit-rand, box-coords) + 0.15, for DINOv2-small and supervised ViT **Kill:** both trained encoders <= max floor + 0.05 in gap scenes | <br> | runs/p2-vision-roles | VR-1a confirm (one look): gap-scene height-binned AUROC DINOv2 0.92, ViT-sup 0.90 vs floors coords 0.60, vit-rand 0.52; CLIP 0.89 |  |
| H-064 | A | supported<br>*investigative support* | Selecting which in-context rule applies and computing its result are carried by different bands, selection first: the selection band restores the rule with the recipient's own operands, later bands carry the operand-specific result. | P1: best attention band (question positions) raises own-operand T share >= 0.3 with donor-result share <= 0.15; P3: first post-operand band moving the donor's result (>= 0.5) is deeper; in >= 2 of 3 eligible Qwen models **Kill:** P1 fails in >= 2 eligible models | qwen3b<br>n_items=16 | runs/p2-select-compute | SC-1: Qwen-0.5B and -1.5B (2/2 eligible): attn b4 restores rule with own operands (R +0.53/+0.39, D 0.01); MLP b6 carries donor result (D 0.35/0.51); result first appears at b5-b6 in the plain reference. Qwen-3B not captured (ineligible). |  |
| H-065 | B | confirmed_heldout<br>*held-out confirmation* | The last retrieval step writes the value as worded in the recipient's own facts (language-specific copy); a foreign-output-language donor escapes being overwritten by it. | held-out contents, at the LS-1 early layer: frame-donor advantage over same-language donor with mixed recipients (facts in the donor frame's language) <= 0.5x the advantage with matched recipients, in >= 3 eligible mode… **Kill:** mixed advantage >= 0.8x matched in >= 3 eligible models | <br> | runs/p2-lang-stages2 | LS-2 (held-out contents): frame advantage +0.29..+0.73 with matched recipients reverses to -0.15..-0.53 with mixed recipients; 3/3 eligible (Qwen-1.5B fails gate by copying German 52%) |  |
| H-066 | C | dropped<br>*dropped* | Language models use the spatial role that image-only vision encoders bind to an object: mapped into the object's token, it decides which object the LM names as 'on top', at matched absolute height. | explore then confirm (one look): image-only accuracy (mean dinov2s, vit-sup; mean over 4 LMs) >= 0.65 and >= max(vit-rand, coords, randdir) + 0.10; >= floor + 0.05 in >= 3/4 LMs; P0 oracle >= 0.80 in >= 3/4 **Kill:** image-only <= max floor + 0.03 (mean over LMs) | <br> | runs/p2-vision-roles-lm | VR-1b explore: P0 (LM oracle >= 0.80) met in 1/4 LMs (Qwen-1.5B 0.83; others 0.46-0.67) -> uninterpretable; diagnosis: insufficient sensitivity on the LM readout. Qwen-1.5B exploratory: image-only 0.62-0.67 vs floors 0.51-0.56. |  |
| H-067 | A | alive<br>*open* | Selecting an in-context rule and computing its result happen at different depths, selection first, across model families (no capture needed). | >= 75% of eligible model x rule cells have a band moving only the rule (other-wording answer on own numbers >= 0.3) shallower than the band moving the donor's result (>= 0.5); eligible cells from >= 3 families **Kill:** no rule-only band in >= 50% of eligible cells | qwen1.5b, smollm1.7b, olmo1b, pythia1.4b, qwen3b, smollm360m, qwen0.5b<br>2 rules; n_items=12 | runs/p2-select-compute2 | SC-2: ordered 5/8 eligible cells under the written criterion (62%; Qwen 4/5, OLMo 1/1, SmolLM-1.7B 0/2) -> not supported as stated; scorer's lenient reading 6/8 (75%) flagged as a pre-reg/scorer discrepancy. Kill not met (1/8). SmolLM opswap: attention b5 car… |  |
| H-068 | A | alive<br>*open* | The b4 attention (selection) and b6 MLP (computation) bands found sufficient in SC-1 are also necessary in uncaptured runs: mean-ablating them at post positions removes the rule's answer beyond norm-matched noise. | P1 attn b4 drop>=0.25 & >=0.15 beyond noise in >=3/4 eligible primary (Qwen-0.5B/1.5B) cells; P2 same for MLP b6; P3 b4 drop > b0-b2 **Kill:** no single band drops R >=0.15 beyond noise in any eligible primary cell | qwen0.5b, qwen1.5b<br>2 rules; n_items=8 | runs/p2-select-necessity | SC-3 (amended design, investigative): MLP b6 necessary 3/3 eligible Qwen cells (drop 0.75-0.89, noise-excess same); attention b4 necessary 2/3 (P1 not met; Qwen-1.5B opswap read-in redundant across bands: no single band >0.24, all-attn 0.80). Kill not met. |  |
| H-069 | A | refuted<br>*refuted* | Asymmetric containment of rule codes: concept-worded max/min codes switch procedurally worded max/min rules (ratio 0.98-2.7), but the procedural rules' own codes barely switch the concept-worded rule (0.03-0.20). | Projecting the maxmin direction out of the procedural code leaves its own-target effect; maxmin->procedural stays >= 0.8 with dose-matched controls. **Kill:** Asymmetry disappears when the target's behavioural margin is matched (rival a) or when codes are not norm-matched (rival b). | qwen1.5b, qwen3b / qwen1.5b, qwen3b, smollm1.7b, olmo1b<br>max_pairs_per_rule=24 | runs/p2-code-fact; runs/p2-code-fact-b; runs/p2-code-fact-h069 | Separating test: containment (perp >= 0.5) in 1/3 cells (Qwen-3B mm_procf). In both mm_cond cells the procedural code acts mainly along the shared maxmin direction, and the asymmetry is target sensitivity (steep maxmin dose-response), not private components. |  |
| H-070 | A | confirmed_heldout<br>*held-out confirmation* | A rule code that switches 'the first of a and b' to 'the second of a and b' acts by operand position when added to max/min rules: it moves max->min where a>b and away from min where a<b. | On test pairs, E(firstsec code -> maxmin / a>b) - E(... / a<b) >= 0.5 in >= 3 of 4 models (Qwen-1.5B, Qwen-3B, SmolLM-1.7B, OLMo-1B), with both maxmin and firstsec passing the competence gate. **Kill:** The difference is < 0.2 in >= 2 of 4 eligible models, or E >= 0.5 on both order splits in >= 2 models (output-space account). | qwen1.5b, qwen3b, smollm1.7b, olmo1b<br>max_pairs_per_rule=24 | runs/p2-code-fact-test | Test split, one look: difference 0.74 / 0.84 / 0.71 in Qwen-1.5B, Qwen-3B, SmolLM-1.7B (3/3 eligible; OLMo ineligible, 3 pairs). Not independently replicated. |  |
| H-071 | A | confirmed_heldout<br>*held-out confirmation* | In competent models, the max/min rule code acts as a size criterion over the candidates present: it transfers to two-digit numbers and to animals ordered by world knowledge (and back), is inert on tied candidates and inside first/second rules, while the first… | RF-2 val pattern holds on held-out test items **Kill:** size code moves tied candidates (/E/>=0.3) in >=2 models, or animal<->number size transfer ratio <0.2 in >=2 models | qwen1.5b, qwen3b, smollm1.7b, olmo1b<br>max_pairs_per_rule=24 | runs/p2-rf2; runs/p2-rf2-test | 2026-12-15 retrofit (FINDINGS 'Correction ... artefact of averaging over operand order'): clause 'inert inside first/second rules' holds only for named candidates with stated quantities (nm_first); on digit first/second rules the size code pushes toward the l… |  |
| H-072 | F | alive<br>*open* | Model-specific residuals of subject-token states (beyond what other models predict) are reliable across contexts and relevant to the model's own idiosyncratic behaviour. | Own residual predicts own idiosyncratic recall (R2>=0.02, beyond other residuals and embedding floor) in >=3/4 models; residual reliability >=0.3. **Kill:** Own residual no better than other models' residuals or the layer-0 floor. | <br> | runs/p2-decomp | DP-1 partial: specific (other residuals ~0, emb floor ~0, CIs exclude 0 in 3/4 at 0.5) but tiny (R2 0.006-0.020); reliability 0.09-0.25 < 0.3 (rand-init floor -0.01). Not scaled. |  |
| H-073 | A | supported<br>*investigative support* | In competent models the size-criterion and position-criterion rule codes are separately necessary (double dissociation under ablation), and the size code acts on a neutral selection rule (the position criterion overrides it when both are present). | CC-1 T3 double dissociation in >=2/3 models; T4 size code shifts larger-vs-smaller under a neutral rule in >=2/3. **Kill:** Ablations hurt all rules alike and all source curves are rescaled copies (CC-1 kill). | qwen1.5b, qwen3b, smollm1.7b<br>max_pairs_per_rule=20 | runs/p2-cc1; runs/p2-cc1-test | 2026-12-15 retrofit: parenthetical 'position criterion overrides it when both are present' not supported on digits (symmetric order-signed effects, 3/3); holds only for names-with-coins targets. The double-dissociation part is unaffected. | H-074 |
| H-074 | A | alive<br>*open* | Held-out confirmation of H-073: double dissociation under rank-3 ablation (C1/C2) and the size code shifting a neutral rule (C3). | C1-C3 each in >=2/3 models (see FINDINGS pre-registration). **Kill:** Neither half in >=2 models, or neutral size shift <= random in >=2. | qwen1.5b, qwen3b, smollm1.7b<br>max_pairs_per_rule=20 | runs/p2-cc1-test | Partial on test (one look): C3 neutral-rule effect confirmed 3/3; C1/C2 readable only in Qwen-1.5B (met there) because the own-code reach gate excluded mm2 in Qwen-3B/SmolLM. Post-hoc: dissociation pattern visible in all 3 via the ablated code. |  |
| H-075 | A | refuted<br>*refuted* | The size and position rule codes converge on a shared low-rank (rank 1-3) late final-position selection stage that mediates both. | S: late ablation removes >=50% of own-code effect on every competent size and position target, plus pool1 dose moves all; in >=2/3 models with the same depth x basis **Kill:** Neither S in >=2 models -> not supported | qwen1.5b, qwen3b, smollm1.7b<br>max_pairs_per_rule=16 | runs/p2-ss1 | SS-1 val: 0/3 models S, 0/3 P. Size code effect is not mediated by any rank-1-3 late final-position direction (<=0.13 removed); position partly (<=0.47, some damage). |  |
| H-076 | A | alive<br>*open* | By depth 0.85 each rule code effect is carried in the final-position state as an item-specific change partly aligned with the answer token unembedding, not a shared low-rank selection direction. | P1 F>=0.8,O<=0.15 at 0.85/0.95; P3 pu2 removal>=0.25 at 0.95 rising from 0.8; P2 pdx<=0.15; in >=2/3 models **Kill:** O>=0.5 at 0.85 in >=2 models, or pu2 removal <= random+0.05 in >=2 models | qwen1.5b, qwen3b, smollm1.7b<br>max_pairs_per_rule=16 | runs/p2-ss2 | SS-2 val partial: final-position locus 1/3 strict (Qwen-3B redundant), answer-identity at 0.95 on size targets 3/3 (0.22-0.68) but P3 strict 1/3; cross-criterion mediation ~0 in 3/3; family-consistent direction at 0.8. |  |
| H-077 | A | alive<br>*open* | After depth 0.75 the size codes are never mediated by the position code late direction, and by 0.95 are carried at the final position partly as the specific answer token output direction (not at 0.8). | C1 pdx<=0.15 all targets/depths; C2 size pu2 removal at 0.95>=0.2, random<=0.05; C3 ucos rises 0.8->0.95, pu2 at 0.8<=0.1; C4 F at 0.95>=0.8; each in >=2/3 models (test split) **Kill:** pdx>=0.3 on a size target in >=2 models, or pu2 at 0.95<0.1 on both size targets in >=2 models | qwen1.5b, qwen3b, smollm1.7b<br>max_pairs_per_rule=16 | runs/p2-ss2-test | Test (one look): C2-C4 confirmed 3/3 (answer-identity transition 0.8->0.95, final-position locus); C1 not met 1/3: mm2 at depth 0.8 cross-removal 0.17/0.22 (reproducible from val). No kill. |  |
| H-078 | ? | supported<br>*investigative support* | The size code acts on candidates that are themselves magnitudes (digits, animals) but not on stated attributes of non-magnitude candidates (e.g. coin counts of named people); a computed criterion would act on both. | Tested inside RQ1: S1/S2 size codes on nm_more (stated coins) and independent T_stated vs mm2/an_big/T_num2/T_known; order-signed estimand. **Kill:** Kill: S1 size code moves competent stated-quantity size rules by >= 0.5 x its effect on mm2 (order-signed), in >= 2/3 models. | <br> | runs/p2-rq1; runs/p2-rq1-falcon-indep; runs/p2-rq1-falcon-test | Falcon3-3B: R 0.23 (lab) and 0.18 (independent stimuli). One model. Rank-3 subspace interchange flips nm_more 0.50 / 0.24, so it holds for the code direction. |  |
| H-079 | ? | proposed<br>*open (not yet tested)* | Dose equivalence between rule-code sources does not imply a shared variable: example-only and concept codes move outputs as doses but do not flip decisions under interchange, while the stated code does. | On test split: ex_fs dose/S1 >= 0.5 while ex_fs x1 <= 0.5*S1 x1 on >= 2/3 position reach targets in >= 2/3 readable dev models. **Kill:** Killed if ex_fs x1 >= 0.7*S1 x1 on >= 2/3 reach targets in >= 2/3 readable models. | <br> | runs/p2-rq1-test | RQ1 test: not supported (1/2 readable models; Qwen-1.5B fails the dose-parity clause by 0.01). Interchange clause holds on all targets in both. Not killed. |  |
| H-080 | O | proposed<br>*open (not yet tested)* | In model organisms trained on disjoint data from the same world, a criterion (size) code transfers across models via a learned linear map as well as between same-data models: a shared world, not shared data, suffices. | rho_disjoint >= 0.8*rho_same and rho_disjoint >= rho_floor+0.3 (size code, position 4, alpha*). **Kill:** Killed if rho_disjoint < 0.5*rho_same. | <br> | runs/p2-org1; runs/p2-org2 | ORG-2: size code (primary) unreadable: mean code is order-averaged (order-dependent selection tag). Secondary position code: rho_same 0.84 = rho_disjoint 0.84 >> floor 0.03 (supported by the pre-registered rule). ORG-1: no verdict (competence). |  |
| H-081 | ? | confirmed_heldout<br>*held-out families (Falcon3-3B, Gemma-2-2B) + independently written stimuli; same code* | The stated size (max/min) rule code is not reducible to an injected size concept: a code built from a size adjective before a neutral rule does not reproduce its dose effect or its interchange flip on a new max/min task (RQ1 size = NOT_K). | Pre-registered in FINDINGS 2026-12-15 RQ1 + RQ1 confirmation: NOT_K in >= 2/3 dev models and >= 1 held-out family (registry entry added after the result). **Kill:** size = K (S3/S1 >= 0.7) under the confirmation rule. | <br> | runs/p2-rq1; runs/p2-rq1-falcon-indep; runs/p2-rq1-falcon-test; runs/p2-rq1-gemma-test; runs/p2-rq1-indep; runs/p2-rq1-llama-indep; runs/p2… | Llama-3.2-3B indep test: NOT_K (S3/S1 0.09, reach 0.36); lab test unreadable -> not confirmed in Llama, consistent on one set |  |
| H-082 | O | alive<br>*open* | In model organisms trained on disjoint halves of the same world, the first/second (position) code transfers between models through a linear map fit without the position contrast as well as between same-data models, and not from random-init models. | Secondary criterion pre-registered in ORG-1/ORG-2 (H-080 rule applied to the position code): rho_disjoint >= 0.8*rho_same and >= rho_floor + 0.3. **Kill:** rho_disjoint < 0.5*rho_same. | <br> | runs/p2-org2; runs/p2-org4-w1; runs/p2-org4-w2; runs/p2-org4-w3; runs/p2-org5 | ORG-5: pos/proj unreadable 4/4 (code acts through recipient's top-3 PCs); pos/full specific 0/4 vs 20-net floor p90. Only sign consistency distinguishes trained donors (88-100% vs 54-62%). Not supported. |  |
| H-083 | O | alive<br>*open* | In model organisms trained on disjoint halves of the same world, the per-operand-order size (max/min) code transfers across models via a linear map fit without the size contrast as well as between same-data models, and not from random-init models. | rho_disjoint >= 0.8*rho_same and >= rho_floor + 0.3 (p2-4, alpha*, per-order codes); method check M3-a prime must pass. **Kill:** rho_disjoint < 0.5*rho_same. | <br> | runs/p2-org3; runs/p2-org4-w1-size; runs/p2-org4-w2-size; runs/p2-org4-w3-size; runs/p2-org5 | ORG-5: size/full specific 0/4, null 1/4 vs 20-net floor (mean 0.15-0.28); one-net floors in ORG-3/4 underestimated the floor. Downgraded from supported. |  |
| H-084 | P | supported<br>*investigative support* | A single random-init seed is not a valid floor for map-based code transfer when the recipient's target subspace is low-dimensional: across random donors the floor ranges ~0-1 with arbitrary sign. | 20 random nets: /cos/>=0.5, sign fraction 0.25-0.75, wide rho spread **Kill:** sign consistent (>=0.9) or /cos/<0.3 | qwen1.5b, smollm1.7b, olmo1b, rand0:qwen1.5b, rand1:qwen1.5b, rand2:qwen1.5b, rand0:smollm1.7b, rand1:smollm1.7b, rand0:olmo1b<br>3 rules; max_pairs_per_rule=12; split val | runs/p2-late-patch-xf-randdonor; runs/p2-org2; runs/p2-org5 | Extends to LLMs: H-038 cross-family transfer reached at 0.62x by random-init donors (val). | H-037, H-038 |
| H-085 | P | alive<br>*open* | A random-init donor reproduces a mapped cross-model transfer to the extent that the donor-side contrast is present in token identity at the patched positions; contrasts that exist only through processed context are donor-specific. | On a new design with token-differing vs token-identical patched positions for the same contrast, random/trained >= 0.5 for token-differing and <= 0.2 for token-identical, with layer chosen on val and read on test. **Kill:** token-identical positions give random/trained >= 0.5, or token-differing give <= 0.2 | qwen1.5b, smollm1.7b, qwen0.5b, qwen3b, olmo1b, rand2:qwen1.5b, rand3:qwen1.5b, rand2:smollm1.7b, rand2:olmo1b<br>8 rules; max_pairs_per_rule=20; n_random=1; split test / 8 rules; max_pairs_per_rule=20; n_random=1; split val | runs/p2-h085-test; runs/p2-h085-val | Pre-registered test untestable: trained restw median 0.021 <= 0.05 precondition. diffw ratio 0.47, both 0.17 (likely damage asymmetry). FINDINGS 2026-12-16. | H-031 |
| H-086 | T | replicated<br>*replicated across 7 independent training runs (PolyPythia); same code, family, task* | Over training (Pythia 160M/410M, greater-than task), token identity of a number is linearly readable at initialisation, a linear magnitude code generalising to unseen values and contexts forms before the behaviour that uses it, and once behaviour exists a ran… | P1-P5 of E3 pre-registration (FINDINGS 2026-12-16) **Kill:** identity M1<0.5 or magnitude M2>=0.5 at step 0 | <br> | runs/p2-e3; runs/p2-e3-drift | E3b: R1/R2 met in 6/6 independent PolyPythia runs (160M s1-4, 410M s1-2) + original seed. Replication across training runs; same code, family, task. |  |
| H-087 | T | supported<br>*investigative support* | A learned format is first computed by the transformer blocks and only later written into the input embedding (magnitude code mid-layer at step 512, embedding later). | in another family/variable, mid-layer format precedes embedding format by >= 1 checkpoint **Kill:** embedding format reaches half-final at or before mid-layer format | <br> | runs/p2-e3 | Embedding format lags mid-layer format at step 512 in 6/6 E3b runs (observation, not pre-registered). |  |
| H-088 | T | supported<br>*investigative support* | When a model starts using a learned format for a behaviour, the format is reorganised (early readout transfers poorly to later states), after which it stabilises; the reorganisation coincides with behavioural onset. | With checkpoints every 100-250 steps between 512 and 2000, the drop in cross-checkpoint readout transfer is concentrated within +-1 checkpoint of the steepest rise in behaviour, in both Pythia sizes **Kill:** readout transfer drop is spread evenly or precedes/follows behavioural onset by > 2 checkpoints | <br> | runs/p2-e3-drift | E3b R3 met 6/6 (margins 0.07-0.14); criterion fixed after seeing the original seed. Finer checkpoints unavailable in Pythia between 512 and 2000. |  |
| H-089 | T | alive<br>*open* | Independently trained seeds of one architecture reach the same greater-than behaviour with different read-out depths for the year variable (mid-depth dependence 0.29-0.94); deeper read-out goes with more identity detail retained late. | Across >=8 PolyPythia seeds, Spearman rho(mid-depth full-patch dependence, depth-0.75 identity M1) > 0.5, and read-out depth uncorrelated with M4 (/rho/<0.3) **Kill:** rho <= 0.2 | <br> |  | created |  |
