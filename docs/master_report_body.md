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
