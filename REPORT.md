# Cross-Model Representation Lab — Report

*Top section "New on 15 December" added 2026-12-15 ~03:22 UTC, updated 05:22 UTC (COM-2b) and 05:47 UTC (H-071 result), 05:58 UTC (DP-1), 07:46 UTC (CC-1), 10:43 UTC (SS-1), 11:52 UTC (SS-2), 12:51 UTC (H-077). Rewritten 2026-12-13 01:46 UTC; updated through the day. Top section "New on 14 December" added 2026-12-14 ~04:20 UTC, rewritten ~07:50 UTC, extended ~12:45, ~14:10 and ~15:35 UTC.*
- **Status:** phase 1 is closed. Phase 2 has results in every planned family.
- **Live progress:** the dashboard "Cross-model lab: phase 2 progress" (claude.ai artifact).
- **Details:** FINDINGS.md (dated notebook, never edited), DECISIONS.md, hypotheses.json.

**Labels:**
- **Result:** pre-registered and run once on held-out material.
- **Observation:** exploratory, or on train/val only.
- **Hypothesis:** an explanation not yet tested.

"Confirmed on held-out" means a prediction written in advance held on unseen items with the same models. "Replicated" means it also held in an independent second setting.

---

---


## Paused (17 December 2026)
The project is paused at your request.
- **Latest results:** `docs/intermediate_results_2026-12-17.md`.
- **Main new result:** cross-family agreement of word representations survives PPMI, GloVe and frequency baselines (about 90% remains, and it still grows over training). In the vision comparison, GloVe alone matches vision as well as the LMs do.
- **Not yet run:** E1, E3R, E4 and H-093 fresh are pre-registered and queued (paused).
- **Lost time:** about 12 h, to container restarts and a Mac job that slowed about 14× (probably memory pressure), which I did not catch in time.
- **Mac cleanup:** free space went from 17 GB to 92 GB. Removed: project caches and this project's model downloads. Kept: your gated Gemma and Llama models and two models that aren't this project's. No worker is running.

## Reassessment and first follow-ups (17 December, early morning)

**Reassessment:** `docs/reassessment_r1_2026-12-16.md` (D-058).
- No cross-model *transfer* case survives the full baseline set.
- Proposed split:
  - Line 1, calibration of correspondence evidence (deliverable);
  - Line 2, functional equivalence vs internal organisation.
- Programme rev. 3 is proposed, not applied.

**E2/E2b/E2c/E2d: geometry survives corpus statistics (Result, pre-registered).**
- **Across LMs (H-019):** cross-family similarity of word states, and its rise over training, keeps 0.90 of its size after controlling for word co-occurrence statistics. This holds for PPMI from 32M words, for GloVe from 6B tokens, and with word frequency added. LMs agree with each other at RSA ≈ 0.8 but with GloVe only at ≈ 0.55.
- **Vision vs LMs (Tiny-ImageNet, image-only encoders):** 0.89 survives PPMI and 0.72 survives GloVe. But GloVe *by itself* matches the vision models as well as the LMs do (0.92–0.99 of the LM value). So "LMs converge with vision" needs a static-embedding baseline: a no-network word model is as convergent.

**The contrast this exposes (Observation):**
- Geometric agreement between models survives statistical baselines.
- Causal transfer through maps did not (Chen: PPMI alone gives 0.94 of the transfer).
- Shared structure is visible to similarity measures, but our transfer instruments cannot show that it is *used*.

**Correction:**
- My reassessment wrongly listed H-029 as needing an embedding-only floor. Its surviving part is at token-identical positions, where that floor is zero by construction.
- H-025 is the remaining test: does its transfer survive when the map has never seen the answer words (E1, running)?

---

## R1, continued (16 December, just before midnight): a no-network floor matches Chen's transfer; H-089 audit clean

**Plain summary:**
- A donor with **no neural network at all** reproduces 0.94 of the Chen probe transfer. It is static word vectors built from co-occurrence counts (PPMI-SVD over 18M OpenWebText tokens).
- So on these 16 lexical tasks, probe transfer through a stitch cannot tell a shared learned representation from shared word statistics.
- The H-089 fp32 re-run changes nothing: the bf16 flag is cleared.
- **Next:** the H-093 fresh-items test and the GPT-2 replication (R1-X-1b) are queued on the Mac.

**Numbers (R1-X-1c, exploratory, pre-registered):** AUC ratio to the trained donor.

| donor | AUC ratio |
|---|---|
| trained | 1.00 |
| embedding-only | 0.98 |
| PPMI-SVD | **0.94** (prediction ≥ 0.8 met) |
| random-init | 0.35 |

PPMI trails trained mainly on sentiment (AUC 0.80 vs 0.92). Accuracy at the original probe's threshold is only 0.61: the ranking transfers, the offset does not.

**H-089 audit:**
- Within-size coupling ρ = −0.10 (160M) and 0.09 (410M); the bf16 values were 0.10 and 0.09.
- The read-out-dependence spread is unchanged at 0.32–0.99.

**Housekeeping:** fixed a bug that repeated the D-047 notes on the hypothesis board at every regeneration.

---

## R1, continued (16 December, late night): two external reproductions, the position code, audits

**Plain summary:** both external claims reproduce in their own terms, and both shrink under our floors, in different ways.
- **Chen et al.:** the probe transfer needs trained weights, but almost all of it is carried by the trained model's *embedding layer*, i.e. learned token identity, on a threshold-free metric.
- **Oozeer et al.:** the backdoor "steering transfer" works, but norm-matched noise removes the backdoor 82% as often. What genuinely transfers is the trigger's identity.
- **Position code (XS-2):** apparent rather than shared, mainly because Qwen's read-out responds to arbitrary mapped directions.
- **bf16 audits:** two of three affected results are unchanged; the damage sits in deep layers only.

**Results:**
- **R1-X-2, Oozeer et al. (reproduced; Result).**
  - Trigger rate 1.00, own steering 0.82, transfer 0.976 on their 50-prompt setting (paper: 1.0 / 0.82 / 1.0).
  - Floors on 163 steerable rows (rate of backdoor removed): transfer 0.99; noise 0.82 (ratio 0.82); random-init source 0.88; pure 5× scaling of the clean trigger 0.09; mapped clean trigger 0.10.
  - Class: **apparent** (H-094 refuted as a specificity claim).
  - The mapper does carry *which trigger* was present, which is a real positive.
- **R1-X-1, Chen et al., floors (exploratory).**

  | donor | accuracy ratio | AUC ratio |
  |---|---|---|
  | random-init | 0.14 | 0.35 |
  | trained embedding-only | 0.41 | **0.98** |

  - My within-batch shuffle control leaked topic information (diagnosed). The corrected global shuffle sits at chance.
  - All three of my stage-2 predictions were killed on the pre-registered accuracy metric. The AUC reading is post hoc, so a confirmatory GPT-2 run is next.
- **XS-2 (position code, Result, one look).** XS-2b holds (apparent, 3 of 6 pairs), so the code does not advance.
  - Into OLMo the transfer is specific, and the size code pushes the opposite way.
  - Into Qwen, the shuffled map and the other-rule code move the read-out as much as the transferred code.
- **bf16 audits (D-054).**
  - R4 is identical at three decimals; V-1/H-091 is unchanged.
  - Per-layer error in Pythia-160m: ≤ 1% up to layer 4, 13–14% at layers 9–11.
  - H-089 (deep layers) is being re-run in fp32 on the Mac.

**What this adds up to so far:** in every cross-model setting tested today (XS-1, XS-2, V-1, Chen, Oozeer), "learned" beats "random-init", but "variable-specific beyond token identity or generic perturbation" mostly does not hold. The exceptions are OLMo ↔ SmolLM size, OLMo-recipient position, and trigger identity in Oozeer.

That is the "apparent" pole of the plan's outcome space, so far. It is consistent with the guiding principle's allowance that the evidence may not support a shared learned structure.

## R1 begins (16 December, night): first three R1 measurements and a precision bug

**In one paragraph:** the first R1 test asked whether the size rule is a shared, size-specific variable across three model families. Its answer is "learned, but not size-specific".
- The transferred code beats every floor in 10 of 12 cells, and random-init donors do nothing.
- But a different rule's code, sent through the same map, moves the size read-out too whenever Qwen is involved.
- By the rule fixed beforehand, the size code does **not** advance to R2.

We also found that bf16 badly degrades the small Pythia models. An audit shows the key earlier Pythia result (H-091) is unaffected. Finally, the first external reproduction (Chen et al., NeurIPS 2025) reproduces their stitch exactly but narrowly fails our probe-accuracy criterion. The failure is a pure calibration offset: the transferred probe still ranks examples almost perfectly.

**Results:**
- **XS-1 test (Result, pre-registered, one look).**
  - Cross-family size code, Qwen2.5-1.5B / SmolLM2-1.7B / OLMo-2-1B, 6 ordered pairs.
  - Transferred effect E = 0.22–0.81 (CI lower bounds 0.14–0.75). Random-init donors: E −0.02 to 0.06.
  - Robustly trained-specific in only 1 of 6 pairs (≥ 4 needed). XS-1a, b and c all fail, so H-092 is **refuted**.
  - *Diagnosis (exploratory):* inside Qwen, the opswap code is geometrically orthogonal to the size code (cos 0.02) yet moves the size read-out to 26% of the size code's own effect. When Qwen is the donor, the map itself makes the codes non-specific. OLMo ↔ SmolLM pairs are clean in both directions.
  - That last observation is post hoc (H-093) and needs fresh items.
- **Precision bug (Observation, D-054).** bf16 raises OpenWebText loss of pythia-70m-deduped by 1.85 nats and of pythia-160m by 0.51 nats, against 0.03 for 410m. The fp32 numbers match the literature.
  - *Audit:* V-1 re-run in fp32 gives the same answer: trained donor 0.338, embedding-only donor 0.468 (1.38×), random-init 0.063. **H-091 survives.**
  - The other bf16-exposed Pythia results (E3, R4/H-086, H-089) stay flagged. The R4 fp32 re-run is running on the Mac.
- **R1-X-1: Chen et al. probe transfer (Result: failed reproduction by our criterion).**
  - The stitch reproduces their CE table to within 0.03–0.17 nats.
  - The 70m probe on stitched 160m states reaches 0.868 accuracy, against 0.934 for a probe trained on 160m. The gap is −0.066; we allowed −0.05.
  - *Diagnosis:* ranking is preserved (AUC within 0.02 on all 16 tasks); only the decision offset shifts. The worst case is French language ID, where the stitch was fitted on English text.
  - The floors (random-init, embedding-only and shuffled-map donors) are running now as exploratory (D-055).
- **R1-X-2: Oozeer et al. (queued).**
  - Their mapper checkpoint is not public, so it is retrained with their recipe.
  - The paper itself notes that noise removes the backdoor, so the decisive comparison is the transferred patch against noise and pure-scaling patches of the same size.

**Where this leaves the programme:**
- **Alive:** "learned" over "random" (XS-1, V-1, Chen fidelity).
- **Not supported:** "variable-specific and shared" for the size code.
- **Next:**
  1. the Chen floors;
  2. the Oozeer reproduction;
  3. fresh items for H-093 (OLMo ↔ SmolLM) as a properly pre-registered follow-up;
  4. the PPMI corpus baseline.

## Plan revision 2 (16 December, late evening)
- **Document:** `docs/research_programme_v2_2026-12-16.md`, rev. 2; decision D-051.
- **What changed:**
  - **The object:** learned computational variables, classified as shared, private or only apparently similar. Transfer is now a measuring tool, not the question.
  - **R1:** a fairness protocol across baselines; absolute effects with CIs; thresholds tested for sensitivity.
  - **External claims:** reproduced faithfully before they are audited.
  - **R2 independence:** frozen spec, a separate stimulus author, a model family never used, and independent scoring.
  - **R3:** stricter causal tests.
  - **Publication:** papers only if explicit bars are met.
- **Also today:**
  - **H-091:** steering transfer reproduced by trained embeddings alone.
  - **R4:** H-086's timing is generic.

## Research Direction Review (16 December, evening; read this first)
- **Document:** `docs/research_programme_v2_2026-12-16.md`, decision D-050.
- **Primary programme:** "Calibrated Correspondence". What do models share *after* subtracting what token identity, corpus statistics, untrained architecture and the fitted map supply on their own?
- **Reserve:** format before behaviour (H-086). It is gated by the controls of a NeurIPS 2026 paper (Kim, Raj & Vosoughi) that it has not yet passed.
- **First paper:** untrained and token-identity floors for cross-model transfer, nearly ready.
- **Stopped or archived:** integration and emergence, vision, affect, communication, rule-code band mechanics, and UI features.

## Latest (16 December, ~15:00 UTC): E2, where the tokens differ, "transfer" is just token identity
- I replaced the donor model with nothing but its word-embedding table: no transformer processing at all. Mapped into the recipient, these embeddings transfer the rule contrast **as well as or better than full trained models** (0.74 vs 0.66; another model's embedding table 0.71). Random embeddings give 0.53; whole untrained networks give only 0.31, because random processing scrambles identity.
- **Consequence:** at positions where the two prompts use different words, a cross-model map transfer says nothing about shared processing. The cheapest valid floor is an embedding lookup. Only token-identical positions (and designs with content subtraction, H-025/H-029) can show shared processing, and on new rules trained donors barely transfer there (H-085).
- H-090 is recorded as confirmed on held-out rules (one design). This is the core of the P1 methods paper.

---

## Latest (16 December, afternoon): first direct evidence that organisation is learned on top of available information
**E3 and E3b: Pythia training curves, greater-than task** (H-086 replicated; H-087 and H-088 supported).
- **At initialisation,** the year a prompt mentions ("from 1732 to 17__") can be read perfectly from the untrained network. Its *magnitude*, as a linear direction that works on unseen years and sentences, cannot (R² ≈ 0).
- **By training step 512,** that magnitude code exists, while the greater-than behaviour is still at chance. The behaviour follows at steps 2000–4000.
- **Once the behaviour exists, the model uses the code:** swapping only that one direction between prompts moves 35–58% of the full effect; a random direction moves about 0.
- **The early code is partly reorganised at the moment behaviour appears** (steps 512 → 1000), and stays stable afterwards.
- **The code is computed in the middle layers first** and written into the word-embedding table later.
- **Replication:** all of this held in the original run and in 6 independently trained Pythia runs (2 sizes). Pre-registered, one look.
  - It is replication across training runs, *not* a second model family or a second implementation.
- **Limits:**
  - one task;
  - linear readouts only;
  - coarse checkpoints;
  - a mundane mechanism (the comparison circuit is simply learned later than a general number-order feature) is still possible.

---

## Latest (16 December, midday)
- **H-085 could not be scored as pre-registered (untestable).** On 8 new rules, even trained donors barely move the recipient through token-identical positions (0.02, below the 0.05 floor I fixed in advance).
  - The one exception is the rule that swaps an operator symbol, the same kind as H-031's rules (0.19).
  - **So H-031's transfer of the processed part holds for its own rules, not for rule kinds in general.**
- **Token-differing positions:** untrained donors reach about half of what trained donors do (0.47), with a wide spread across seeds.
- **New confound found:** when donor states *replace* the recipient's, untrained donors' mapped states also damage the recipient.
  - Part of every "trained beats random" gap in replacement designs may be distribution match, not shared content.
  - A distribution-matched control is needed before such gaps count as evidence of sharing.
- **E3 started (container):** information vs format vs use over Pythia training. In the sensitivity check, year identity is fully readable at initialisation, but year *magnitude* is not (R² ≈ 0). After training, magnitude is linear even in the input embedding (0.96).
- **E2 (token-identity donors)** runs next on the Mac.

---

## Reassessment of the programme (16 December, ~09:40 UTC; read this first)
*Full document: `docs/strategic_review_2026-12-16.md`. Decision D-049.*

- **Main conclusion:** *information is cheap; organisation is learned.* Untrained networks reproduce much of our cross-model "transfer", because a fitted map lands any consistent difference on the recipient's few readout directions. So the central question is now about what learning adds:
  - **format:** linear, abstract, invariant;
  - **causal use;**
  - **composition;**
  - and whether *that* is shared, judged without a fitted map.
- **Paper-level lines:**
  - **P1:** untrained-donor floors (methods; nearly ready).
  - **P2:** the criterion variable (needs a map-free identification and a second implementation).
  - **P3:** learned format vs information over training.
- **Dropped or demoted:**
  - nature/convention as an explanation;
  - raw geometric convergence;
  - single-vector cross-model steering without floors;
  - organism map-transfer claims.
- **Your unification view** needs interaction that changes weights. The test is merging and distilling small trained-from-scratch models (E5).
- **Applications:** none established. The audit protocol is a methodological contribution.

---

## Latest (16 December, morning; read this first)
*Full summary for this round: `docs/intermediate_results_2026-12-16.md`.*

**1. The random-network audit is complete (D-047, D-048; table in item 4 of the next section).**
- Downgraded: H-038 and H-024. What crosses there is a word or contrast difference that any network, even an untrained one, can supply.
- Standing: H-025 and H-029 (donor-specific); H-031, H-034 and H-035 (intermediate, with the random floor quoted next to the effect).
- **Method lesson (D-048):** a random floor must use the same selection as the claim. Choose the layer on one split and read it on another. For H-031, picking the best layer on the scored data had made random donors look twice as good as they are.

**2. A pattern, now being tested (H-085, pre-registered).**
- Untrained networks reproduce a transfer where the two prompts differ in their *tokens* at the patched positions.
- They fall short where the tokens are identical and the difference only exists after the model has read the context.
- The test uses 8 new rules, 4 new random seeds, and one look at test. If it holds, every cross-model claim will be stated separately for the two kinds of position.

**3. Llama-3.2-3B (third family for H-081):**
- On our own stimuli the test was unreadable: the rule moved the target by 0.28, below the 0.30 gate.
- On the independent stimuli it agrees with H-081.
- H-081 stays confirmed in two held-out families (Falcon3-3B, Gemma-2-2B).

**4. Mac incident.**
- The H-085 job ran out of memory on your Mac: about 26 GB, with a full disk.
- **Cause:** it kept every fitted map for all 8 rules. It now frees them per rule, with identical results on a check run.
- A second bug made the random controls depend on Python's hash order. They now repeat exactly.
- The worker also failed to find numpy when launched as `.venv/bin/python`. Job commands now use the worker's own interpreter.
- I deleted my own finished 8 GB cache on the Mac.

---

## Latest (15 December, night)

**1. The random-network baseline for organism transfer was misleading.**
*Exploratory; H-084.*
- Item 5 below says a random network's code "does nothing (0.03)". That was luck with one random seed.
- **Why:** at the prediction position, a model's internal state is nearly one-dimensional. A linear map from *any* network, even an untrained one, lands on that one axis, pointing the right or the wrong way at random.
- **Across 20 random networks:** the baseline ranges from 0.00 to 0.99 (mean ≈ 0.48).
- **What still separates trained donors:** their maps point the right way 97–100% of the time (random: 62%). Their transfer (0.84) is about 0.35 above the mean random baseline.
- **Verdict:** **H-082 is downgraded from "supported" to "alive".**
- **Method lesson:** never use one random seed as the baseline for map-based transfer. Phase-1 random baselines also used one seed, but for similarity scores, not maps; re-checking the ones that carry claims is on the list.

**2. ORG-4: three new synthetic worlds, scored against the pre-registration.**

| world | position code (H-082) | size code (H-083) |
|---|---|---|
| 1 | partial (baseline 0.86) | **supported** (0.48 vs 0.17) |
| 2 | partial (baseline 0.65) | partial (0.24; the code is weak in its own models) |
| 3 | **supported** (0.82 vs 0.04) | **supported** (0.51 vs 0.05) |

- **Position:** the prediction "supported in ≥ 2/3 worlds" **failed**. Both misses come only from the one-seed baseline (item 1). So this is a measurement-specificity failure, not evidence against transfer.
- **Size: supported** in 2/3 worlds (I expected 25%). The max/min code learned by one tiny model works in another at about half the strength of that model's own code.
- **Shared data never matter:** a code from a model trained on the other half of the data transfers as well as one from a same-data model, for both codes in every world.
- **Next (ORG-5, pre-registered, queued on the Mac):** the same test with 20-network baselines. A second version removes each recipient's 3 dominant directions, so a transfer can only succeed off the dominant axis.

**3. Gated models.**
- **Gemma-2-2B:** your login works.
  - Our readout skips Gemma-2's cap on output scores. Fixed and unit-tested (D-046); a check against Gemma's own outputs runs first.
  - It passed the screen and confirmed H-081 on both stimulus sets (item 5).
- **Llama-3.2-3B:** access works. On our own stimuli the size rule moves the target too weakly (0.28 vs the 0.30 gate): **unreadable**. On the independently written stimuli the gate passes and the verdict is **NOT_K**, as H-081 predicts (contrast code at 0.09 of the rule code). The primary test was unreadable, so H-081 counts as confirmed in two families, with Llama consistent on one set.

---

**4. The random-network check applied to language models (D-047 audit; validation split, exploratory).**
- Each confirmed claim that moves a state between models through a fitted map was re-run with *untrained* random networks as donors.

| claim | random donors vs trained donors | verdict |
|---|---|---|
| H-038: rule component across families | 0.61 vs 0.99 | **generic**: downgraded to alive; "shared structure" reading withdrawn |
| H-024: one-word rule label transplant | 0.83 vs 1.06; on test with layer chosen on val 0.77 vs 1.03 | **generic**: downgraded; what crosses is the word's identity |
| H-034: object passed at shallow depth | 0.15 vs 0.38 | **intermediate**: stands; trained donors match the model's own state, random ones don't |
| H-035: image-only vision → LM relation kind | 0.64 vs 0.80 (chance 0.5; 6 seeds) | **intermediate**: stands; trained margin +0.15 over the best random seed |
| H-025: latent channel between models | 0.04 vs 0.44 | **donor-specific**: stands |
| H-029: operator stitched between Qwen models | 0.00 vs 0.34 | **donor-specific**: stands |
| H-031: operator part across families (replacement) | 0.05 vs 0.14 (layer chosen on val, read on test) | **intermediate**: restored to confirmed. The first audit said generic because it took the best layer on the scored data; re-read on test, random donors shrank and trained ones held |

- **The pattern is useful in itself:**
  - Edits that push *one direction* at a few positions can be supplied by any network's word differences (generic).
  - Replacing the *whole* internal state, or subtracting a different-content donor sent through the same map, needs a donor that actually computed the thing (specific).
- From now on, every map experiment includes random-network donors.
- **H-035 (vision → language), 6 random-ViT seeds:** random 0.64 vs trained 0.80 (chance 0.5), so the ratio is 0.46 → **intermediate**. The trained margin, +0.15 over the best random seed, holds in both LMs, and the floor hardly varies across seeds. H-035 stands; quote the margin over the floor.
- Not at risk, by reasoning: H-020 and H-023 claim weak or no transfer, so a random donor can only fail to beat them; H-057 involves no cross-model map. H-020's label-position part is the H-024 mechanism, already audited.

**5. Gemma-2-2B: H-081 confirmed in a second held-out family**, on both the lab and the independently written stimuli.
- The stated max/min code moves the new numeric max/min task (0.38 / 0.46). The code built from a bare size word does not (−0.03 / −0.01).
- These are within-model edits with no cross-model map, so item 4 does not touch them.

---

## Latest (15 December, evening)

**1. An earlier claim is withdrawn.**
- I re-analysed the held-out runs with confidence intervals and an equivalence test (exploratory; `docs/retrofit_ci.md`).
- On digit first/second rules the size code *does* push the answer, toward the larger operand (+0.22 to +0.57, 3/3 models).
- Averaging over operand order had hidden this. So the "size code is inert in position rules / position overrides size" reading below (items 1–2 of "New on 15 December") is **withdrawn**.
- What survives: the size code moves candidates that are themselves magnitudes (digits, numbers, animals). It does not move names whose quantity is stated ("Ana has 5 coins"). This is hypothesis H-078, untested so far because the models fail the stated-quantity task itself.

**2. Strategic review (D-044):** `docs/strategic_review_2026-12-15.md`, `docs/evidence_ledger.md`.
- 44 confirmed or supported hypotheses reduce to 7 independent lines of evidence. The rule-code line holds 43% of them.
- Its main untested rival was "concept injection": the code is just the word *big* or *first* pushed into the model.

**3. RQ1: is a rule code a computed criterion or an injected concept?**
*Development run on val, 3 models; investigative.*
- **Size: not concept injection** (2/3 models).
  - A code built from the bare adjective ("the big one") does not reproduce the stated max/min code's effect on a new max/min task, although it shares part of its subspace.
  - This went against my prior (55% for concept injection).
  - Weak point: only one target task was readable.
- **Position: looks computed** (Qwen-1.5B, Qwen-3B; SmolLM unreadable).
  - Exploratory, because the verdict needed an openly flagged scoring-script fix.
- **New observation (H-079):** a code learned from examples alone moves the answer as strongly as the stated code when added. But swapping it into the model's own state barely changes the decision.
  - "Same effect as a dose" is therefore not "same variable", and future claims need both tests.
- **Confirmation (test split, one look) — Result:**
  - Size "not concept injection" held on held-out items in the same 2/3 models.
  - The two held-out families (Pythia, OLMo) could not be read: they fail even the stated rule on these items. So there is no family-independent confirmation.
  - Position "computed" was **not confirmed** (1/3 models; Qwen-1.5B missed the threshold by 0.01).
  - H-079 was not supported as written, though its interchange half held everywhere.
  - **Independent stimuli** (written by a separate agent from a frozen spec; same environment): size "not concept injection" holds in **3/3** models. The concept code moves a new max/min task by at most 10% of the stated code and flips decisions at most 0.10 under interchange. Held-out families are unreadable again.
  - **Held-out family (Falcon3-3B), after a competence screen (D-045):** also "not concept injection" (concept code 0.39 of the stated code's dose, 0.08 vs 0.57 under interchange). **H-081 is confirmed on a held-out family**: one family, not an independent replication. StableLM-2 and Falcon3-1B failed the screen.
  - **Stated quantities (H-078), first readable test:** Falcon3-3B is the first model competent on "whoever has more coins wins". The stated max/min code barely moves it (0.23 of its effect on numbers), so H-078 is **supported, narrowly**. But the 3-D subspace around the code does carry part of that decision (swap flips 0.50). The claim holds for the code direction only.

**4. Vision ↔ language relations (G3c, the H-033 redesign): Result, held-out, one look. H-033 is refuted.**
- Vision encoders and LMs agree on how 16 spatial relations are organised, far above a label-shuffle null (16/16 cells).
- Against a null that keeps the picture layouts, only 1/16 cells survive.
- Plain coloured boxes in the same positions match the LMs *better* than the real object images (0.83 vs 0.73).
- **Diagnosis:** the agreement comes from layout geometry that both the pictures and the relation words encode, not from shared relational concepts.
- The object-level vision → language results (G1, G2) stand.

**5. Model organisms (tiny transformers on a synthetic world with known hidden magnitudes).**
- **ORG-1:** no verdict (too few competent seeds). The useful finding was that the rule is held at the operand positions, not where I had placed the edits. I also found that my cross-model map design made transfer nearly automatic.
- **ORG-2** fixed both and used 10 seeds per data half. **Result:** the first/second code of one model, mapped into another model trained on the *other half* of the data, works as well as a code from a same-data model (0.84 vs 0.84 of the model's own code). A random network's code does nothing (0.03; *later found to be one-seed luck, see the night section*). **H-082 supported:** shared world and task suffice, shared data are not needed. Limits: one world, and the easy criterion.
- The max/min code could not be read. The ground truth shows why: the variable is "this operand is selected", which flips with operand order, so the averaged code cancels out. This is the same artefact that misled the LLM analysis earlier, now explained.
- **ORG-3:** defining the max/min code per operand order makes it a working causal variable. But it transfers between models only weakly (0.34 same-data, 0.44 disjoint-data, 0.14 floor). **H-083 is partial**, missing "supported" by 0.002. Shared data never helped. Each training run seems to find its own coordinates for magnitude-based selection, but not for position.

**What is alive and what is dead now:**

| line | status |
|---|---|
| Rule codes: criterion-specific | survives the concept-injection test in dev; confirmation pending |
| "Hierarchy/override" reading | withdrawn |
| Shared late selection stage | refuted earlier |
| Vision–LM relational structure | refuted |
| Vision–LM object identity, shared/private facts, affect geometry, convergence over training | unchanged (see below) |

---

## New on 15 December (read this first; D-042, your "next-round adjustments")

**1. H-070 follow-up (RF-2): the two rule codes select by different criteria over the same candidates.**
*Result: **confirmed on held-out test items** (H-071, one look, same 4 models, all 5 pre-registered criteria met, no kill). This is not an independent replication.*

- **Held-out numbers:**
  - The size code works on two-digit numbers in 4/4 models (ratio 0.74–1.06).
  - It works on animals in both directions in the 2 models competent on animals.
  - It does nothing on tied candidates or inside first/second rules (|E| ≤ 0.06, 3/3).
  - The first/second code flips the answer on two-digit size rules depending on operand order (3/3).
- **Control flag:** in Qwen-1.5B, an unrelated rule's code (opswap) gives a uniform push of 0.20–0.27. It is the same in both operand orders, so it carries no size or position information. It is smaller than the effects above.
- **Next:** CC-1 (pre-registered, running). Are these codes *necessary* (ablation, with a double-dissociation test)? Are they the same direction with different strength (dose curves)? And does the size code act under a neutral rule (the asymmetry below)?

The val-split description below is unchanged:

- **Design.** New rules, each tested only where the model can actually do it (D-042 item 2):
  - names with coin counts ("whichever has more coins"; "the first of a and b"), including **tied** coin counts;
  - animals ordered by size, with no numbers anywhere;
  - two-digit numbers.

  The codes are "larger/smaller" (max/min) and "first/second", built as before.
- **The max/min code acts as a size criterion:**
  - it works on two-digit numbers (4/4 models);
  - it works on animals ordered by real-world size (3/3 eligible), and the animal-size code works back on numbers (4/4);
  - it does nothing when the two candidates are tied (3/3; |E| ≤ 0.10);
  - it does nothing inside a first/second rule (3/3).

  So it is not a procedure on number tokens, and not tied to the 1–9 frame.
- **The first/second code acts by position:**
  - it works on names, animals and two-digit numbers (both Qwen models; weak in SmolLM);
  - it still works on tied candidates;
  - on every size rule it pushes toward whichever candidate comes first. In Qwen-3B on "more coins" that is +2.42 when the first person is richer, −2.07 when the second is.
- **Wording, per your note:** *different internal codes control distinct selection criteria over a shared set of candidate outputs.* I have **not** shown a shared output-selection stage. My earlier phrase "a shared 'which operand' readout" is withdrawn as an interpretation (D-042).
- **Unexplained asymmetry:** the position code moves size rules, but the size code does not move position rules. A guess to test causally: a first/second rule leaves no size comparison active for the size code to act on.
- **Competence decides a lot:**
  - OLMo ignores the rule on names and animals, so it is ineligible there. SmolLM cannot do "more coins".
  - Qwen-1.5B passes "more coins" only when the richer person is named first, so it may be answering by position. That check (order balance) was added after looking and is flagged. It is fixed in advance for the test run.
  - None of these failures is read as a difference in representation.

**1b. CC-1: the size and position codes are separately necessary, and the size code works on a neutral rule.**
*Investigative, val split, 3 models, competence-screened. All four pre-registered tests passed; the kill condition was not met.*
*Held-out check (H-074, one look):*
- *The neutral-rule effect is **confirmed** in 3/3 models.*
- *The double dissociation is confirmed only in Qwen-1.5B. In the other two, a reach gate I designed badly excluded the two-digit target. Read post hoc, the same pattern is visible in all 3 (see FINDINGS).*
- **Necessity, by removing a code (rank-3 ablation at depth 0.75):**
  - Removing the size code breaks size rules (two-digit max/min) and leaves first/second rules intact.
  - Removing the position code breaks first/second rules and leaves size rules intact.
  - This double dissociation holds in both Qwen models. SmolLM shows it on two-digit numbers. On the names rule, removing SmolLM's own code does nothing, so that cell can't be read.
- **Where:** the codes are necessary at depth 0.75 but not at 0.5, although the rule information is present at 0.5 in other directions.
- **The asymmetry is explained as a hierarchy.** Under a neutral rule ("a S b means one of a and b"), adding the size code pushes the answer toward the larger candidate in all 3 models (+0.3 to +0.8 nats; random ≤ 0.1). So the size code doesn't need a comparison rule to act. Inside a first/second rule it is overridden.
- **Dose curves:** the max/min code and the two-digit size code are one direction with different strength: rescaled copies in 3/3 models. The animal-size code reaches a lower ceiling in the Qwens.
- **Caveats:**
  - Animal size failed the competence screen in all 3 models here.
  - At α = 4, unrelated codes also move outputs (the damage range), so α = 4 isn't interpreted.
- **Still not shown:** where the two criteria meet, i.e. any shared selection stage. SS-1 (1c) looked for one and did not find it.

**1c. SS-1: no shared late selection stage was found; size and position behave differently late in the network.**
*Investigative, val split, 3 models. Pre-registered read-outs: shared stage (S) or parallel routes (P). Result: neither, in all 3 models.*
- **The question:** do the size code and the position code both act through one late "operand 1 vs operand 2" direction at the final position (depths 0.85 and 0.95, rank 1–3)?
- **Size rules:** removing that late direction takes away almost none of the size code's effect (≤ 13%, in all 3 models). Removing the size rules' *own* late direction does nothing either. Whatever carries the size code to the output is not a low-rank direction at the final position.
- **Position rules:** removal is partial and inconsistent (up to ~47% in Qwen-1.5B, where the same removal also damages the normal answer; up to 66% for one target in SmolLM).
- **Geometry:**
  - The position rules share one late direction across families (cosine 0.75–0.87).
  - The size rules barely share one (0.28–0.65).
  - Size and position are near-orthogonal in 2 of 3 models.
- **Diagnosis:** for size, no detectable mediation at this rank and position. The method does detect position-route mediation, so this isn't a sensitivity failure.
- **What it means for your D-042 question:** the wording "distinct internal codes control distinct selection criteria over a shared set of candidate outputs" stays. A shared output-selection mechanism is still not shown, and its most natural low-rank form has now been tested and not found.
- **Not tested:** higher rank, other positions, attention outputs.

**1d. SS-2: what carries a rule code's effect late in the network, and it is not shared between the two criteria.**
*Investigative, val split, 3 models. H-076 partial; no kill criterion met.*
*Held-out check (H-077, one look): the depth transition to answer identity for the size codes is **confirmed** in 3/3 models (22–67% removed at 0.95, about 0% at 0.8, random 0%). "No overlap" holds from depth 0.85 on, but at 0.8 the two-digit size rule shares a small part (17–22%) with the position code in both Qwens. So the overlap is small, not zero.*
- **Where:** after depth 0.75, the effect sits almost entirely in the final token's state in Qwen-1.5B (from 0.85) and SmolLM (by 0.95). Qwen-3B keeps a second, redundant copy at other positions.
- **Almost no overlap between the criteria (3/3 models; small exception at 0.8, see above):** removing the direction the *position* code induces does nothing to the size code's effect, and vice versa (median ≈ 0.01). That's now shown with two different ways of defining the late direction (SS-1 and SS-2).
- **The form changes with depth:**
  - At depth 0.8 the code's effect at the final token is one consistent direction per rule family, unrelated to which answer word comes out.
  - By 0.95 it has partly turned into "this specific answer token": for the size rules, removing the answer word's own output direction takes away 22–68% of the effect in all 3 models (random words: 0%).
  - That explains why SS-1's single late direction found nothing for size: it looked where the effect is already answer-specific.
- **Not shared, not low-rank:** even 16 learned directions remove at most ~half of the effect late, so part of it is item-specific.
- **Line status:** the shared-selection-stage question pauses here. The pre-registered revival condition (cross-removal ≥ 0.5 on both criteria) wasn't met in any model.

**2. COM-2 (the Ramesh & Li-style latent channel) is negative in all 3 receivers.**
- Text carries the attributes almost perfectly (0.98–1.02).
- The receiver's own sentence-final state, written at the last token or the context end (replace or mean, 3 depths), carries ≤ 0.12, and OLMo carries 0.
- One faint specificity signal: 23–26% wrong-attribute answers against 12.5% chance.
- **Scope:** these methods, this task, these models.
- The cross-depth variant (COM-2b) is also negative: best self info 0.11 (Qwen-1.5B) and 0.05 (SmolLM), threshold 0.25. OLMo wasn't finished because it could no longer change the verdict (D-043). Under the stopping rule fixed in advance, this line stops. The next communication test will use a graded-information or reasoning task.
- One small effect remains. A wrong item's state pushes answers toward that item's attribute (~0.20 vs 0.125 chance). The state reaches the model but barely steers it.

**2b. Decomposition pilot (DP-1, cache only): model-specific parts exist, are specific, and are tiny.**
*Result, investigative, test read once.*
- **What was measured.** Take one model's subject-token state. Predict it from the other three models' states. The leftover (about a quarter of the variance) is the model-specific "residual".
- **Relevance.** The residual predicts the model's *own* idiosyncratic recall (where it is better or worse than the others) at R² 0.006–0.020.
  - Other models' residuals predict it at ≈ 0, and so does the embedding layer. So the effect is specific, but far too small to matter. It passes the 0.02 bar in only 1/4 models.
- **Reliability across carrier sentences:** 0.09–0.25, below the 0.3 bar. A random-init model's residual scores 0, so the measure isn't inflated by token identity.
- **Surprise:** the *shared* part predicts a model's idiosyncratic recall just as well. Information about where a model is relatively strong is also present in other models' states.
- **Decision:** not scaled (the pre-registered rule was "scale only if reliable and relevant"). H-072 stays alive as a reference point.

**3. H-033 stays alive and unconfirmed.** A redesign is written (`docs/h033_redesign.md`) to separate relational correspondence from stimulus-induced structure:
- 16+ relation kinds, several of which share a layout but differ in meaning;
- independent object pairs per relation;
- balanced figure/ground roles;
- a null that permutes relation labels only among layout-equivalent relations;
- box-only control images.

It is not run yet.

**4. H-069, phrased narrowly:** the procedural asymmetry is explained by target sensitivity along a shared direction. That does not establish that private components are absent.

### Your four questions
**Which experiments most sharply separate the explanations?**
- **Ties and inside-position-rule tests (RF-2 P6/P7):**
  - a size criterion predicts zero effect on tied candidates and inside a first/second rule;
  - a hidden position component predicts an effect;
  - an output-space code predicts an effect everywhere.

  They gave zeros (3/3), and the first/second code moved tied candidates.
- **Animals by size (P3):** no numbers anywhere, so a number-token procedure predicts nothing. Transfer was 0.58–0.72.
- **The order split of the first/second code on size rules (P5):** a position code predicts opposite signs by order. It held in 4/4 models on two-digit numbers.
- **The asymmetry, answered by CC-1 (1b):** under a neutral rule the size code pushes toward the larger candidate in 3/3 models (confirmed on held-out items, H-074 C3). So it is not inert outside size rules; inside a first/second rule it is overridden (a hierarchy).
- **Shared stage vs separate routes (SS-1, 1c):** the most direct test so far. Result: no shared rank-1–3 late stage. The size code isn't mediated late at all; the position code partly is.

**What would falsify each interpretation?**
- **Size criterion:** the size code moves tied candidates (|E| ≥ 0.3 in ≥ 2 models), or animal ↔ number transfer collapses (< 0.2) on held-out items. These are H-071's kill criteria.
- **Position criterion:** the first/second code moves both orders the same way on size rules, or fails on tied candidates.
- **A shared selection stage** (not claimed): would be supported if ablating one component removes both codes' effects, and contradicted if the two codes need disjoint components. SS-1 tested the low-rank late final-position version: not found (H-075 refuted at that scope). SS-2 added restore-path and code-induced-direction tests: cross-criterion mediation ≈ 0 in 3/3 models. The line pauses.
- **H-033 as genuine correspondence:** fails if it does not beat the layout-matched null, or if box-only images align as well as object images.

**Redundant or low-value:**
- More position or depth variants of the single-state attribute channel (COM-1/2/2b).
- More procedural max/min wordings: small models cannot execute them, so they say nothing about representation.
- Rerunning raw-similarity metrics without calibration.
- Testing OLMo on rules it ignores.

**What to stop rather than extend:**
- The discrete-attribute latent-channel line (COM-1/2/2b): stopped, as pre-registered.
- Procedure-variant max/min rules below 3B.
- Uncalibrated vision–language similarity claims.
- Further H-069-style direction-splitting without a competence-matched target.
- More rank-1–3 late-direction mediation variants for the size code (SS-1 found ≤ 13% removed in 3/3 models). A next test should change *what* is ablated (positions, attention), not the rank by small steps.

## New on 14 December

1. **Models mark "which of two rules applies" with a compact code; it records how the rule's wording differs, and it is used** (Block A).

   *What it is.*
   - Late in the network (75% depth), at the question being answered, the state difference between two rule versions is nearly the same vector for every item of a rule. The model's own average of it switches the rule on new items as well as anything from another model does (A-cov).
   - It records the *textual contrast*, not the computation. Some rule pairs differ by swapping the variable names ("10·a+b" vs "10·b+a"), others by moving an operator ("2·a+b" vs "a+2·b"). Codes switch rules that were reworded the same way far more than rules computing the same thing worded differently. **Confirmed on held-out items (H-051; 8/8 comparisons; two Qwen models only, since the other families don't follow these rules).** There is no general "swap the arguments" code (H-050 dropped).
   - **But synonyms share one code, in all three families (A-para, **H-057 confirmed on held-out items and on 4 new models**, 7 models in 4 families).** The code from "the larger / smaller of a and b" switches "max(a, b) / min(a, b)" and "whichever is bigger / less" as fully as their own codes do (ratio 0.98–1.00). The same holds for "a + b" / "a plus b" / "the sum of a and b". Codes for the other computation do almost nothing. So it is not surface wording. My current reading (hypothesis): the code represents the *described* operation at the level of its concepts. Synonyms converge on it; a formula keeps its term order. **And it follows the computation even through a negation (A-neg; H-060 confirmed on held-out items and on Qwen-3B).** "Whichever of a and b is not smaller" computes max while naming "smaller". Where a model follows that wording (Qwen-1.5B, SmolLM-1.7B; OLMo never does), its code acts like max (0.73–0.81 of the max code's own effect), not like the word "smaller". The code's direction only partly matches (cosine 0.3–0.6, against 0.65–0.76 for synonyms), so a wording component remains.
   - **How I now read the rule code (hypothesis):** it represents the operation *as the model interprets it*. Named operations converge by what they compute, even through negation. Short formulas keep their written term order (H-051), probably because these small models do not treat "a + 2·b" and "2·b + a" as the same thing. That sits between wording and computation; "interpretation" is my label for the pattern.

   *Where it reaches.*
   - It works wherever the same contrast appears in words. The code from "a ¶ b means the larger / smaller of a and b" flips "Which number is smaller, 7 or 3?". **Confirmed on held-out items (H-046)** in SmolLM and OLMo, but **not on four new models (1 of 4)**. By rule: add-vs-multiply works in all 7 models tested, larger-vs-smaller wherever a model can compare numbers at all, and ±5 never.
   - It even reaches comparisons of things ("Which is smaller, the mouse or the elephant?"): **confirmed on held-out pairs (H-047)**. A later check shows it works regardless of which item is named first only in Qwen.
   - Mapped from one family into another, it still works on plain questions if the map has seen that kind of rule (A-gen-xf).

   *Is it used?*
   - **Yes, as far as these tests go (H-048 supported).** Swapping just that one direction per position for its other-rule value removes the rule (E −0.15 to 0.18). Noise of exactly the same size does nothing (0.75–1.2).
   - In plain-language questions the same swap removes much of the contrast (0.20–0.59; noise 0.87–1.04). At the answer position the code is a quarter to a half of the plain-language difference.
   - But in OLMo and SmolLM, any direction overlapping that difference as much does as well. Only in Qwen is the code itself special. The plain-language necessity was not confirmed on new models (H-049, 2 of 4).

   *Where it comes from.*
   - This is the first intervention on attention and MLP outputs instead of the residual stream (K-locus). In 4 of 5 models (three families, 0.5–2B), the rule enters the question through attention in one window at 50–75% depth, on held-out items too. The question's MLPs right after that window are needed in every model.
   - The 3B model spreads the read-in over a wider stretch, so the general claim failed (H-053 not confirmed).
   - Qwen models also pass the changed word along inside the rule text in their first layers; SmolLM and OLMo don't.

   *How long it lasts.*
   - Injected at one question, the code changes that answer and not the next question in the same text (≤ 0.03; A-persist). One written example answer carries over (0.17–0.89). For carrying a rule forward, text persists and the latent intervention doesn't.

   *What this is and isn't.* Transfer of *which contrast applies*, which the receiver then executes with operations it already has, including in ordinary language. It is not transfer of a new computation.
2. **When a rule is contradicted, the later statement wins** (Dyn-1, first experiment of the brief's dynamics block; H-054 not confirmed as a whole).
   - Given "a ◊ b means the larger…" and then "…means the smaller…", every model tested follows the later statement, in either order (7 of 7 models, three families plus Pythia; no model prefers the first).
   - In five of seven models, an internal readout of "which rule" at the question agrees with the answer (r 0.65–0.87). In Pythia-1.4B and SmolLM-360M it doesn't (r ≈ 0.2), so the combined claim failed on held-out models.
   - Explicit "Correction:" helps only Qwen. Read word by word, the switch comes mostly at the content word ("smaller", "*"), not gradually.
   - Hearsay ("Some say that…", "Rumour has it…") is clearly discounted by one model, SmolLM-1.7B, and barely by the others. A size trend seen after the fact did not hold up with new rules and wordings (H-055 refuted).
   - **With two rules in context, the question often goes to the wrong one (Dyn-2, exploratory).** Asked about a ※ b right after the max/min rule for another symbol, Qwen-1.5B puts 96% of its answer mass on max/min. SmolLM-1.7B shows the same in both directions.
     - One neutral sentence between rule and question cuts this sharply in Qwen (to 31%).
     - So *selecting* a rule by its symbol is a weak, separate step from representing the rule.
     - Dyn-3: when Qwen is asked to *restate* the captured rule ("In other words, a ※ b means"), it gives the adjacent rule's wording (0.87). So the lookup from symbol to rule fails for any use, not just for computing. SmolLM-1.7B, by contrast, restates the right rule (0.80) while computing with the wrong one: report and use come apart there.
     - My test of whether the ignored rule is still "represented" was insensitive (any wording in context is linearly decodable), so H-058 was dropped.
     - **Where it goes wrong (Dyn-4b, Qwen-1.5B only).** Copying clean activations from a context with only the right rule into one attention band (50–62% depth) at the question undoes the capture (wrong-rule answers: right-rule share 0.01 → 0.53; all bands together 0.70; controls ≤ 0.02). Copying MLP outputs two bands later (75–87%) works just as well (0.54). This reads as a pipeline, *select then compute*, with each stage separately repairable. SmolLM-1.7B didn't follow the rule reliably enough with these symbols to test (H-059 alive, one model).
     - **Select, then compute (SC-1, H-064 supported in 2 of 2 eligible Qwen models).** Repeating Dyn-4b with a donor that has *different numbers* separates the two repairs. Attention at 50–62% depth restores the right rule but keeps the model's own numbers (the donor's numbers never come along: 0.01). MLPs at 75–87% carry the donor's *result*. Without capture, nothing before that later band moves the answer at all. So choosing which rule applies and computing with it are separate steps, in that order, about two bands apart.
     - **Is the selection band also *necessary*? (SC-3, H-068 alive; Qwen; investigative after an openly logged design amendment).** The late MLP band (75–87%) is necessary in every eligible cell: ablating it removes 0.75–0.89 of the rule's answer, while noise does nothing. Attention is necessary as a whole, but not always at one band. In Qwen-1.5B with + / ×, no single band is required, though any one of them suffices (SC-1). Sufficiency alone would have over-localised the selection step.
     - **Across families (SC-2, H-067 alive, not supported as stated).** Selection before computation holds in Qwen (three sizes, 4/5 cells) and in OLMo. In SmolLM-1.7B the roles are swapped: attention already carries the *result* and the MLP the rule, in the same band. Strictly, 5 of 8 eligible cells are ordered, below my 75% bar. (The scorer counted a sixth, a cell with no result band at all; I flagged that discrepancy and used the written criterion.) So models share *what* is passed along (which rule, then which result) more than *which components* pass it.
     - **"The adjacent rule wins" does not generalise (Dyn-5, H-061 refuted).** Across 7 models and 4 rule pairs, the strong adjacency pattern appears only in Qwen-1.5B with max/min. Elsewhere capture is small and model-specific. In SmolLM-1.7B, putting neutral sentences between the other rule and the question *increases* capture (0.44 → 0.78).
   - **Method note:** comparing only two candidate answers can hide that a model follows neither. OLMo, given only "a ※ b means a + b", mostly answers with one of the operands.
**Self-monitoring (SM-1, SM-2; D-036 item 2; exploratory).**
- Can a model tell when it answered with the wrong rule? A probe on its state predicts errors, but no better than a predictor that sees only the inputs (which rules, in which order). So there is no evidence of an internal error signal beyond the situation itself.
- Asked "Is that correct?", models say Yes 81–100% of the time. Their Yes tracks *captured* answers (AUROC 0.25–0.35 for correctness): the report agrees with the mistake. Asked to re-check, they repeat their first answer every time.
- Other models acting as checkers do no better (0.04–0.51). One thing helps every checker: having the doer first restate the rule it used. With that, Qwen as checker is above chance on itself (0.58) and on other models (0.67–0.70). So, as far as these small models go, an "observer" works from the text of what was done, not from privileged internal access.

**Internal communication (COM-1; D-036 item 3; full run, 3 families).** One state cannot stand in for words *at the position we tried*.
- The noun's state in "There is a red wooden zorb." holds colour and material decodably.
- Writing it into a receiver's "There is a zorb." at 25% or 50% depth changes nothing: information 0.0, even when it is the receiver's *own* state.
- One word of text gives 0.5, two words or a structured record 1.0.
- **Diagnosis:** receivers read attributes from the attribute words' own positions, which a one-position channel lacks. So this says where receivers read, not that latent states are worse carriers.
- An ICML 2025 paper (Ramesh & Li) reports latent communication *beating* text when written where the receiver reads. Reconciling the two is on the next-direction list.

**Language and processing stages (LS-1, LS-2; D-036 item 1).** Facts, question and answer frame each in English or German. The state at the answer position is swapped between prompts that differ in one part's language (4 models, 3 families).
- **The answer arrives at the answer position only in the last 2–4 layers.** By then the language the fact was stated in barely matters (0.83–0.98 of the same-language effect), and the question's language not at all (H-062, first half supported). The output language is fixed there *before* the content arrives, so at that position content can never be moved without its language (second half fails).
- **The last step is a copy of the word as written in the context (H-065, confirmed on held-out contents, 3 of 3 eligible models).** A swapped-in answer survives only if it is in a different language from the recipient's own facts. Otherwise the recipient's final copy step overwrites it. When the facts are rewritten in the other language, the effect flips sign in every model. Qwen-1.5B, given German facts and an English answer frame, simply copies the German word half the time.
- **Stage picture this supports (hypothesis):** *which* value is retrieved does not depend on language; *delivering* it is a surface-level copy from the context, so translation has to happen on top of the copy.

**Vision role binding (VR-1a; D-036 item 5) — confirmed on held-out objects (H-063).** Vision models that never saw text (DINOv2, a supervised ViT) record, in each object's own features, whether the other object is above or below it, even comparing objects at the same height in the image (AUROC 0.90–0.92). Floors: the same network with random weights 0.52; box position alone 0.60. The earlier "role binding is not shared" results (G3b, G4) used features averaged over the whole image, which cannot show it. **VR-1b (can a language model *use* that role?) could not be tested with my design (H-066 dropped, diagnosed).** The method needs each LM's own "on top" vector to steer the answer first. That worked in only 1 of 4 LMs (Qwen-1.5B 0.83; the others 0.46–0.67), so the vision results there would be uninterpretable. In Qwen-1.5B alone, image-only vision vectors beat the floors by +0.06 to +0.11 (exploratory). The confirm look was not spent. The fault is on the language side (the readout isn't steerable this way), not evidence against vision–language role sharing.

**Direction refined (D-036, after your message).** The working frame is now how networks represent, transform, interpret, use and communicate information. Five lines:
- functional differentiation: selection vs computation vs expression;
- observer / interpreter / self-monitor inside one model;
- latent vs text vs structured channels by content type;
- language dependence of encoding vs retrieval vs expression;
- strengthening the rule-code, meaning/form and vision-relation results.
Doer/narrator and an internal protocol stay hypotheses.

3. **Meaning-first (Block M), first round complete:**
   - Retrieved content is form-independent (H-041), and output language is separable from answer content (H-042).
   - Before retrieval, the stored fact depends on which word holds it and where. German "wohnt in Berlin" behaves like English; "wohnt in Rom" doesn't (H-045 narrowed; its "language-specific" reading failed).
   - **A separate narrator was redundant:** a probe on the doer's state or a second model reading its text never beat the doer's own answer probability, even with difficulty held fixed (H-043 refuted, one task).
   - Passing states vs words for *graded* content (H-044) could not be tested: even reading the original record, these models only know which side is ahead, not by how much.
   - Masked-LM encoders (BERT, RoBERTa) line up with image-only vision on relation kinds just like causal LMs (M5).
4. **Four of my own errors, caught and logged:**
   - H-045's criterion ignored a paraphrase donor that already contradicted the hypothesis on explore.
   - A-cov's first reading said B's prompt contained the other rule; it doesn't.
   - A-nec's first random control was not size-matched, so "necessary" briefly rested on a control that moved the state far less than the intervention. The rerun with size-matched noise holds up, but the first claim was premature.
   - K-locus's key/value target at the rule tokens did not measure only what the question reads, because the rest of the rule reads those entries too. The pre-registered H-052 was dropped for that reason, and the clean attention measure was tested separately (H-053).

## In plain words: what has been learned so far

1. **Small unrelated models can exchange internal states.** After a rotation, one model's "this is about Paris" state works in another model about as well as its own (phase 1).
2. **Those states carry knowledge.** On facts the receiver doesn't know, the donor's state lifts recall from 8% to 30%.
3. **Why it works despite low overall similarity.** Recall uses about 128 high-variance directions, and there the models line up well.
4. **Geometry finds where to look, not what is best.** Across models, layers that look alike also tend to transfer well, but the most similar pair is never the most useful one. Geometry says "same relative depth"; function says "a deeper donor is better".
5. **Models grow alike early in training, in two independent training runs** (Pythia, OLMo). Similarity to other families goes from random level (0.33) to about 0.9 within the first 1–6% of training. It first briefly *drops* below the random start. Abilities like translation keep improving long after the geometry has settled.
6. **Shared structure is broad.**
   - A translation band exists in every model ≥ 1B.
   - Word senses are separated, late in the network.
   - Models agree more about nature concepts than about convention concepts (exploratory).
   - Models share the geometry of affect-rated words with each other (0.74–0.85) much more than human pleasantness/arousal/dominance ratings explain (0.13), although pleasantness itself is clearly decodable in all of them.
7. **Models link more than they reason.** Told "everything that eats X glows", models mostly attach "glows" to an entity whether or not it eats X: 76–89% of the effect remains when the rule doesn't apply. Bigger models apply the rule more. Confirmed on held-out worlds.
8. **Rules in a prompt are mostly looked up, not compiled.** Classification rules stay on the label words until about 90% depth; then the answer reads them directly. A made-up arithmetic operator is partly digested onto later words in Qwen.
9a. **That rule code is not tied to the notation it came from** (A-gen; **H-046 confirmed on held-out items**; works across families with in-type maps). The code a model forms for "In Zeta arithmetic, a ¶ b means the larger of a and b" also works on ordinary questions. Added to "Which number is smaller, 7 or 3?", it makes the model answer the larger number. The add-vs-multiply code turns "7 times 3 equals" into 10. This holds in all three families, and another rule's code or a random push does much less. Within one model only so far.
9. **What crosses between models at late depth is a compact rule-identity code** (A-cov, investigative, 2026-12-14). With a map that has seen the rule's type, every tested rule crosses families: max/min, squares, tens, add vs multiply, order and offsets (0.7–1.0 of a full switch). But B's own *average* rule vector, with no input from A, works just as well. So A delivers "which rule", and B's later layers do the computation they already know. A's item-specific content adds nothing measurable. This reframes H-037/H-038 as transfer of rule identity, not of a computed result or a new computation.
   - Earlier: **Rules transfer between models when the map is fit on the part that matters.** At late depth a map only carries the kinds of rule contrast it was trained on (H-039, H-040): offsets with a difference map, add vs multiply with an ordinary map, and several other rules with neither. One-token label assignments transfer across families as well as within a model (about 0.9). The digested arithmetic rule first looked model-specific (≤ 0.06). It turned out to transfer once maps covered arithmetic (mid depth, H-029/H-031), and at late depth once the map was fit on rule *differences*: 0.84 within Qwen and 0.86 across families on held-out twins (H-037, H-038). At mid depth ordinary maps already work, so this is a late-depth issue.
10. **Between models talking in text, content matters, not source.** Model B updates toward model A's claim by about 0.45 when A's message states the fact, and about 0.06 when it doesn't, whatever model A is. Information is lost when A summarises, not when B listens. Confirmed on held-out worlds (H-022).

11. **A model's "resistance" to a conflicting rule is a switching threshold, not pushback** (Block B, validation rules only). When another model's conflicting rule state replaces B's, label rules switch completely and an invented operator mostly switches. With strength held equal, nothing ever pushes B back toward its own rule. B's *own* conflicting direction, scaled to the same size, flips B at least as well as the foreign state, and the dose curve is a step. What looked like resistance is a foreign signal that is weaker per unit size and partly mis-aimed, so it sometimes stays below threshold. **Confirmed on held-out items (H-036).**
12. **When two models each hold half of what's needed, plain text relay is enough, and the format matters** (Block C1, exploratory). B combines its own rule with a relation that "a colleague says" about as well as when it reads everything itself (0.65–1.6 of that). The same relation as a structured record carries much less (0.2–0.76). Summaries written by A lose most of the loss at A: A often doesn't mention the relation at all. When it does, B uses A's words about as well as the original sentence.
13. **Vision models that never read text line up with language models on *kinds* of spatial relation, not just on objects** (G3b, H-033 confirmed on held-out object pairs). With scenes where position, size and background vary, a map fit on six relations places two held-out relations correctly in language-model space 84% of the time (pixels and a random network: 57–62%; CLIP, which saw text: 92%). *Which* object is on top does not line up at all. A first version of the scenes was useless (raw pixels did as well as any model) and was dropped, not reinterpreted.
14. **One model can hand another the missing word of a fact as internal states, but only at shallow depth, and less well than text** (C2, H-034 confirmed on held-out worlds). Any model's mapped early states do as well as the receiver's own (~0.37 of the text effect). From mid depth on, states produced without the receiver's own context stop working and push the wrong way: by then the word has been merged with the reader's context.
15. **A language model's word choice follows a relation it only received from a vision model that never read text** (G4, **H-035 confirmed on held-out object pairs**). Vision vectors mapped into the LM's mid-depth state shift its choice of relation phrase toward the depicted kind of relation. This holds for relations and objects the map never saw, and is the same in all four language models: 0.81, against 0.62 for a random vision network, 0.59 for pixels and 0.51 for a random direction. CLIP, which saw text, reaches 0.87. Which object is on top still doesn't transfer. Since the random-network floor is high, part of the effect comes from image layout alone.

For passing information, **text still beats latent states** at equal size (phase 1).

**Four levels of evidence (D-026).** Results are now tagged by the strongest level they reach: *geometric* (states look alike), *semantic* (the same content is decodable), *functional* (one model's states, mapped across, still work in another), *causal* (changing them changes behaviour). Items 1–3, 9 and 11 are functional/causal; 4–6 are mostly geometric/semantic; 7, 8, 10 and 12 are behavioural or causal within a model. Convergence is not assumed to be the destination.

---

## New direction: meaning-first organisation (Block M, started 2026-12-13)
Can meaning be formed and organised without depending on producing sentences? A "doer" and a "narrator" are a starting hypothesis about which functions can be told apart, not an architecture to build. Plan and reasoning: `docs/meaning_first.md`, D-033.
- **What we already know:**
  - Some meaning-like structure exists without language: image-only vision models share relation kinds with language models, and the language models act on them (H-035).
  - It is incomplete: which object is on top is missing from the vision vectors.
  - For discrete content, every comparison so far favours language over latent messages. The loss we did see in communication was the sender leaving things out.
- **First results:**
  - **M1b, stored content (explore):** the fact's stored difference already transfers between forms before it is needed. Once donor signals are size-matched, JSON and story donors work as well as prose; their earlier weakness was only that their signal was smaller. A German donor stays weak and points in a different direction, and the held-out test (H-045) met its criterion in 2 of 3 models. **But the language reading failed:** an English paraphrase that puts the value word first ("Brown is the colour of …") is just as misaligned. What holds is narrower: before retrieval, the stored fact looks alike only across forms with the same word in the same clause position. After retrieval (M1) all forms agree. So form-independence appears at retrieval. My own criterion missed the paraphrase, which the explore data already showed. A post-hoc split settles part of it: German sentences about cities whose name is the same word in both languages ("wohnt in Berlin") steer like English ones (E ≈ 0.5), and those with different names ("Rom") don't. So the stored code depends on which token holds the value and where it sits, not on the language around it.
  - **M1, H-041 confirmed on held-out entities (narrow form).** Once a model has pulled a fact out to answer, its internal state is the same whether the fact came as a sentence, list, JSON, German or a story. This holds in three families (cross-form 0.68–0.84 of a full switch vs same-form 0.65–0.83). Whether the *stored* fact is already form-independent is being tested (M1b).
  - **M2, H-042 confirmed on held-out entities (2 of 3 models).**
    - The output language can be pushed several nats toward German while the answer stays (retention ≥ 0.8), and the answer can be swapped while the language stays.
    - The separation is graded: at high doses the style direction costs more of the answer than a random direction does.
    - Read in German, the answer survives better, so part of the loss is just a language mismatch.
    - Qwen-1.5B was a near miss twice (it reached 6.0 of the 6.3 nats its own German instruction gives).
  - **M3, the narrator: H-043 refuted on the first task (exploratory).** For three-digit × two-digit multiplication (doer Qwen-1.5B, 31% correct), the doer's own answer probability predicts its errors best (AUROC 0.95). A probe on its internal state reaches 0.91; a second model (SmolLM) reading the question and answer reaches 0.89, and the question alone 0.88. So a separate reader is redundant here, and mostly reads item difficulty. With difficulty held fixed (M3b, 1,200 new problems), the doer's own probability still detects its errors best (0.83, vs 0.73 for the state probe and 0.68 for the narrator).
  - **M4, passing states vs words for graded content: untestable so far.** In a coin-flip task, even models reading the original record say little about *how* biased the coin is, only which side is ahead. So no channel can show an advantage there. Parked until there is a graded task the receivers can actually use.
  - **M5, masked-LM encoders (exploratory).** BERT and RoBERTa, which never generate text left to right, line up with image-only vision models on kinds of spatial relation about as well as the causal LMs (0.80–0.84 vs 0.86; random networks 0.65–0.68). A 160M causal model does too (0.85). So this shared relation structure isn't tied to the generation objective or to size.
- **Next:**
- **Later:**
  - M4: latent vs text for graded content, after Block C;
  - M5: masked-LM encoders.
- **Kept conceptual:** the architecture itself, a trained narrator, a latent protocol.

## Hypothesis board (97; status from the registry, regenerated by scripts/report_board.py)

| status | hypotheses |
|---|---|
| **replicated** | H-001 Plato's Key at 1–3B |
| **confirmed on held-out** | H-091 A year-magnitude steering vector transferred through an affine stitch (Pythia-160M to Pythia-410M, depth 0.25) is donor-specific relative to… · H-090 At positions where two prompts differ in their tokens, map-based cross-model transfer is reproduced by a token-identity donor (the input emb… · H-081 The stated size (max/min) rule code is not reducible to an injected size concept: a code built from a size adjective before a neutral rule d… · H-071 In competent models, the max/min rule code acts as a size criterion over the candidates present: it transfers to two-digit numbers and to an… · H-070 A rule code that switches 'the first of a and b' to 'the second of a and b' acts by operand position when added to max/min rules: it moves m… · H-065 the last retrieval step copies the word as worded in the context (sign flips with fact language, 3/3 eligible) · H-063 image-only vision encoders bind top/bottom to the object at matched height (0.90–0.92 vs floors 0.52–0.60) · H-060 through a negated wording ('not smaller'), the rule code follows the computation (3 of 3 models that follow such wording) · H-057 one rule code for different wordings of the same computation (7 models, 4 families) · H-051 the rule code records how the rule's wording differs, not what is computed (8/8 on test items; Qwen only) · H-047 the numeric larger/smaller code also decides everyday comparisons (criterion 2 of 3; order-independent only in Qwen) · H-046 a model's rule code from a made-up symbol also switches the plain-language operation (held-out items 2 of 3 models; held-out models NOT confirmed, 1 of 4; add/multiply works in 7 of 7) · H-045 (narrowed): stored facts align only across forms with the same word in the same position; the 'language-specific' reading failed · H-042 output language and answer content can be changed independently (2 of 3 models) · H-041 retrieved content is the same whatever form or language the fact came in (3 families) · H-036 resistance to a conflicting rule state is a threshold plus translation loss, not opposition (held-out items) · H-035 language models use relation kinds mapped from image-only vision models (held-out pairs) *[D-047: 6-seed random-ViT floor 0.64 vs 0.80 (intermediate)]* · H-034 at shallow depth the missing word of a fact passes between families as states, as well as the receiver's own (~0.37 of text); nothing from mid depth *[D-047: intermediate]* · H-031 measured by replacement, it also crosses families (0.11, 60% of within-Qwen; no same-family advantage) *[D-048: random 0.05 vs trained 0.14 on test (intermediate)]* · H-029 with maps that cover arithmetic, the digested operator state crosses Qwen models (stitch 0.50; digested part 0.25) · H-028 flags (conventional symbols): image-only 0.08 vs objects 0.34; CLIP 0.21 · H-027 image-only vision models share object-class geometry with LMs (0.30–0.43 beyond pixel statistics) · H-025 with same-format maps, the answer state crosses families as well as self · H-023 latent channel with bank maps: source matters (0.40 vs 0.10); a map limit · H-022 text channel: content, not source · H-021 affect is decodable; shared geometry ≫ human affect space · H-020 the digested operator state doesn't cross with bank/sibling maps (0.06), *a map-coverage artefact within Qwen (H-029); cross-family untested* · H-018 association first, application grows with scale · H-013 the deep → shallow offset is functional, not geometric · H-007 states carry donor knowledge · H-006 portable heads within a family |
| **supported** | H-088 When a model starts using a learned format for a behaviour, the format is reorganised (early readout transfers poorly to later states), afte… · H-087 A learned format is first computed by the transformer blocks and only later written into the input embedding (magnitude code mid-layer at st… · H-084 A single random-init seed is not a valid floor for map-based code transfer when the recipient's target subspace is low-dimensional: across r… · H-078 The size code acts on candidates that are themselves magnitudes (digits, animals) but not on stated attributes of non-magnitude candidates (… · H-073 In competent models the size-criterion and position-criterion rule codes are separately necessary (double dissociation under ablation), and … · H-064 rule selection (attention ~55%) comes before computation (~80%), separately repairable (2 Qwen models) · H-048 the code direction is necessary for the in-format rule; size-matched noise does nothing · H-040 rule footprint predicts ordinary-map transfer (criterion met, fragile) · H-017 rules are looked up late · H-015 senses separated (late) · H-014 translation band · H-012 geometry ranks layers but misses the optimum · H-011 recall subspace = high-variance subspace · H-010 For discrete facts a short text hint transfers more than an aligned latent state of any size. · H-009 / H-010 · H-008 transfer > self is a depth effect · H-005 text voting > pooled states |
| **alive** | H-097 R1-X-1: Chen et al. probe transfer (pythia-70m-dd L3 <-> 160m-dd L4) exceeds random-init and token-identity (embedding-only) floors · H-089 Independently trained seeds of one architecture reach the same greater-than behaviour with different read-out depths for the year variable (… · H-085 A random-init donor reproduces a mapped cross-model transfer to the extent that the donor-side contrast is present in token identity at the … · H-083 In model organisms trained on disjoint halves of the same world, the per-operand-order size (max/min) code transfers across models via a lin… · H-082 In model organisms trained on disjoint halves of the same world, the first/second (position) code transfers between models through a linear … · H-077 After depth 0.75 the size codes are never mediated by the position code late direction, and by 0.95 are carried at the final position partly… · H-076 By depth 0.85 each rule code effect is carried in the final-position state as an item-specific change partly aligned with the answer token u… · H-074 Held-out confirmation of H-073: double dissociation under rank-3 ablation (C1/C2) and the size code shifting a neutral rule (C3). · H-072 Model-specific residuals of subject-token states (beyond what other models predict) are reliable across contexts and relevant to the model's… · H-068 the MLP compute band is necessary (3/3 Qwen cells); selection necessary as attention overall, not one band (2/3) · H-067 select-then-compute: Qwen and OLMo yes, SmolLM roles swapped (5/8 strict; not supported as stated) · H-062 input language gone at the answer position (supported); output language not separable there (failed) · H-059 symbol capture undone by one attention band at 50–62% (and equally by MLP at 75–87%); Qwen-1.5B only · H-054 the later of two conflicting rules wins and the internal readout follows (recency 7/7 models; readout fails in 2 held-out models) · H-049 the notation code is necessary for plain-language contrasts (held-out pairs 3/3, held-out models 2/4: not confirmed) · H-038 the late rule component crosses model families through a difference-fitted map (held-out twins) *[D-047: random donors reach 0.61 of it (generic)]* · H-037 the same within Qwen *[D-047: generic]* · H-024 single-token label rule states cross models (0.85) *[D-047: random-init donors reach it (generic)]* · H-002 At 1-3B scale transfer is closer to self-swap (ratio ~0.95) and lower-dimensional (PCA-128 keeps 0.89) than at the paper's scale, because sh… |
| **proposed** | H-096 A recipient's read-out sensitivity to off-target directions (shuffled-map and other-code E) predicts 'apparent' classifications across rules · H-093 Post hoc: the size code is variable-specific between OLMo-2 and SmolLM2 but not with Qwen2.5 · H-080 In model organisms trained on disjoint data from the same world, a criterion (size) code transfers across models via a learned linear map as… · H-079 Dose equivalence between rule-code sources does not imply a shared variable: example-only and concept codes move outputs as doses but do not… · H-044 Latent communication beats verbal reports only for graded content, not for discrete facts. |
| **dropped** | H-066 an LM uses the role bound in vision features (precondition met in 1 of 4 LMs: untestable with this design) · H-058 a captured rule is still represented and statable (test insensitive; Qwen restates the wrong rule) · H-052 a narrow KV read-in at the rule tokens (the measure also caught spreading within the rule) · H-050 a shared 'swap the arguments' code across rules (one reciprocal pair only) · H-032 relations with the first scenes: untestable, since pixels did as well as any model · H-030 With arithmetic-covering maps, the digested operator state (restw) transplants across model families (SmolLM/OLMo <-> Qwen), not only within… · H-016 nature > convention agreement: direction held on new words (+0.04) but the category-level CI touched 0 (kill rule) |
| **refuted** | H-095 XS-2: a trained-specific, variable-specific position (first->second) code is shared across families (Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B) · H-094 R1-X-2: Oozeer et al. steering-vector transfer (Qwen2.5 0.5B->1.5B IHY backdoor removal) is specific to the transferred content · H-092 XS-1: a trained-specific, variable-specific size code is shared across families (Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B) · H-075 The size and position rule codes converge on a shared low-rank (rank 1-3) late final-position selection stage that mediates both. · H-069 Asymmetric containment of rule codes: concept-worded max/min codes switch procedurally worded max/min rules (ratio 0.98-2.7), but the proced… · H-061 symbol capture is an adjacency effect (strong only in Qwen-1.5B with max/min) · H-056 within one photo set, conventional kinds match LM geometry less than natural kinds (reversed: they match more) · H-055 larger models discount hearsay more (only SmolLM-1.7B discounts it clearly) · H-053 the rule enters the question through attention in a two-eighth window, across models (4 of 5 models; Qwen-3B spreads it) · H-043 a narrator reading the doer's state predicts errors better than the doer's own confidence (0.91 vs 0.95; exploratory, one task) · H-039 difference maps carry rules that differ in kind (held-out 0.45 < 0.5; ordinary maps do better here) · H-033 image-only vision models line up with LMs on kinds of spatial relation (0.84 vs floors 0.57–0.62; role binding null) · H-026 convergence built on a near-unchanged embedding (true in Pythia, fails in OLMo) · H-004 Pooling mapped donor states repairs recipient misses better than the best single donor. · H-003 The part of B's subject state not predictable from A carries B-specific recall failures. |

## Phase 2 by step

### Step 2 · Structure (10 models, stimulus bank of 1,196 rows)
- **Geometry vs function (H-012):** CKA/RSA/mKNN layer maps correlate 0.55–0.62 with the transfer grid. Their best cell differs from the transfer best cell in 12/12 pairs. CKA even picks the embedding layer for Qwen pairs.
- **Offset (H-013, confirmed):** geometric best partners sit at equal relative depth (|offset| 0.09); the phase-1 deep-donor advantage is functional.
- **Language (H-014):** EN → de/fr retrieval among 116 concepts peaks at 0.82–1.00 at 25–75% depth in every model ≥ 1B (chance 0.009). uk/ru are lower; Pythia is lowest.
- **Senses (H-015):** margin 0.43–0.65, peaking in the last layers.
- **Nature vs convention (exploratory):** cross-model neighbourhood agreement is 0.71 vs 0.64. But convention relations (capital, currency, language) are the *more* linear relation offsets.

### Step 3 · Rules (intervention)
- **Behaviour:** all 5 models follow invented classification rules; the operator mainly in Qwen.
- **Localisation (5 models, sham/random/noise controls):** classify rules stay on the label tokens to about 90% depth, then 'last' takes over; other rule tokens ≈ 0. The operator is partly re-encoded on later tokens in Qwen (0.27–0.52).
- **Transplant 5 × 5 (val):**

  | family | self | Qwen ↔ Qwen | cross-family |
  |---|---|---|---|
  | one-token labels | 0.91 | 0.91 | 0.92 |
  | operator, digested part | 0.15 (Qwen 1.5B/3B: 0.4) | 0.04 | 0.06 |

  - **Diagnosis (H-020a):** it was not the map. Refit with two sibling operator rules (plus2, times1), the digested part still doesn't cross models: Qwen ↔ Qwen median 0.08, cross-family 0.06, against within-model 0.36–0.56 for plus2 in Qwen 1.5B / 3B. The answer-word part (diffw) does cross (0.32–0.42). Result: what crosses between models is the label/answer content; the computation the model has done on the operator stays in its own coordinates, at least for linear maps.
  - Outside the predictions: plus2 Qwen ↔ Qwen reached 0.25 / 0.20 in two of six pairs. That's a hint, not a result.
- **Stitching within Qwen (investigative, val).** B's states at *every* position at one depth are replaced by A's states, mapped linearly; the score is a clean-vs-flipped contrast, so generic damage cancels.

  | measure | depth 25% | 50% | 75% |
  |---|---|---|---|
  | one-token labels, cross-model, full | 0.79 | 0.57 | 0.03 |
  | operator, cross-model, full | 0.02 | 0.00 | 0.00 |
  | operator, own model, rest of rule | 0.17 | 0.46 | 0.04 |
  | operator, own model, query positions | 0.17 | 0.52 | 0.98 |

  - **Plain words:** within one model you can follow the operator's information as it moves: on the differing tokens at 25% depth, spread over the rule text at 50%, and on the question tokens by 75%. Across models, label rules stitch early but not late. The operator doesn't stitch at all, *even at 25% depth*.
  - **Diagnosis:** the pre-registered depth control (S4) failed, so the operator null couldn't be read as "the digested rule is model-specific".
  - **The cause was the map.** Two exploratory follow-ups on val traced the null to map coverage:

    | map fit | accuracy on arithmetic prompts | full stitch at 25% / 50% depth | digested rule-text part at 50% |
    |---|---|---|---|
    | original (no arithmetic text) | 0.67 | 0.02 / 0.00 | 0.07 |
    | + 4 sibling rule texts | 0.86 | 0.08 / −0.01 | 0.21 |
    | + 300 generic arithmetic texts | 0.95 | 0.50 / 0.55 | 0.26 (own model 0.46) |

  - **Revision:** with an adequate map, the digested operator *does* cross between Qwen models. This puts the "doesn't cross" part of H-020a in doubt, since its maps lacked the same text.
  - **H-029 confirmed on held-out test twins** (same 3 Qwen models; not independently replicated):
    - map accuracy 0.95;
    - whole-prompt stitch at 50% depth: 0.50 [0.42, 0.61];
    - digested rule-text part: 0.25 [0.19, 0.28], about half of within-model.
  - **Late depth (75%):** whole-prompt stitching fails for *every* rule type (operator 0.04, labels 0.16).
  - **Observation:** the operator's late answer-forming state on the query tokens doesn't cross (0.03 vs 0.99 within-model), while label tokens still do (0.54). Map accuracy is lower there (0.91), so this is open.
- **Replacement vs override (diagnosis, exploratory).** Adding the translated difference on top of the recipient's own states barely moves it across models (0.06). Replacing the states transfers (0.26). Within a model the two are identical.
  - The translated difference is about 40% too short and only about 30% aligned with the recipient's own coding direction.
  - So earlier "doesn't cross" transplant results (H-020a, H-030) measured *override*, not *carried information*.
- **Late depth (exploratory, val).** With maps fitted on same-format prompts (accuracy 0.95 at 75% depth), the operator's answer-forming state on the question tokens still doesn't cross Qwen models: 0.04, against 0.98 within-model. The same maps give 0.66 at mid-depth.
  - ~~Picture so far: rule information becomes model-specific once moved to the question tokens.~~ **Overturned the same day, below.**
- **The late state is shared after all (H-037 and H-038 confirmed on held-out twins).**
  - **Diagnosis:** the whole-state map is 0.94 accurate on the question tokens, but it carries only 0.17 of the rule-dependent *difference* between twin prompts. That difference is small and stereotyped: within a model it is nearly one fixed direction per rule (0.94).
  - **Fix:** a linear map fit on the twin differences of *other* rules (here every twin contrasts "+ k" with "− k") carries it at 0.63.
  - **Patching B's question tokens with A's mapped difference:**
    - Qwen to Qwen: B switches to the clean rule's answer at 0.84 (held-out: 0.84; random direction 0.14; whole-state map 0.10).
    - Across Qwen, SmolLM and OLMo: 0.86 on held-out twins (H-038; random 0.13), with no family advantage. Recipients: Qwen 0.87, OLMo 1.13 (n 16, overshoot), SmolLM 0.53.
  - B applies the transferred component ("add, don't subtract") to its own numbers. So this is a rule component, not the donor's answer.
  - **Mid depth (val):** over the rule-text span at 50% depth, ordinary whole-state maps do as well as difference maps (0.97 vs 0.98; random 0.13). The difference-map advantage is specific to the late, compressed state. (The two depths also differ in how many positions are patched.)
  - **Rules that differ in kind (H-039, refuted on held-out).** "Add vs multiply" also crosses late, but through ordinary whole-state maps (0.70 on held-out twins). The difference map reached only 0.45, below the 0.5 threshold I set; random 0.12. The transfer is specific: a "+ k vs − k" difference does nothing to add vs multiply.
  - **H-040 (11 rules, test twins): the footprint explanation is weak.**
    - The registered correlation was met (ρ 0.62) but is fragile: it rests on add vs multiply, and the new rules alone go the other way.
    - What the data show instead: **a map carries the kinds of contrast it was trained on.**
      - The difference map carries offset rules, including a new one it never saw ("+5 vs −5", 0.96), and fails on the others (larger vs smaller, which operand is squared, digit order: 0.10–0.20).
      - The ordinary map carries only add vs multiply.
    - Several rules that the models follow perfectly are carried by neither map.
  - **Conclusion for Block A:** late rule states do cross families for some contrast types. A general late "rule channel" between models was not found. The earlier ±k transfers are best read as one shared offset component.
  - **Lesson:** a general-purpose map can be accurate on average and still miss the small part of a state that does the work. This is the second time map coverage, not the models, explained a null (after H-029).
- **H-031 confirmed on held-out test twins** (layers fixed on val; success threshold loosened after val, flagged). Measured by replacement, the digested operator part transplants across families:
  - cross-family 0.11 [0.07, 0.13], within Qwen 0.18, own model 0.20;
  - recipients take it up equally from other families and their own (difference −0.01).

### Block B · Competition between conflicting rules (exploratory, val)
- **Design:** B reads its own rule; at depth f, B's states at rule positions are replaced (or added to) with states from A, which read a conflicting rule. Three recipients (Qwen 0.5B/1.5B/3B), cross-model maps fit on same-format prompts. A damage index (drop in answer probability > 1 nat) filters out additive pushes that only break the model.
- **Which positions decide:** for label rules, the label tokens alone (replacing the rest does nothing). For the operator, both the differing token and the rest of the rule text carry it at 50% depth.
- **Takeover:** foreign label states switch B fully. Foreign operator states take over most of the way: B retains 0.16–0.23 of its own rule (E = 1 would mean B unchanged), against 0.00 when B's own conflicting state is inserted (the reference for a complete switch). At 25% depth, cells with better alignment are taken over more (ρ = −0.75 between alignment and B's retention).
- **Withdrawn:** an earlier "×4 dose reaches ceiling" reading measured damage, not takeover.
- **v2 (matched strength, val):** at 25% depth, replacing B's rule states with a compatible or a conflicting foreign state, or adding the conflicting difference, never gives E > 1 (pushing B back toward its own rule). Adding the part of the foreign difference that lies along B's own rule direction alone leaves B almost unchanged (0.89); adding the whole difference switches it (0.30). The remainder alone does nothing (0.98).
- **v3 (dose, val):** B's own conflicting direction scaled to the foreign norm switches B *more* completely than the foreign state (0.03 vs 0.30 at 25% depth). Doubling the aligned part takes B from 0.88 to 0.03, a step. The orthogonal remainder, doubled, moves B a little (0.87).
- **Reading:** B's response to a conflicting rule state is threshold-like in strength. Foreign states are a weaker and partly misaligned version of B's own and sometimes fall short of the threshold. No measurement shows active opposition. All 3 operator rules are in val; a held-out confirmation needs new rules (not done).

### Block C1 · Complementary halves through plain channels (exploratory, 30 worlds)
- **Design:** A holds the entity's relation ("the zorbel lives near the Vantor river"), B holds the rule ("everything that lives near the Vantor river is heavy"). Neither alone determines the property; the score is the matched-minus-mismatched effect relative to one model reading both.
- **Text relay:** 1.42, 0.65, 1.63, 0.78 of the single-reader effect (Qwen 1.5B, Qwen 3B, SmolLM 1.7B, OLMo 1B). Hearing the relation last helps two models.
- **Structured record ("zorbel | lives near | the Vantor river"):** 0.76, 0.23, 0.73, 0.20: consistently weaker than the sentence.
- **A's own summary:** 0.18–0.65 on average. A mentions the relation's object in only 37–62% of summaries; where it does, B uses it almost as well as the verbatim sentence. Diagnosis: loss at the sender.
- **Design flaw (logged):** two controls (A alone, sham) are zero by construction and carry no information; the matched-minus-mismatched contrast is the real control.
- **Emergence:** not applicable; plain text already solves it. C2 (running) asks whether A's half can be passed as internal states, and from which depth.

### Step 4 · Formation (6 models, synthetic worlds, all 6 piece orders)
- **H-018, confirmed on 10 held-out worlds:** association 79–89% of the matched effect; application index 0.71 → 1.14 → 1.59 across Qwen sizes.
- **Order:** states diverge most at about 75% depth and re-converge near the output. Random models never re-converge.
- **SmolLM puzzle:** it applies the rule behaviourally, but its entity state doesn't separate applies vs doesn't.

### Step 5 · Integration (first cut, text channel)
- **Design:** A reads world P and writes a message; B holds world Q and reads A's message.
- **Findings:**
  - Recency: a message placed last moves B more than one placed first (16/16 pairs).
  - Resistance: B moves only about 0.45 of the way even with a correct message.
  - Agreement: an agreeing message makes B more confident than its own evidence (12/16).
  - Content, not source: there is no same-model or same-family advantage once content is controlled.
- **Limit:** this design can't show emergence, because simple concatenation already solves the task. The next design needs complementary information and a latent channel.

### Step 5b · Integration through a latent channel (H-023 confirmed on held-out)
- **Design:** the same competition, but A's message is its internal state. A's final-position state at 90% depth is mapped linearly into B and replaces B's own state there.
- **Plain words:** unlike text, the latent channel cares who the sender is.
  - B's *own* state for the other world moves it 0.46 of the way.
  - Another model's mapped state adds only about 0.12 beyond what any overwrite does. It is the same for the same family (0.13) and other families (0.12).
- **Most of what a foreign state does is erase.** Replacing B's state with a mapped state from an unrelated world already moves B 0.45 of the way. The source's specific content is a small extra.
- **Failed expectations:**
  - same family > cross-family (they are equal);
  - map fidelity predicting transfer (ρ = 0.37, n.s.).
- **Controls:** norm-matched noise ≈ 0. At 50% depth nothing moves even for self: the answer isn't at the final position yet.
- **Held-out test (20 unseen twins):** own state 0.40, other models 0.10 (ratio 0.24 [0.17, 0.31]). All three predictions are met.
- **Diagnosis, which reverses the reading:** the map was the limit. Refit the map on same-format prompts from *other* worlds (train) instead of bank sentences, and cross-family transfer is 0.45 against self 0.47 (val). Fidelity rises from 0.35 to 0.85 and now predicts transfer (ρ = 0.83). So H-023 holds only for generic bank maps. What crosses is the answer's identity (fact transfer), which is shared across families once the map is fit on matching inputs. **H-025, confirmed on 20 held-out twins:** cross-family 0.41 against self 0.40 (ratio 1.01 [0.95, 1.08]).
- **Contrast with H-020:** for the digested operator state, a better-fitted map did *not* help at first. H-029 later showed the maps lacked arithmetic text; with it, the state crosses within Qwen.

### Step 8 · Vision ↔ language (G1, H-027 confirmed on held-out classes)
- **Plain words:** vision models that never saw text (DINOv2, an ImageNet-supervised ViT) arrange 40 unseen CIFAR-100 object classes the way all five language models arrange the class words. RSA is 0.37–0.48; with what a *random* vision network gets from raw image statistics removed, it is 0.30–0.43. A random language model gives about 0.
- CLIP, which was trained against text, is slightly higher (0.45–0.51) on the CLS token. The CLIP advantage disappears for mean-patch embeddings (explore classes), so it isn't claimed.
- **Surprise:** a random-init ViT alone reaches 0.18–0.32. Pixel statistics already carry part of the "semantic" class geometry.
- **Limits:**
  - 32 px images;
  - objects only, no institutional concepts;
  - the natural-vs-artifact comparison is unreliable (12 artifact classes; even a random LM correlates there).

### Step 8b · Flags, a conventional symbol (G2, H-028 confirmed on held-out countries)
- **Plain words:** for country flags, image-only vision models barely arrange them like LMs arrange the country names: 0.08 on 114 unseen countries, against 0.34 for objects. CLIP, which saw flags next to text, gets 0.21. The LMs' country geometry follows continents (0.26–0.35).
- **Caveat:** flags and CIFAR photos differ in many ways (synthetic renders, one image each). This fits the nature/convention contrast but doesn't isolate it.
- **Follow-up G5 (14 Dec, exploratory): inside one photo set (Tiny-ImageNet), the contrast reverses.** Classes defined by convention (uniforms, school bus, police van, altar, triumphal arch, kimono…) agree *more* with LM geometry (+0.39 to +0.47) than natural kinds (+0.22 to +0.30), in DINOv2, supervised ViT and CLIP alike. H-056 refuted. Likely reason: that group is visually heterogeneous (clothing / vehicles / buildings), and both modalities share coarse splits. A follow-up on 400 random class subsets (G5b) confirmed this: agreement tracks how coarse a set's distinctions are (Spearman +0.31 with spread), and the number of convention classes in a set has no effect (−0.12). So "conventional kinds are invisible to image-only geometry" is wrong in general. For flags, two explanations remain untested: the rendered-image domain, and a flag's look being arbitrary relative to its meaning. **Method lesson:** group-vs-group RSA needs sets matched for spread; earlier group comparisons (H-028 included) did not do this.

### Step 6b · The early dip (dense checkpoints)
- **Plain words:** in the first ~64 training steps, the internal layers scramble the structure the random network had, before the word embeddings change at all. That's why models first get *less* alike. This holds in Pythia (2 sizes) and OLMo.
- **Stages in Pythia:**
  1. a common direction grows (steps 8–32);
  2. the inherited geometry breaks (32–64, minimum at 64);
  3. shared structure builds (128–1000, xfam 0.26 → 0.75) while the embedding is still at 0.92–0.97 to its random init.
- **H-026 refuted:** the idea that convergence is built on a near-random embedding failed on OLMo. By step 10k, OLMo is 0.89 aligned and its embedding has already moved (0.59). OLMo's checkpoints jump from 300 to 10k, so the order within that gap is unknown.

### Step 6 · Convergence over training (H-019, replicated)

| | init | early dip | by ~6% | end |
|---|---|---|---|---|
| Pythia-410M | 0.33 | 0.26 | 0.86 | 0.90 |
| OLMo-1B | 0.35 | 0.31 | 0.89 (0.5%) | 0.92 |

- Sense separation appears before translation in both runs.

### Step 7 · Affect words (H-021, confirmed on held-out)
- Pleasantness probe on unseen words: 0.69–0.77 in all trained models (random ≈ 0). Arousal is weakest.
- Cross-model RSA 0.74–0.85, of which the human 3-D space explains almost nothing.

---


### Step 8c · Spatial relations across vision and language (G3 dropped; G3b / H-033 confirmed on held-out pairs)
- **G3 (first scenes, H-032 dropped):** fixed-layout drawings of object pairs in 8 relations. Trained vision encoders did no better than raw pixels on any measure, because the layout itself was a pixel feature. A retrieval measure (leave-one-relation-out) turned out biased below chance by design and was retired. Diagnosis: insufficient discriminating power of the stimuli, not absence of structure.
- **G3b (redesigned):** random scale, absolute position, background colour and a distractor icon; pixels then carry the layout kind at chance (0.29–0.34 on 4 kinds).
  - Image-only encoders (DINOv2, supervised ViT) decode the layout kind at 0.71 and contact vs gap at ~0.9.
  - **Functional (leave-two-relations-out 2v2, chance 0.5):** a ridge map from vision to each LM's sentence states, fit on 6 relations, ranks the 2 held-out ones correctly 0.84 of the time on unseen object pairs, vs 0.57–0.60 for pixels, 0.62 for a random ViT, and 0.68 when the target is a random-init LM. CLIP 0.92. LM→vision is weaker (0.55–0.70) but ordered the same way.
  - **Role binding** (above vs below, on vs under: same layout kind, swapped roles) is at chance for every source.
- **Limits:** 4 coarse layout kinds; no intervention, so "the vision model uses this" is not shown; same models as explore.
## Diagnoses of failures this phase
- **G3 relation scenes:** pixel layout made every encoder look alike (insufficient discriminating power), and the retrieval measure was biased below chance. Both fixed in G3b, with the definitions changed openly before any G3b data.
- **Rule screen at exactly 50%:** a label-preference bias. Fixed with calibrated AUROC (definition change, logged).
- **Transplant of multi-token labels:** the rule rides on the first sub-token.
- **Formation RDM vs random init:** the measure tracked input text, not structure (insufficient sensitivity).
- **Infrastructure:**
  - The cloud worker died once overnight, losing about 4 h.
  - The Mac worker once started without its Python environment.
  - A variable-shadowing bug broke one view file.
  - All three were fixed at the cause. No result was affected (re-runs were bit-identical).
  - 14 Dec: a cloud container restart killed a long run, and a git merge conflict crashed the Mac worker. Long jobs now run only on the Mac worker, which you start from Terminal (D-037, D-038). No result was affected.

## Most surprising
- The early dip in training: models first move *away* from other models, then converge.
- How little of the shared affect-word geometry is affect.
- In-context rules are consulted at the last moment, not compiled. Label assignments then transplant across families almost perfectly.
- The rule code tracks how the rule's *wording* changed, not what it computes. Two rules that compute the same thing but were reworded differently share less than two rules that compute different things but were reworded the same way (H-051).
- One narrow window of attention, at about the same relative depth in three families, carries a rule into the question (4 of 5 models); everything before and after it can be swapped with no effect.

## Next phase: shared vs system-specific organisation (D-039; adjusted by your second message, D-041)
- Literature: **`docs/literature_next_phase.md`**. Gröger et al. (ICML 2026) and Sun et al. (EMNLP 2025) were added and verified.
- Picture and plan: **`docs/next_phase_picture.md`**, revised for D-041.

**The headline is provisional.** In the cells we could test, related functions sit in different component/depth arrangements. This is *not* established as a general "what converges more than how" principle. The exact counts:
- SC-2: 5/8 eligible cells by the pre-registered text (6/8 by the scorer, a discrepancy that is flagged), from 2 of 3 eligible families. Ineligible: Pythia-1.4B, SmolLM-360M, Qwen-0.5B maxmin, OLMo maxmin.
- SC-3: Qwen only, 3 eligible cells, after two post-look design amendments.
- All results come from 2 rules at ≤ 3B parameters.
- We have not yet shown that the high-level function is equivalent across the models compared.

**Revised order:**
1. geometry recalibration (**done**: H-027 and H-028 survive; H-033 downgraded to alive);
2. rule-content factorial (what the H-057/H-060 code tracks: function, procedure, interpretation, wording or output space; Todd et al. as reference). **First results, RF-1 and RF-1b:**
   - A "first → second" code moves max/min answers by operand position in all 4 models; **confirmed on held-out items (H-070; 3/3 eligible models, 2 families; OLMo ineligible)**. The max/min code moves first/second answers by size. Each code keeps its own selection criterion when moved into the other rule, so the codes are not output-space codes. (A shared readout stage is *not* shown; see 15 December.)
   - The procedure factor is still open: small models fail max/min rules worded through a reversed concept ("a + b minus the smaller…").
   - In Qwen, the max/min code switches procedural wordings strongly, but not the reverse. A dose test traced this to differential *sensitivity* along a shared direction (H-069 refuted).
   - Some models partly read "first/second" as "smaller/larger".
3. competence-controlled necessity + sufficiency comparison of *matched* functions;
4. shared/specific decomposition as a pilot (reliability and held-out relevance of residuals);
5. COM-1 revisited against Ramesh & Li (last-token / receiver-relevant positions, replace vs add, same- vs cross-family);
6. optional error probing (encoded / externally decodable / self-monitoring; Sun et al.);
7. seeds over training;
8. reorganisation.

The reorganisation criteria now separate three kinds of novelty: functional, representational and causal. Out-of-span is sufficient, not necessary. Persistence through weights is kept apart from external memory and retained state.

**Not now:** large-scale training, crosscoder/USAE, 7–8B scaling.

**GC-1 result (audit, 14 Dec).** The vision–language claims we hold survive permutation null-calibration (Gröger et al.):
- **H-027 (objects):** survives on rank similarity, partial similarity, CKA, nearest-neighbour overlap and a many-images-to-one-word measure. Holm-corrected, 10/10 cells on both splits.
- **H-028 (flags):** survives. Flag–name agreement is small (calibrated 0.08 vs 0.38 for objects); CLIP recovers more (0.17–0.20).
- **H-056:** the refutation stands.
- **H-033 (spatial relation kinds) did not survive.** By the pre-registered calibrated rule it is downgraded to *alive*: only 1/16 cells are significant after Holm correction.
  - Every image-only cell still beats the relabelling null uncorrected, and the calibrated effect is far above pixel and random-network floors (0.42 vs ≤ 0.08).
  - With only 8 relations, a random relabelling often scores 0.70–0.75, not 0.5, so per-cell evidence is weak. The original "chance 0.5" was the wrong reference.
  - A test with more relation kinds would settle it.
- Raw CKA was the inflated metric: chance pairings already score about 0.6 with 40 items. Calibrated, it is still significant.
- Vision–language agreement is about half the agreement between two LMs, or between two vision models, on the same items.
- This is an audit of already-seen test data, not a new confirmation. Small concept sets and model scale remain untested.

## What I'd explore next (Phase 2 list; see the section above for the next phase)
1. **Scale and the read-in.** Qwen 0.5B and 1.5B read the rule in through one narrow window; Qwen 3B spreads it out. Is that a scale trend? This needs more sizes in one family (Pythia needs its own hook names; SmolLM-360M follows too few rules).
2. **What the post-read-in MLPs do.** They are needed in every model. Do they turn the textual contrast into the operation? A test: patch only those MLP outputs from a rule worded the same way but computing something else, and see whether the answer follows the wording or the computation.
3. **Computational transfer is still not shown.** Every transfer so far carries "which contrast applies", and the receiver computes with operations it already has. A real test needs an operation the receiver doesn't know.
4. **C3, persistence and loss:** latent injections don't persist (A-persist); does anything integrate between models beyond a text relay?
5. **Vision follow-up:** done as G5/G5b (agreement tracks how spread out a class set is, not convention). Next is role binding (VR-1a, queued).
6. **Emergence:** not testable with the formation worlds (D-022), because every model solves the concatenated text. It needs a task no single model can do even with all the text.
7. **Nature vs convention** (dropped as H-016): only worth retesting with about 20+ categories per side.

## Ask-list
- **B6 (consensus-space training)** still needs cloud GPU budget (≈ $70–120 pilot, docs/b6_proposal.md). Nothing is spent.
- Nothing else needs money or your accounts. All models used are ungated.

## Where to look
- **Dashboard:** plain-language hypothesis board, progress and notes.
- **Lab UI** (`ui/start.sh`): Atlas views `rule_locus`, `rule_transplant`, `layer_matrix_bank_v1`, `convergence`, `p2_convergence_olmo`.
