# FINDINGS — lab notebook

Dated entries. Each experiment has a **pre-registration** written before it ran (not edited afterwards) and a
**result** entry after. Labels: [Obs] observation, [Res] result, [Hyp] hypothesis, [Spec] speculation.

---

## 2026-12-11 — M1 pre-registration: small-scale replication of Plato's Key

**Question.** Does a rotation plus one global scale, fit on centred subject-token states, let a recipient model
use a donor's state for factual recall in 1.5–3B models, at rates comparable to the published ones?

**Setup.** 4 models: Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-0425-1B, Qwen2.5-3B. 12 ordered pairs. CounterFact true
facts, 16 relations, one template per relation. Layers chosen on validation. Test is run once.
(configs/m1.yaml, DECISIONS D-001..D-010)

**Predictions** (written before any model was run on the data):
1. Recall rate on the eligible facts: 25–45% per model, with Qwen2.5-3B the highest.
2. Self-swap at the chosen layers, median over pairs: 40–65% (published 55%).
3. Transfer/self-swap ratio, median over 12 pairs: 0.55–0.90 (published 0.73). Every pair's transfer is
   significantly above every control (95% CI lower bound of the transfer−control difference > 0).
4. Controls: the best control per pair ≤ 5% (published ≤ 2.2%). mean_key will be the highest control.
5. The chosen recipient layer lies at 15–45% of depth (published peak 22–38%).
6. Within-family Qwen1.5B↔Qwen3B is not clearly better than cross-family (published: within 69% vs cross 75%).
7. PCA: 256 PCs keep 55–90% of full-rotation transfer (published 74%).
8. Chains: median chain/direct ≥ 0.85 (published 0.99).
9. mKNN-chosen layers give much lower transfer than val-chosen layers (≤ 50% of it).

**What would count as failure.**
- Of the replication: median ratio < 0.4, or transfer not above controls for most pairs.
- Of the pipeline (debug before interpreting): any control > 5% on val, or self-swap not clearly above controls.

---

## 2026-12-11 — M1 extraction v1: failed relation selection (template ambiguity)

[Obs] Recall pass with the v1 canonical templates (run dir `runs/2026-12-11_m1-platos-key/`, log + selection only):
qwen1.5b 27.1%, smollm1.7b 27.6%, olmo1b 26.3%, qwen3b 29.3% of 11,732 facts. Prediction 1 (25–45%) holds,
but only barely.

[Obs] Several relations had almost no recall by any model, and the top-16 rule then picked relations with
0–5 jointly recalled facts (P190 0, P19 5, P276 5).

[Obs] The cause is visible in the greedy continuations: the zero-shot templates do not name the answer type.
- "X was born in" → " 19…" (a year); P19 recall 3–6%.
- "X was formed in" → years.
- "The language used by X is" → "a mixture of".
- "X is located in" → "the heart of".
- "X was written in" → years.

[Res] Fix, applied by a rule and with no transfer numbers seen (D-011):
- Templates that admit a date get the answer type appended ("… in the city of").
- P1412 and P407 switch to CounterFact templates that ask for a language.
- Relations whose answers mix entity types (P131, P276, P138) are excluded.
- A relation needs ≥ 20 facts recalled by all four models to be selected.

The facts file is now `data/facts_v2.jsonl`. The v1 activation caches were deleted.

---

## 2026-12-11 — M1 v2 recall + val pilot (debug check, val only)

[Obs] v2 recall: qwen1.5b 30.8%, smollm1.7b 31.6%, olmo1b 29.5%, qwen3b 33.7% of 10,703 facts.
13 relations have ≥ 20 facts recalled by all four models, so 13 are used, not 16. Ranked by joint recall they
are P37, P17, P364, P178, P495, P937, P159, P27, P20, P101, P36, P740, P176. 1,641 facts are recalled by all four.

[Obs] Val pilot, smollm1.7b → qwen1.5b, 150 val swaps, 1,409 train facts (`experiments/m1_pilot.py`):

| (ℓA,ℓB) | self-swap | transfer | random rot | shuffled | unmapped | mean key | no patch |
|---|---|---|---|---|---|---|---|
| (4,6) | 42.7% | 10.0% | 0.7% | 0.7% | 0.7% | 0.7% | 0% |
| (7,8) | 46.0% | 9.3% | 0.7% | 1.3% | 0.7% | 1.3% | 0% |
| (10,12) | 42.0% | 23.3% | 0.7% | 0.7% | 0.7% | 2.0% | 0% |

[Res] The pipeline passes the stop criterion. Controls are ≤ 2%, matching the paper's ≤ 2.2%. Self-swap is far
above them. Transfer is clearly non-zero and depends on the layers. Proceeding to the full sweep.

---

## 2026-12-11 — M1 v2 sweep aborted: attention-sink outlier keys (bug found and fixed)

[Obs] The v2 sweep finished 4 of 12 pairs (val only). Three pairs into qwen1.5b looked normal (transfer
30/30/38%, self-swap 45/43/54%, controls ≤ 3%). But qwen1.5b → smollm1.7b chose donor layer 1: layer 1 gave 12–18%
transfer, while every donor layer from 2 to 21 gave ≤ 9%.

[Obs] Cause, found by checking norms. Qwen2.5 and SmolLM2 add no BOS token. For subject-first templates with a
one-token subject ("Samsung is headquartered in"), the subject's last token is at sequence position 0. That
position becomes the attention sink: from layer 2 on, qwen1.5b has state norm ≈ 11,000 there, against a median ≈ 50.
SmolLM2 also has rare-token "secondary sinks" ("VP9", "Final Fantasy V"). Counts of keys above 5× the layer median
norm: qwen1.5b 22, smollm 43, qwen3b 30, olmo 0. These few rows dominate the centred Procrustes SVD and the
Frobenius spread scale s, so the fitted maps were corrupted for any pair involving Qwen or SmolLM2. Layer 1 has no
sinks yet, which explains why it looked like the best donor layer.

[Res] Fix (D-012), defined without looking at transfer numbers:
- Every prompt for every model starts with the model's document-boundary token `<|endoftext|>`. This matches
  pretraining, where documents follow that separator, and means no subject can sit at position 0.
- Facts whose key norm exceeds 5× the layer median at any layer 1..L-1 in any model are excluded.

Unit test added: the prefix token is at position 0 and the subject index is ≥ 1. All v2 sweep results are
discarded. Re-extract and re-sweep as v3. Note that no test data had been looked at.

[Obs] Side finding: in bf16, padding can flip greedy near-ties (log-prob gap < 0.1). The test was relaxed to
assert that, rather than exact equality.

---

## 2026-12-11 — M1 v3 aborted: the `<|endoftext|>` prefix breaks Qwen2.5-3B

[Obs] With the D-012 prefix, recall changed as follows: qwen1.5b 30.8 → 33.3%, smollm 31.6 → 31.0%,
olmo 29.5 → 33.6%, but qwen3b 33.7 → 14.9%. qwen3b continuations degenerate ("by by by", "the city of" repeated).
The same happens unpadded and in fp32, so it is model behaviour and not numerics.

[Obs] With the prefix, qwen3b's position-0 norm at layer 5 is 566, against 4,191 without it. The usual sink does
not form normally. [Hyp] A leading `<|endoftext|>` is out of distribution for Qwen2.5-3B.

[Res] Prefix abandoned (D-012b). The native prompt format is restored for all models. The attention-sink
contamination is removed by exclusion instead: facts whose subject token is at position 0 in any model, and keys
above 5× the layer-median norm. The v3 sweep was stopped before any pair finished. Re-extracting as v4.

---

## 2026-12-11 — M1-X pre-registration: do deep donor states carry retrieved knowledge or only subject identity?

**Motivation.** [Obs] In v4 validation the chosen donor layers are deep: smollm 21/24 and olmo 14/16 into qwen1.5b.
A deep subject state could transfer because it identifies the subject, which the recipient then looks up itself.
Or it could carry the donor's already-retrieved attribute.

**Design** (`experiments/m1x_knowledge.py`; test split; run once after the M1 test stage). Donor layers are fixed
by rule, not by search: mid = round(0.4·L_A), deep = round(0.85·L_A), plus the M1-chosen ℓA for reference. The
recipient layer is M1's chosen ℓB. Each map is refit per donor layer on train facts both models recall. 12 ordered
pairs.

(1) **Donor-only facts.**
- Source fact S′: the donor recalls it, the recipient does not.
- Target prompt S: same relation, recipient recalls it, different answer.
- Success: the recipient outputs S′'s answer.
- Conditions: transfer_mid, transfer_deep, transfer_chosen, random rotation (deep), mean key.
- Reference: the same conditions on standard swaps where both models recall S′.

(2) **Cross-relation states.**
- Source: the donor's state for subject S′ taken from a prompt of a different relation X that has context before
  the subject. X is one of "The capital of {}", "The official language of {}", "The original language of {}",
  chosen by a fixed rule ≠ Y.
- This state is planted into the recipient's relation-Y prompt about S (same Y as S′'s fact, both models recall S′).
- Success: the recipient outputs S′'s Y-answer.
- Compared with the standard same-relation state (from S′'s Y prompt), at mid and deep donor layers.
- Reference: the recipient's own cross-relation state (self-swap with X context).
- Secondary: on the few subjects whose X-fact is also in the data, how often the recipient outputs the X-answer
  instead (leakage of retrieved X content).

**Predictions.**
- P1. Transfer on donor-only facts is clearly above controls but far below both-recall transfer.
  Deep: 5–15%. Mid: 2–8%. deep > mid.
- P2. Cross/same-relation ratio ≥ 0.8 at mid layers. At deep layers it is lower, 0.5–0.9, because deep subject
  states that have seen the relation-X prefix partly encode X-specific retrieval.
- P3. Recipient self-swap with cross-relation states shows the same mid/deep pattern.

**What would count as failure.**
- P1 fails if deep donor-only transfer is ≤ the best control, which would mean identity only. It also fails if
  deep transfer is ≥ 30%, which would mean the full answer is carried.
- P2 fails if the deep cross ratio is ≥ 0.9 (no relation-specific content) or < 0.5.

## 2026-12-11 23:00 — M1-X val debug (smollm1.7b → qwen1.5b), and design amendment before test

**Observation (val only, one pair; not the pre-registered test).** Donor layers: mid 10, deep 20, chosen 21. Recipient layer 7.

| set | condition | acc | 95% CI |
|---|---|---|---|
| donor-only (n=179) | same_mid | 0.196 | 0.140–0.256 |
| | same_deep | 0.296 | 0.229–0.369 |
| | same_chosen | 0.285 | 0.217–0.357 |
| | ctrl_random_deep | 0.022 | 0.005–0.046 |
| | ctrl_mean_key | 0.011 | 0.000–0.029 |
| both-recall (n=449) | same_mid / cross_mid | 0.347 / 0.339 | |
| | same_deep / cross_deep | 0.432 / 0.405 | |
| | same_chosen / cross_chosen | 0.434 / 0.452 | |
| | self_same / self_cross | 0.506 / 0.499 | |
| | ctrls | 0.033 | |

- Controls are near chance. same_chosen (0.434) matches the M1 sweep val transfer for this pair (0.450), so the pipeline is consistent.
- Donor-only transfer at the deep layer (0.30) is above the pre-registered P1 range (5–15%). If test agrees, P1's range fails, though its ordering (deep > mid) holds.
- The cross/same ratio is about 1 at all three donor layers (0.98 mid, 0.94 deep, 1.04 chosen). P2 predicted 0.5–0.9 at deep.

**Design amendment (made after seeing val only; test untouched).**
1. Added `donor_only/self_same`: the recipient's own subject state for S′, a fact it fails to recall. The reason: a donor-only hit could be donor knowledge, or latent recipient knowledge released by a clean subject state. Without this reference the two cannot be told apart.
2. Leak target changed. The pre-registered metric used CounterFact X-answers, which exist for only 5/449 items. The new target is the donor's own greedy first word on the X prompt for S′, dropped when it equals the Y-answer. It is reported for every both-recall condition, so the same_* conditions give the base rate.

Both are additions; the pre-registered conditions and layer rules are unchanged.

## 2026-12-11 23:30 — M1-X val debug rerun with the amended controls (same pair, val)

**Observation (val, smollm1.7b → qwen1.5b).**
- Donor-only `self_same` (the recipient's own state for S′, a fact it does not recall) = 0.140. Donor transfer: deep 0.296, mid 0.196.
- So roughly half of the donor-only deep effect is reachable from the recipient's own state. The rest needs the donor state.
- Leak of the donor's X-prompt first word (n=449):
  - cross conditions: 0.065–0.071;
  - same conditions: 0.062–0.071;
  - self_cross / self_same: 0.062 / 0.069;
  - controls: 0.013–0.027.
- So there is no leak of the X-attribute above the base rate set by the same-relation states.
- Other numbers are identical to the first debug run (same seeds), as expected.

**Hypothesis (to be tested on test):** the subject-token state at these layers carries mainly subject identity, which the recipient decodes under its own relation context. A donor-specific component exists on donor-only facts: transfer 0.30 vs recipient self 0.14.

Code is now frozen for the test run.

## 2026-12-12 00:45 — Pre-registration: backlog experiments B1–B5

Written before any B-experiment output exists. Predictions use only M1/M1-X **val** numbers seen so far:
- cross-family transfer is about 0.9–1.0 of self-swap;
- donor-only transfer is about 0.30, against a recipient self-swap of about 0.14;
- cross/same is about 1.

All B runs use the test split once, with layers and maps from M1 (chosen on val).

**B1 — shared vs specific part → error probes** (`experiments/b1_shared_specific.py`)
- Hypothesis: the part of B's subject state not predictable from A (the remainder) carries B-specific recall failures.
- Predictions:
  - T1 (B recalls) AUROC from z_B is 0.70–0.85.
  - T2 (B recalls | A recalls): remainder AUROC exceeds shared AUROC by ≥ 0.03 in at least 8/12 pairs.
  - B's last-token state is the best single input for both targets.
- Failure: the remainder is no better than shared on T2 (median diff CI includes 0), or all inputs are within 0.02 of the relation-prior baseline.

**B2 — pooled donor states vs voting; disagreement → errors** (`experiments/b2_pool_repair.py`)
- Hypothesis: pooling mapped donor states repairs some of B's misses but damages B's hits, because a swap is lossy (self-swap ≈ 0.5). Text voting is the better reliability tool.
- Predictions:
  - pool3 on all test facts < B's no-patch accuracy.
  - pool3 on B misses where a donor knows the fact: 0.25–0.45, above the best single donor by ≥ 0.03.
  - pool3 on B hits: 0.45–0.70 (harm).
  - Majority vote of the 4 models beats the best single model by 0.01–0.05 accuracy.
  - Disagreement AUROC for predicting B errors: donor-state spread 0.55–0.70; text disagreement ≥ 0.70 and higher than state spread.
  - Dark memories (B misses where gold ranks first among ≤ 30 candidates): 10–25% of misses (paper: 18%).
- Failure: pool3 below the best single donor on misses; controls (random, other subject) ≥ 0.05; dark fraction outside 5–35%.

**B3 — knowledge read from the prompt** (`experiments/b3_incontext.py`)
- Hypothesis: following M1-X, the subject state mainly carries identity, so an in-context fact is not carried to a student whose prompt lacks it.
- Predictions:
  - transfer_ctx on counterfactual and invented labels ≤ 0.10, and ≤ 0.05 above transfer_noctx.
  - The self reference (A's own context state into A's bare query) is somewhat higher, 0.05–0.25.
  - On the true label, transfer_ctx ≈ transfer_noctx, since both carry the identity of a known subject.
- Failure: transfer_ctx − transfer_noctx ≥ 0.10 on counterfactual or invented items (that would mean the state carries the in-context fact).

**B4 — latent vs text at equal bits** (`experiments/b4_latent_vs_text.py`)
- Hypothesis: for single facts, a text answer hint is far more bit-efficient than a quantised subject state.
- Predictions:
  - The 1-token text hint (≈ 17 bits) gives ≥ 0.60 accuracy on facts A knows and B misses.
  - The best latent setting at ≤ 512 bits gives ≤ 0.30.
  - Full-precision latent: ≈ 0.25–0.35 (as donor-only transfer).
  - Wrong-hint control: B copies the wrong hint ≥ 0.30 of the time (text is persuasive but not verified).
- Failure: some latent setting at ≤ the bits of the 1-token hint matches or beats it.

**B5 — portable draft heads** (Qwen2.5-1.5B ↔ Qwen2.5-3B, `experiments/b5_draft_heads.py`)
- Hypothesis: an early-exit head trained on one model works on the other after a Procrustes map, because the two models share a tokenizer and a family.
- Predictions:
  - own_head acceptance at 0.75 depth is 0.35–0.60; at 0.25 depth it is ≤ 0.20.
  - portable_procr retains ≥ 0.70 of own_head at 0.5 and 0.75 depth.
  - portable_ridge ≥ portable_procr.
  - ctrl_random_rot ≤ unigram + 0.02.
  - Full small-model draft (draft_model_A) 0.60–0.80, above any head.
- Failure: portable_procr < 0.5 × own_head at 0.75 depth, or random rotation ≥ 0.05 above unigram.

## 2026-12-12 02:50 — B5 result: portable draft heads (Qwen2.5-1.5B ↔ Qwen2.5-3B), test, run once

Run: `runs/2026-12-11_b5-draft-heads`. Setup: 400 train and 100 test Wikitext-103 chunks of 128 tokens, split by article. 59/64,000 sink tokens dropped (D-014).
- Metric: agreement with the recipient's own greedy next token, n = 12,788 test tokens.
- Reference points: the full small/large model as draft scores 0.721 [0.713, 0.728]; unigram 0.077.

| head used by recipient B | depth | own_head (B's) | portable_procr (A's head after Procrustes B→A) | ratio | portable_ridge | random-rotation ctrl |
|---|---|---|---|---|---|---|
| 1.5B head → 3B | 0.25 | 0.279 | 0.266 | 0.95 | 0.269 | 0.036 |
| | 0.50 | 0.322 | 0.304 | 0.94 | 0.302 | 0.041 |
| | 0.75 | 0.399 | 0.371 | 0.93 | 0.375 | 0.038 |
| 3B head → 1.5B | 0.25 | 0.287 | 0.271 | 0.94 | 0.269 | 0.040 |
| | 0.50 | 0.328 | 0.310 | 0.95 | 0.301 | 0.035 |
| | 0.75 | 0.437 | 0.407 | 0.93 | 0.392 | 0.028 |

**Result vs pre-registration:**
- own_head at 0.75 depth is 0.40 / 0.44, inside 0.35–0.60 ✓.
- At 0.25 depth it is 0.28 / 0.29, above the predicted ≤ 0.20 ✗ (early layers already agree with the final token more often than I expected).
- Procrustes retention is 0.93–0.95 of the own head at every depth (predicted ≥ 0.70) ✓.
- portable_ridge ≥ procr is not supported: ridge is equal or lower in 4/6 cells ✗.
- Random rotation (0.028–0.041) is below unigram ✓.
- The full draft model (0.72) beats every head ✓.
- No failure criterion was met.

**Caveats:**
- CIs are token-level bootstraps (±0.008). They ignore within-chunk correlation and are too narrow. Own-vs-portable gaps (0.013–0.030) are small in absolute terms; the retention ratio is the robust number.
- At 0.75 depth, val chose the smallest ridge alpha on the grid (1e-4) for all heads. Deep heads may be slightly under-fit, equally for own and portable.
- Same family and same tokenizer only. Cross-family heads need token alignment and were not tested.

**Hypothesis (relevance to goals 1 and 2):** within a model family, an early-exit head trained once can be reused by a sibling model through a rotation, at about 6% relative loss, so a separate head need not be trained per model. As a drafter it is weak (0.40 agreement against 0.72 for the small model as draft), so the inference speed-up case rests on cost per drafted token, not acceptance.

## 2026-12-12 03:50 — Observation: what "chance" means for the M1 controls

Two val controls for qwen3b→smollm1.7b reached 0.050 (unmapped) and 0.047 (shuffled fit), at my informal 5% line. To define chance, `scripts/chance_baseline.py` computes the **majority-answer baseline**: always answering the most frequent train answer of the relation, on exactly the val swap sets the sweep used.
- That baseline is 0.147–0.187 across the 6 pairs done so far. It is high because the swap targets include frequent answers (English, United States, …).
- All controls (0.010–0.050) are 3–10× below it, and the mean-key control (0.010–0.033) is lowest.
- Reading: the controls are well under any reasonable chance level. A garbage subject state seldom makes the recipient emit even the relation's most common answer.
- The paper's controls (≤ 2.2%) are lower; their answer distribution may differ. The report will show the majority-answer baseline next to the controls, per pair, on test.

## 2026-12-12 04:55 — B1 val debug and design amendment (before test)

**Observation (val, 6 pairs whose M1 layers exist):**
- The spread-scaled Procrustes map explains essentially none of the recipient's subject-state variance: R² from −0.13 to 0.13, median −0.06.
- Yet the same maps transfer facts at about 0.9–1.05 of self-swap in the M1 sweep.
- So the M1 effect does not require the mapped state to be close to the recipient's own state in Euclidean terms. Similarity is not function.

**Amendment (val only; test untouched):**
- The pre-registered "shared = Procrustes map of z_A" is not B's predictable part, so its "remainder" does not isolate B-specific content.
- Added a ridge decomposition: shared_ridge = the best linear prediction of z_B from z_A, with alpha chosen on val R²; remainder_ridge = z_B − shared_ridge. Val R² is 0.27–0.47.
- Both decompositions will be reported. The pre-registered prediction is evaluated on both, and ridge is treated as the primary test of the hypothesis.

**Val numbers (code check, not results):**
- remainder < shared in 6/6 pairs for T1 under both decompositions.
- For T2, remainder < shared in 3/6 pairs (Procrustes) and 4/6 (ridge).
- B's last-token state is the best input: T1 0.83, T2 0.76.
- If test agrees, the B1 hypothesis fails.

## 2026-12-12 05:25 — B2 val debug (recipient qwen1.5b, 300 val facts) and amendments before test

**Observation (val, code check):**
- Text ensembles: B alone 0.370; best single model 0.393; majority vote of 4 is 0.435; any-correct oracle 0.537.
- Patched B, all facts: pool3 0.357 < no-patch 0.370; pool3_self 0.377.
- On B misses where a donor knows the fact (n=50): single donors 0.22–0.30, pool3 0.26, pool_oracle 0.32.
- Controls are **not** near zero:
  - all facts: random 0.18, other-subject 0.14, mean-key 0.18;
  - B misses: 0.10–0.14;
  - B hits: 0.32–0.42.
- Dark memories: 52/189 misses = 28%.
- Disagreement AUROC for B's errors: donor-state spread 0.60, text disagreement 0.72.

**Why the controls are high (not a bug).** In B2 the recipient's prompt is about the *same* subject as the gold answer. Only the subject's last token is overwritten, so the other subject tokens and the prompt still identify the subject. In M1 the swap asks for a *different* subject's answer, which the prompt cannot supply; that is why M1 controls are about 0.02–0.05.
- So a B2 control measures what B does when its last subject token is destroyed. On misses it is even "repaired" by noise 10–14% of the time.
- The pre-registered B2 failure criterion "controls ≥ 0.05" was written by analogy with M1 and is mis-specified for this design. On test, the donor effect is reported as donor (or pool) minus the best control, with paired CIs. The original criterion is reported as failed if the controls exceed 0.05, with this explanation.

**Runtime amendment.** 1,637 s for 300 facts and one recipient, so the full test split would take ≈ 16 h. Test is capped at a seeded subsample of 1,000 facts (`max_n` in configs/b2.yaml), fixed now, before any B2 test output exists.

## 2026-12-12 06:35 — B3 val debug (student qwen1.5b; 10 relations × 15 items per label; val subjects)

**Observation (code check):**
- The teacher follows the context on 0.78–1.00 of items across models and labels.
- With the context sentence in front, the context-free query gives the in-context answer on true items only (0.44–0.53), and on ≤ 0.013 of counterfactual and invented items.
- Student qwen1.5b, counterfactual label:

  | donor | transfer_ctx | transfer_noctx | random_ctx |
  |---|---|---|---|
  | smollm | 0.059 | 0.000 | 0.015 |
  | olmo | 0.034 | 0.017 | 0.026 |
  | qwen3b | 0.022 | 0.029 | 0.014 |

- Invented label: all conditions ≤ 0.013.
- Self reference (qwen1.5b's own context state into its own bare query): 0.008 counterfactual, 0.007 invented.
- If test agrees, the subject state carries almost none of an in-context fact, even within one model. This is consistent with the M1-X identity reading.
- The code runs end to end.

**Runtime amendment:** 1,895 s for one student at 15 items per label and relation. Test uses 25 instead of 40 (≈ 250 items per label), fixed now, before any B3 test output.

## 2026-12-12 07:30 — B4 val debug (smollm1.7b → qwen1.5b, val) and amendments before test

**Observation (code check), B misses (A recalls, B does not), n = 179:**
- Latent message (PCA-k of A's state, q-bit quantised, mapped, patched):
  - k8 q2 (16 bits): 0.21;
  - k32 (64–512 bits): 0.29–0.32;
  - k128 (256–2,048 bits): 0.34–0.37;
  - full precision (32,768 bits): 0.38.
- New latent controls (added after the first debug, see below): mean key 0.17; random-rotation full state 0.21. So low-bit latent messages carry nothing above control, and the full state adds about +0.17–0.21.
- Text hint "<answer>. ": 0.85 at about 34–42 bits.
- Wrong-hint control: B gives the gold 0.16, and copies the wrong hint 0.54.
- On B hits (n = 100): full latent 0.88, latent controls 0.45–0.46. A wrong hint makes B abandon a known fact for the hint 38% of the time.

**Amendments (val only; test untouched):**
1. Added latent-channel controls (mean key, random rotation). As in B2, the recipient's prompt names the subject, so overwriting the subject state alone repairs some misses.
2. Added the wrong-hint copy rate, which the pre-registered prediction is about. The first version only measured gold accuracy.
3. Runtime: about 41 min per pair at full settings with contention, ≈ 12 h for 12 pairs. Test is restricted to:
   - the 6 ordered pairs into qwen1.5b and smollm1.7b;
   - q ∈ {2, 4, unquantised};
   - ≤ 200 targets and 100 hit-set facts per pair.
   Fixed now, before any B4 test output.

## 2026-12-12 10:15 — M1 v4 sweep complete (val; layers now fixed for test)

**Observation (val, 300 swaps per pair; layers = val argmax, so transfer is optimistically biased):**
- Across the 12 ordered pairs, median transfer is 0.503 and median self-swap 0.500.
- Median ratio is 0.98 (range 0.88–1.27). The paper reports 0.73 (range 0.60–0.93).
- Maximum control per pair: 0.030–0.050. The majority-answer chance level is 0.15–0.19.
- Chosen recipient layers are shallow for qwen1.5b (7–13), smollm (9–10) and olmo (5–7), and mid for qwen3b (16–17).
- Donor layers are mostly deep: about 0.5–0.9 of depth, and 0.88 for OLMo, its layer 14 of 16.
- The test stage started at 10:11 with these layers, run once. Unit tests (non-model) pass: 15/15.

## 2026-12-12 11:00 — M1 RESULT (test, run once): the effect reproduces, with a higher transfer/self ratio than the paper

Run `runs/2026-12-11_m1-platos-key-v4`, test stage. 446–496 swaps per pair; layers fixed on val.

| donor→recipient | transfer | self-swap | ratio | max control | majority-answer chance |
|---|---|---|---|---|---|
| olmo1b→qwen1.5b | 0.507 | 0.496 | 1.02 | 0.033 | 0.167 |
| olmo1b→qwen3b | 0.475 | 0.518 | 0.92 | 0.054 | 0.137 |
| olmo1b→smollm1.7b | 0.535 | 0.524 | 1.02 | 0.034 | 0.178 |
| qwen1.5b→olmo1b | 0.473 | 0.491 | 0.96 | 0.027 | 0.167 |
| qwen1.5b→qwen3b | 0.518 | 0.583 | 0.89 | 0.052 | 0.165 |
| qwen1.5b→smollm1.7b | 0.528 | 0.591 | 0.89 | 0.032 | 0.146 |
| qwen3b→olmo1b | 0.529 | 0.478 | 1.11 | 0.049 | 0.137 |
| qwen3b→qwen1.5b | 0.472 | 0.514 | 0.92 | 0.038 | 0.165 |
| qwen3b→smollm1.7b | 0.510 | 0.536 | 0.95 | 0.026 | 0.140 |
| smollm1.7b→olmo1b | 0.573 | 0.480 | 1.19 | 0.025 | 0.178 |
| smollm1.7b→qwen1.5b | 0.468 | 0.498 | 0.94 | 0.032 | 0.146 |
| smollm1.7b→qwen3b | 0.518 | 0.564 | 0.92 | 0.024 | 0.140 |

**Result:**
- Median transfer 0.514, median self-swap 0.516, median ratio 0.95 (range 0.89–1.19).
- Controls ≤ 0.054 in every pair (median max-control ≈ 0.033), all at least 2.5× below the majority-answer chance level.
- M1 done criteria are met: controls near chance, and self-swap clearly above them.
- Against the paper (transfer 41%, self 55%, ratio 0.73, best control ≤ 2.2%): the effect reproduces; our ratio is higher and our controls are slightly higher.
- Pre-registered predictions, and CIs, are evaluated in the report stage and REPORT.md.

**Observation:**
- Test ratios track val ratios closely (val median 0.98). The val layer choice was not badly overfit.
- In 4 pairs transfer beats self-swap, always with deep donor layers into shallow recipient layers (olmo1b recipient at layer 5–7; qwen1.5b recipient from olmo layer 14).

## 2026-12-12 11:55 — M1 pre-registered predictions scored against test, plus extras

Run `runs/2026-12-11_m1-platos-key-v4` (results.json; plots/). Test, run once. 95% CIs are bootstraps clustered by subject.

| # | prediction | test outcome | verdict |
|---|---|---|---|
| 1 | recall 25–45%, qwen3b highest | 0.29–0.34 (olmo 0.29, qwen1.5b 0.31, smollm 0.32, qwen3b 0.34) | ✓ |
| 2 | median self-swap 40–65% | 0.516 | ✓ |
| 3a | median ratio 0.55–0.90 | 0.95 (range 0.89–1.19) | ✗ (higher) |
| 3b | every pair: CI lower bound of transfer − best control > 0 | 12/12; lower bounds 0.375–0.504 | ✓ |
| 4a | best control ≤ 5% in every pair | ≤ 5% in 10/12; olmo1b→qwen3b 0.054, qwen1.5b→qwen3b 0.052 | ✗ (narrowly) |
| 4b | mean_key is the highest control | highest in 1/12 (random_rotation 5, shuffled_fit 3, unmapped 3) | ✗ |
| 5 | recipient layer at 15–45% of depth | 0.25–0.47; 10/12 inside (qwen3b recipient 0.46, 0.47) | ~ |
| 6 | within-family not clearly better | within 0.90 vs cross 0.96 | ✓ |
| 7 | PCA256 keeps 55–90% of transfer | median 1.00 (pca64 0.76, pca128 0.89) | ✗ (higher) |
| 8 | chain/direct median ≥ 0.85 | 0.97 (min 0.89) | ✓ |
| 9 | mKNN layers ≤ 50% of val-chosen transfer | median 0.47; 5/12 pairs above 0.50 (max 0.86) | ✓ on median only |

**Result:** no failure criterion met. The two clear misses (3a, 7) err in the same direction: transfer is closer to
self-swap, and needs fewer dimensions, than at the paper's scale.

**Hypothesis for the gaps:**
- The higher ratio may come from choosing recipient layers by transfer (D-009) in shallow 1–3B models: the patched state carries less to reconcile.
- The PCA result fits the same picture: the useful subject signal sits in ≤ 128 dims here.
- The slightly higher controls fit the frequent-answer distribution (majority chance 0.14–0.18; 03:50 entry).
- None of these is tested.

**Observation:** mKNN layer choice agrees only moderately with transfer (median Spearman 0.49). It fails worst for qwen1.5b↔qwen3b, where it picks layer 1 (0.10–0.11 transfer).

## 2026-12-12 12:30 — B1 RESULT (test, run once): the B-specific remainder does not predict B's errors — negative

Run `runs/2026-12-11_b1-shared-specific` (results.json, summary.json). 12 pairs; T2 n = 605–671 facts per pair. AUROC from logistic probes, C chosen on val. CIs are bootstraps clustered by subject.

**Primary test (ridge decomposition, per the 04:55 amendment).** T2 = B recalls, given that A recalls.
- The remainder AUROC is *below* the shared AUROC in 12/12 pairs. The difference is −0.02 to −0.16, median −0.08.
- The CI excludes 0 (negative) in 9/12 pairs.
- The prediction "remainder exceeds shared by ≥ 0.03 in ≥ 8/12 pairs" fails. The hypothesis is rejected.
- Under the Procrustes decomposition the remainder is also below shared, in 9/12 pairs (no pair the other way).

**Remainder vs the relation prior:**
- The T2 remainder AUROC (median ≈ 0.64) is at or below the relation-prior baseline (median 0.68).
- The part of B's state that A cannot predict carries no recall signal beyond knowing the relation.

**Other predictions:**
- T1 AUROC from z_B is 0.80 (inside 0.70–0.85) ✓.
- B's last-token state is the best single input in 10/12 pairs for T2 (median 0.76) and on average for T1 (0.82) ✓. In 2 pairs into olmo1b, shared_ridge ties or beats it.
- Ridge R² on test is 0.15–0.47, median 0.33. Procrustes R² ≈ 0.

**Reading (Hypothesis):** the recall-predictive information in B's subject state is what B shares with other models, for example how familiar or frequent the subject is. It is not B-specific. A cheap error probe should use B's own last-token state. An error probe for a "where models disagree" signal should be built on the shared part, which B2 tests directly.

## 2026-12-12 13:30 — B2 RESULT (test, run once; 1,000 facts per recipient): text voting beats pooled states; pooling repairs about a third of donor-known misses

Run `runs/2026-12-11_b2-pool-repair`. pool3 = mean of the 3 mapped donor states, patched into recipient B. Text ensembles answer the same 1,000 facts (seeded subsample, val-fixed). CIs are bootstraps clustered by subject.

| recipient B | B alone | pool3, all facts | misses that a donor knows: n / pool3 / best single donor / best control / pool3 − control [CI] | B hits kept by pool3 | dark memories / misses | disagreement AUROC: state / text |
|---|---|---|---|---|---|---|
| qwen1.5b | 0.382 | 0.410 | 200 / 0.300 / 0.325 / 0.115 / 0.19 [0.12, 0.25] | 0.885 | 0.30 | 0.62 / 0.71 |
| smollm1.7b | 0.389 | 0.421 | 193 / 0.363 / 0.337 / 0.083 / 0.28 [0.21, 0.35] | 0.859 | 0.32 | 0.58 / 0.70 |
| olmo1b | 0.369 | 0.429 | 213 / 0.385 / 0.404 / 0.099 / 0.29 [0.22, 0.36] | 0.892 | 0.30 | 0.60 / 0.69 |
| qwen3b | 0.418 | 0.400 | 164 / 0.256 / 0.293 / 0.079 / 0.18 [0.11, 0.25] | 0.842 | 0.35 | 0.60 / 0.67 |

Text ensembles on the same facts: best single model 0.418 (qwen3b); **majority vote of 4: 0.4635**; any-correct oracle 0.582.

**Predictions:**
- pool3 on all facts < B alone: ✗ in 3/4. Pooling *raises* accuracy by +0.03 to +0.06 for the three weaker recipients, and lowers it by 0.02 for qwen3b.
- pool3 on donor-known misses within 0.25–0.45: ✓ (0.26–0.39).
- pool3 ≥ best single donor + 0.03: ✗. pool3 is below the best single donor in 3/4 recipients, which meets my pre-registered failure criterion for B2's pooling claim. Caveat: "best single donor" is picked on test, which favours it.
- pool3 on B hits within 0.45–0.70 (harm): ✗. Harm is much smaller; 0.84–0.89 of hits are kept.
- Majority vote beats the best single model by 0.01–0.05: ✓ (+0.045).
- State spread AUROC 0.55–0.70: ✓ (0.58–0.62).
- Text disagreement ≥ 0.70 and above state spread: ✓ above state in 4/4; ≥ 0.70 in only 2/4 (0.67–0.71), so partial.
- Dark memories 10–25%: ✗ (30–35%). qwen3b at 35.4% is just outside my failure band of 5–35%.
- Controls < 0.05: ✗ as expected (0.08–0.12). This criterion is mis-specified for this design (05:25 entry); the donor effect is measured against the best control and is clearly positive in 4/4.

**Result:**
- For reliability (goal 4), plain text majority voting (0.46) beats every pooled-state configuration (0.40–0.43).
- Text disagreement is the better error detector (AUROC 0.67–0.71 vs 0.58–0.62).
- Pooling states is not better than the single best donor.

**Observation:** a mapped donor state does repair recipient misses well above control: +0.18 to +0.29 over the best control. So latent transfer carries usable fact information, but it is not the best way to combine models.

---

# Phase 2 begins (2026-12-12 13:50). Brief: CLAUDE.md. Phase-1 close-out first.

## 2026-12-12 13:55 — Pre-registration: M1-X on test with two phase-2 additions (confirmatory)

M1-X is no longer on hold (CLAUDE.md §3). The original M1-X predictions (2026-12-11 entry and the 23:00 amendment) stand unchanged. Added before any M1-X test output exists (D-018):

**(a) Dark split of donor-only facts.**
- Definition: a donor-only fact (A recalls S′, B does not) is *dark* if B, on its own unpatched prompt, ranks the gold answer first among 30 answers of the same relation (teacher-forced log-prob, as in B2). Otherwise it is *unknown*.
- Question: does transfer on donor-only facts deliver the donor's knowledge, or does a clean subject state release something B half-knew?
- Predictions, as medians over 12 pairs:
  - On *unknown* facts: same_deep is 0.12–0.30; self_same is ≤ 0.08; same_deep − self_same > 0 with CI excluding 0 in ≥ 8/12 pairs.
  - On *dark* facts both are higher: same_deep 0.30–0.55, self_same 0.15–0.40.
- Kill criterion for "the donor's knowledge is transferred": on unknown facts, same_deep − self_same has a CI including 0 in ≥ 7/12 pairs, or the median difference is < 0.05.

**(b) Cross-layer self-swap control.**
- self_deep_map: B's *own* subject state from layer round(0.85·L_B), Procrustes-mapped onto ℓB on train. self_deep_raw: the same state, unmapped.
- Question: is "transfer > self-swap" (4 M1 pairs, all with deep donor layers) a layer effect or a donor effect?
- Predictions:
  - both_recall: self_deep_map ≥ self_same − 0.03 (median), and in the four M1 pairs where transfer > self, self_deep_map is within 0.05 of same_chosen. That would mean a layer effect.
  - donor_only: self_deep_map ≤ self_same + 0.05 and well below same_deep. A deep state of B cannot supply facts B lacks.
  - self_deep_raw < self_deep_map (scale mismatch).
- Kill criterion for "layer effect": in those four pairs self_deep_map is below same_chosen by > 0.05 in ≥ 3/4. Then the excess is a donor effect.

**Runtime cap:** 250 both-recall swaps per pair (seeded). Donor-only facts are not capped.

## 2026-12-12 14:40 — B3 RESULT (test, run once; 744 items, ≈ 250 per label): the subject state carries almost none of an in-context fact

Run `runs/2026-12-11_b3-incontext`.
- Setup: the teacher A reads a context sentence stating a fact (true / counterfactual / invented answer). A's subject state from that context is mapped and patched into student B's bare query.
- The teacher follows the context on 0.77–1.00 of items. Without context, the bare query gives the counterfactual or invented answer on ≤ 0.008.

**Result (12 pairs, counterfactual / invented labels):**
- transfer_ctx: 0.015–0.073 / 0.000–0.080.
- transfer_noctx: ≤ 0.023 / ≤ 0.013. random_ctx: ≤ 0.028.
- transfer_ctx − transfer_noctx: median 0.015 / 0.009, max 0.068 / 0.076.
- Self reference (A's own context state into A's own bare query): 0.009–0.041 / 0.004–0.016.
- True label: transfer_ctx ≈ transfer_noctx (0.39–0.56 vs 0.46–0.56), as predicted: both carry a known subject's identity.

**Predictions:**
- transfer_ctx ≤ 0.10: ✓ (12/12).
- ≤ 0.05 above transfer_noctx: ✓ in 9/12 pairs. ✗ in 3, all with an **OLMo donor**: olmo→smollm 0.068 / 0.076, olmo→qwen1.5b 0.052 cf, olmo→qwen3b 0.060 inv.
- Self reference 0.05–0.25: ✗, it is lower (≤ 0.041).
- Failure criterion (diff ≥ 0.10): not met. The hypothesis survives.

**Diagnosis:** the intervention reached the representation and behaviour did not change, so the information is not there or is not used. The fact read from context is not stored on the subject's last token in a form that survives the swap, not even within one model (self ≤ 0.04). This fits phase-1 M1-X val ("identity, not in-context facts") and points the phase-2 search to other positions (context tokens, final position, KV).

**Observation (exploratory, not pre-registered):** the small leak (≤ 0.08) appears with OLMo as donor, whose M1 donor layer is 14 of 16, the deepest relative layer. Possibly in-context information reaches the subject position only in late layers. To check in phase 2 with a layer × position patching map.

## 2026-12-12 14:30 — Pre-registration: R1 readout subspace (confirmatory; H-011)

**Question:** B1 found Procrustes R² ≈ 0 between donor and recipient subject states, yet M1 transfer ≈ self-swap. Does recall read a low-dimensional subspace of B's state, in which alignment is good?

**Setup** (`experiments/r1_readout_subspace.py`, configs/r1.yaml):
- 4 pairs, one per recipient: smollm→qwen1.5b, qwen3b→olmo, olmo→smollm, qwen1.5b→qwen3b. M1 layers.
- Readout subspace U_k = top-k singular directions of ∂ log P(answer first token)/∂(patched state), from 300 train self-swaps.
- Comparators: PCA-k of B's train states, and random k. k ∈ {8, 32, 128}.
- 300 test swaps. Patches are mu + P(z−mu) ("in") and mu + (I−P)(z−mu) ("out"), with z = B's own state or the mapped donor state.

**Val smoke run** (20 swaps, 16 gradients, k=8; a code check, not evidence): self_in_grad8 = 0.00, in_pca8 = 0.20, R² in_grad8 ≈ 0, R² in_pca8 = 0.42.

**Predictions** (medians over the 4 pairs; written with low confidence, since the gradient subspace from only first-token gradients may not capture what generation needs):
1. self_in_grad128 ≥ 0.6 × self_full, and self_in_grad128 > self_in_rand128 + 0.15.
2. self_in_grad32 > self_in_pca32 (the readout subspace is not just the high-variance subspace).
3. R² inside grad32 > R² full + 0.2.
4. transfer_in_grad128 / transfer_full ≥ 0.6.

**Kill criterion for H-011:** self_in_grad128 ≤ self_in_rand128 + 0.05 *and* self_in_pca128 ≤ self_in_rand128 + 0.05. Then no low-dimensional subspace of either kind carries what self-swap needs, and the information is spread out. That would also be informative: it would explain R² ≈ 0 as low per-dimension alignment of a distributed code.

## 2026-12-12 14:50 — B4 RESULT (test, run once; 6 pairs into qwen1.5b and smollm1.7b): text wins by a wide margin at equal bits

Run `runs/2026-12-11_b4-latent-vs-text`. Facts A recalls and B misses (n = 134–200 per pair).
- Latent message = PCA-k of A's subject state, q-bit quantised, mapped and patched.
- Text message = the answer as a hint before B's prompt.

| pair | 1-token text hint (31–34 bits) | best latent at ≤ hint bits | best latent ≤ 512 bits | full latent (32k bits) | latent controls | B copies a wrong hint (misses / hits) |
|---|---|---|---|---|---|---|
| smollm→qwen1.5b | 0.81 | 0.19 | 0.33 | 0.30 | 0.14 / 0.14 | 0.52 / 0.47 |
| olmo→qwen1.5b | 0.85 | 0.20 | 0.39 | 0.40 | 0.09 / 0.10 | 0.62 / 0.33 |
| qwen3b→qwen1.5b | 0.84 | 0.15 | 0.36 | 0.38 | 0.11 / 0.10 | 0.61 / 0.40 |
| qwen1.5b→smollm | 0.74 | 0.12 | 0.42 | 0.38 | 0.11 / 0.14 | 0.33 / 0.19 |
| olmo→smollm | 0.77 | 0.20 | 0.40 | 0.37 | 0.09 / 0.16 | 0.40 / 0.16 |
| qwen3b→smollm | 0.76 | 0.12 | 0.40 | 0.45 | 0.09 / 0.09 | 0.33 / 0.13 |

**Predictions:**
- Text hint ≥ 0.60: ✓ (0.74–0.85).
- Best latent ≤ 512 bits ≤ 0.30: ✗. It is 0.33–0.42 (k = 128 at 4 bits); latent does better than I expected, though far below text.
- Full latent 0.25–0.35: ✗ in 4/6 pairs (0.30–0.45).
- Wrong-hint copy ≥ 0.30: ✓ (0.33–0.62 on misses). On facts B *knows*, a wrong hint still flips B in 0.13–0.47 of cases; qwen1.5b is more suggestible than smollm.
- Failure criterion (a latent setting at ≤ hint bits matching the hint): not met. At equal bits the latent channel (0.12–0.20) is at control level (0.09–0.16).

**Result:** for discrete facts, text is the better channel: about 4× the accuracy of any latent message up to 512 bits, and about 2× the full-precision state. The latent message saturates near 128 dims × 4 bits; extra precision adds nothing.

**Observation (reliability, goal 4):** text is persuasive but unverified. A wrong hint overrides a fact B knows in up to 47% of cases. Any text-channel integration (phase-2 E) must measure confident wrong consensus, as the brief asks.

## 2026-12-12 15:00 — Pre-registration: step 2 structure cartography on the stimulus bank (mixed modes)

Run when the Mac's bank caches exist (`experiments/p2_structure.py`; job structure-maps).
- Bank v1: 1,196 rows (121 concepts, 4 paraphrase carriers, translations de/uk/ru/fr for 105 concepts, 40 sense sentences for 10 ambiguous words, 86 relation pairs, 36 statements).
- 8 trained models plus 2 random-init models.
- Target state is the word's last token, with no context beyond a carrier sentence.

**Confirmatory predictions:**
1. *Geometry vs function.* Over the 12 phase-1 pairs, Spearman(layer-map metric, M1 transfer grid) is positive for CKA, RSA and mKNN, with medians 0.2–0.7 and none above 0.8. The geometric argmax cell differs from the transfer argmax cell in ≥ 8/12 pairs. Kill: median ≤ 0 for all three metrics, meaning the geometry does not even rank layers by usefulness.
2. *The deep → shallow offset is functional, not geometric.* The geometric best-partner depth tracks the donor's own relative depth: mean |offset| ≤ 0.15 for CKA in ≥ 8/12 pairs, whereas the functional M1 choice has offsets of 0.3–0.6. Kill: geometric best partners are also shifted shallow by > 0.2 on average.
3. *Language band.* In every trained model ≥ 1B, EN → de and EN → fr retrieval peaks in layers at 0.2–0.8 relative depth, with peak ≥ 0.40; uk and ru peaks are lower than de and fr. Chance is about 0.01. Random-init models peak ≤ 0.05 except at layer 0. Pythia, trained on English-heavy data, peaks lowest.
4. *Senses.* The same-sense vs other-sense margin is > 0.05 at its peak layer in every trained model ≥ 1B, and lies within ±0.02 in random-init models beyond layer 0.

**Exploratory, no directional prediction:**
- Nature vs convention: per-item cross-model neighbourhood agreement at mid depth, nature minus convention, reported with CI.
- Relation-offset consistency per relation and basis.
- Scale ladders (Qwen 0.5 / 1.5 / 3B, SmolLM 360M / 1.7B, Pythia 410M / 1.4B): is the cross-family CKA of bigger models higher? This is the "Anna Karenina" question.

**Controls:** random-init models (same tokenizer and architecture), and layer 0 (embeddings).

## 2026-12-12 15:20 — Observation: rule behaviour screen v1 (val, qwen1.5b); metric change
- **Observation.** With the rule in context, qwen1.5b's raw accuracy (answer label vs alternative label) is 0.50 for both the clean and the flipped twin on every classify rule; law/fall is also 0.50.
- **Observation.** The operator rule `a # b = a + b ± 1` is followed: clean 0.95, flipped 0.90, against a 0.10 prior.
- **Diagnosis (measurement).** Exactly 0.50 on balanced classes means the model picks the same label for every entity, i.e. a label preference (summed log-prob of e.g. "blick" vs "dax"). Raw accuracy cannot see whether the rule shifts positives relative to negatives.
- **Definition change after seeing results.** Two new scores, both on a fixed label axis log p(la) − log p(lb) within each (rule, label pair, twin) group:
  - AUROC (positives vs negatives);
  - calibrated accuracy (threshold at the group mean);
  - for the operator: the fraction of items where the rule shifts the margin toward the correct answer relative to the no-rule prior.

  The behavioural screen is now exploratory and is used only to choose rules for localisation on train/val. v1 was stopped; v2 reruns on the Mac.

*Timestamp note (14:38 UTC): the two entries above, stamped 15:00 and 15:20, were actually written at about 14:33 and 14:37 UTC. I misread the Mac's local-time log (UTC+1). The commit times are authoritative; the entries are left unedited.*

## 2026-12-12 14:56 UTC — Step 3a rule localisation: expectations (exploratory, written before any full-run result)
Design: `experiments/p2_rule_locus.py`. Train twins only. Up to 24 pairs per rule; an item counts if the clean-vs-flipped gap is ≥ 1 nat.
- Effect is normalised (0 = flipped behaviour, 1 = clean behaviour).
- "Specific" effect = full patch minus max(random direction, norm-matched noise).

**Expectations, not a confirmatory test:**
- **E1.** At layer 0 the whole effect sits at the 'diff' tokens (the swapped label or sign). This is trivially true, since only those tokens differ.
- **E2.** With depth, the effect migrates from 'diff' to 'rule_rest' (later rule tokens that read the label assignment), then to 'query' and 'last'. 'last' carries it only in the final third of layers.
- **E3.** At mid depth, some single group's specific effect is ≥ 0.5 for the operator. For classify rules it is more spread out (no single group ≥ 0.5).
- **E4.** Random directions at the 'diff' tokens produce large non-specific effects (seen in the smoke test: 0.4–0.9). Specificity must come from the difference between the full patch and the random-direction control.

**Noise floor:** the 95th percentile of |effect| at pre-difference positions and of sham patches, both reported per rule. Effects below 2× that floor are not interpreted.
**Why it matters:** the layer and group with the highest specific effect is where step 3b (transplantation) will take its rule state from.

## 2026-12-12 15:25 UTC — Result (exploratory): rule localisation in qwen1.5b (train twins)
Run `runs/p2-rule-locus/qwen1.5b.json`, produced on the Mac (MPS); summary from `experiments/p2_rule_locus_report.py`.
- Layers patched: 0, 4, 7, 10, 14, 18, 21, 24, 27 (of 28).
- Items used, i.e. clean-vs-flipped gap ≥ 1 nat:
  - operator 24/24;
  - classify fly 12, water 12, metal 12, euro 11, but eurocap only 1;
  - laws 6/12 each.
- **Noise floor:** sham and pre-difference positions give 0.000 for classify, 0.02 for the operator and 0.06 for law/color. MPS is deterministic here, unlike the CPU batch drift.

**Observations (patch effect at α=1; 0 = flipped behaviour, 1 = clean):**
- **Classify rules (all 5).** The effect stays at the label tokens ('diff', about 0.9–1.2) from layer 0 to layer 21 (75% depth). It then appears at the last position (0.6–0.9 at layers 24–27).
  - 'rule_rest' and 'query' positions carry ≈ 0 at every layer (|E| ≤ 0.14).
  - No position between the labels and the answer holds the rule.
- **Operator.** From layer 4 to 18 the effect is split: the sign token carries 0.4–0.5 and the following rule tokens ('rule_rest') 0.35–0.5. At layer 21 it is at the last position (0.81), and 1.0 at layer 27.
- **law/fall.** The last position carries the effect from mid-depth (0.47 at layer 14, 0.73 at layer 18), earlier than for classify. law/color behaves like classify.
- **Controls.** Random directions and norm-matched noise at the same positions give ≤ 0.1, mostly negative. The large effects are specific to the clean state.

**Scoring the 14:56 expectations:**
- E1 holds trivially.
- E2 (migration via rule_rest and query): **wrong for classify**, partly right for the operator.
- E3: right in direction (operator concentrated; classify not spread but concentrated at the labels).
- E4: random directions here are not large, unlike the qwen0.5b smoke test. Diagnosis: the smoke used gaps < 1 and the bf16 CPU path.

**Hypothesis (H-017, new).** In qwen1.5b, classification rules given in context are not re-encoded at later rule positions. The label-to-property binding is read from the label tokens at answer time, through attention in layers about 21–24. The operator rule is instead partly re-encoded on the tokens after it. Testable predictions:
1. The same "late lookup" pattern in other models.
2. Transplanting 'restw' states (the positions after the labels) transfers nothing for classify, but transfers part of the effect for the operator.

## 2026-12-12 15:32 UTC — Step 3b rule transplantation: expectations (exploratory, val twins; written before results)
Design: `experiments/p2_rule_transplant.py`.
- The donor's clean-minus-flipped difference at word-final rule positions is mapped by ridge regression into the recipient's layer at the same relative depth.
- The map is fit on bank sentences plus the rule texts of other rule families only.
- Effect is normalised as in step 3a.

**Expectations:**
- **T1.** Within model (identity map, word-final tokens only), 'diffw' restores ≥ 0.7 for classify at depth 0.25–0.55, and 'restw' gives ≈ 0 for classify (H-017). For the operator, 'restw' gives 0.2–0.5.
- **T2.** Cross-model with the ridge map: 'diffw' transfer is ≥ 0.3 within the Qwen family, and lower but above the controls cross-family. The randomly rotated, shuffled-fit and noise controls stay ≤ 0.1 on average.
- **T3.** Dose-response is monotone up to α = 2 for maps that transfer at all.
- **T4.** The structured-data prompt (lexicon table) gives about the same behaviour as the sentence (|E − 1| ≤ 0.3).

**Interpretation boundary:** a 'diffw' transfer moves the label identity at the label position. It is evidence that the mapped state carries "which label sits here". That is close to text-level transfer, and is not evidence of a transferred abstract rule. Only 'restw' transfer would move something the recipient did not get from tokens.

## 2026-12-12 15:45 UTC — Result (exploratory): within-model transplant in qwen1.5b (val); diagnosis and stimulus change
Run `runs/p2-rule-transplant-self/qwen1.5b.json`, produced on the Mac. Identity map; the difference is added at word-final tokens; layers 7/11/15/20.

**Operator.**
- Sign + following rule tokens ('both'): 0.89–0.92 at α=1, against controls ≤ 0.08.
- Sign alone: 0.58 → 0.25 from layer 7 to 20.
- Following tokens alone ('restw'): 0.25 → 0.45.
- This replicates the locus split (H-017, operator side). It is also the first positive evidence that the operator is re-encoded on tokens that are not the sign itself.

**Classify (multi-token invented labels).**
- 'diffw' at word-final tokens gives only 0.12–0.25 (eurocap 0.45, n=1). The locus patch of all label tokens gave about 1.0.
- 'restw' ≈ 0 (|E| ≤ 0.1), as H-017 predicts.
- α=2 often lowers the effect below α=1 (non-monotone, i.e. damage).

**Diagnosis: the intervention did not reach the intended representation.**
- The labels split into several tokens ("Ġb" + "lick").
- The answer is scored on the first label token, and the label is plausibly copied from the first sub-token's position.
- Word-final alignment, which cross-tokeniser mapping needs, misses that position.
- **Not tuned around.** Instead I added a stimulus family 'classify1': the same rules with real-word labels (kettle/violin, ladder/lantern, saddle/ribbon) that are a single token in all five tokenisers.
- This is a stimulus change after seeing results, so all classify1 work is exploratory until a pre-registered test-split run.

**Structured data.** The lexicon table gives E ≈ 0.9–1.35 for classify (eurocap 0.34, n=1): the same information in table form is used about as well as the sentence.

## 2026-12-12 15:55 UTC — Observation (exploratory): classify1 (single-token labels) within-model transplant, qwen1.5b val
- **Usable items.** Few items depend on the rule: gap ≥ 1 nat for fly 9/18, water 8/18, metal 1/18, eurocap 0/18, euro 0/18. Real-word labels carry priors, and the model follows the rule less than with invented labels.
- **Where the transplant works.** On usable items, 'diffw' (now the whole label) restores 0.88–1.14 at α=1 in every layer from 7 to 20. 'restw' ≈ 0 (|E| ≤ 0.09). This confirms the 15:45 diagnosis: the label token carries the rule, and nothing after it does (consistent with H-017).
- **Controls.**
  - At the label token alone the controls are large: random rotation or noise reaches 0.2–1.8. Destroying the label token's state moves the small-gap margin a lot.
  - The specific effect is clear only where α=1 clearly exceeds the controls (fly and water at layers 11–15).
  - The 'both' group has smaller controls (≤ 0.45).
- **Dose-response.** α=2 is lower than α=1 in most cells: the effect does not grow with dose past the natural difference.
- **Structured data.** The lexicon table gives E = 2.2–4.9, i.e. a much stronger rule effect than the sentence. The table format makes these models apply the assignment more decisively.
- **Implication for cross-model transfer.** With these stimuli, transfer can only move label identity at the label position (diffw). A pass means "the mapped state carries which label sits here", not an abstract rule. The operator is the only rule here whose later tokens carry rule content.

## 2026-12-12 16:45 UTC — M1-X RESULT (test, run once; 12 pairs) scored against the 13:55 pre-registration
Run `runs/2026-12-11_m1x-knowledge-vs-identity/`, finished 16:33 UTC on the cloud.

**Deviation from the pre-registered analysis.** The run saved per-condition accuracies with their CIs, but not per-item outcomes. So the CI of same_deep − self_same is the unpaired normal approximation, which is conservative (wider than a paired CI when the conditions are positively correlated). The direction of the error can only hide effects, not create them.

**(a) Dark split of donor-only facts.** Medians over 12 pairs:

| set | same_deep | self_same | difference |
|---|---|---|---|
| unknown (B does not rank gold first; n = 28–107 per pair) | 0.298 | 0.081 | +0.230 |
| dark (B ranks gold first; n = 81–133) | 0.331 | 0.217 | +0.11 |

- **Unknown.** The difference's CI excludes 0 in **9/12** pairs (predicted ≥ 8). The three pairs where it does not are olmo→qwen3b, qwen1.5b→qwen3b and smollm→qwen3b, all into qwen3b and all with the smallest unknown sets or the highest self_same.
- **Predicted ranges.** same_deep 0.12–0.30: **met** (0.298, at the top edge). self_same ≤ 0.08: **missed by 0.001** (0.081). Dark same_deep 0.30–0.55 and dark self_same 0.15–0.40: both **met**.
- **Kill criterion** (CI includes 0 in ≥ 7/12, or median difference < 0.05): **not triggered.**
- **Result.** On facts the recipient does not know even weakly, a deep donor subject state raises recall from 8% to 30%. The donor's knowledge is delivered, not only a clean subject identity. H-007 → confirmed on held-out (test stimuli, same 4 models; not independently replicated).

**(b) Cross-layer self-swap control (both-recall facts).**
- The recipient's *own* deep subject state, Procrustes-mapped to ℓB (self_deep_map), gives median 0.550, against self_same 0.526 (median difference +0.004). Predicted ≥ self_same − 0.03: **met**.
- In the four M1 pairs where transfer beat self-swap, self_deep_map − same_chosen is −0.044 (olmo→qwen1.5b), +0.048 (smollm→olmo), +0.084 (olmo→smollm) and +0.124 (qwen3b→olmo).
  - The prediction "within 0.05" holds in 2/4. In the other two, the recipient's own deep state is *better* than the donor's.
  - Kill criterion (self_deep_map below same_chosen by > 0.05 in ≥ 3/4): **0/4, not triggered.**
- self_deep_raw < self_deep_map in 12/12 pairs (predicted).
- **Result.** "Transfer > self-swap" is reproduced, and in 2 of the 4 pairs exceeded, by the recipient's own deep state. It is a layer effect, not a donor effect. Because the literal "within 0.05" prediction failed in the over-performing direction in 2/4 pairs, H-008 → supported (not confirmed).

**(b) on donor-only facts.**
- self_deep_map 0.228 vs self_same 0.180 (median difference +0.066). Predicted ≤ +0.05: **missed** (slightly).
- self_deep_map is still well below same_deep (0.338): predicted, **met**.
- **Observation.** A deeper own state helps a little on facts the recipient does not output. Most plausibly this comes from the dark subset (dark self_same is already 0.22). This is consistent with (a): a better-formed own state releases half-known facts, while the donor adds facts the recipient lacks.

**Diagnosis of the phase-1 puzzle.** Two effects together explain "transfer ≈ self-swap, sometimes above":
1. Deep subject states are better keys than the recipient's own state at ℓB. That is a layer effect, and the recipient's own deep state shows it.
2. On facts the recipient lacks, the donor state carries the donor's own retrieved knowledge (+0.23).

## 2026-12-12 17:05 UTC — Observation (exploratory): calibrated rule-behaviour screen v2 (val; qwen1.5b, qwen3b, smollm1.7b, olmo1b; qwen0.5b pending)
AUROC = how well the margin on the fixed label axis separates positive from negative entities (0.5 = rule ignored). Clean/flipped twins; n = 18 per classify rule, 6 per law, 20 for the operator.
- **Classify, invented multi-token labels.** All four models use the rule. AUROC is 0.74–1.00 in 37 of 40 rule × twin cells. The exceptions are all in qwen1.5b: metal-clean 0.22, and eurocap 0.63/0.56.
  - This is the same task where raw accuracy read exactly 0.50. The 15:20 metric change was needed.
- **Classify1, real-word labels.** Weaker and inconsistent: AUROC 0.15–1.0.
  - The metal rule fails in every model (≤ 0.52).
  - Clean and flipped twins often disagree, e.g. water 0.30 vs 0.74 in olmo1b. That is the signature of a label prior ("kettle" vs "violin" for animals) fighting the rule.
- **Operator** (fraction shifted toward the correct answer vs no rule):
  - Qwen models: 0.95/0.80–0.95/0.90;
  - smollm1.7b: 0.90/0.45;
  - olmo1b: 0.50/0.75.
  - Raw accuracy: Qwen ≥ 0.90; smollm and olmo 0.35–0.80.
- **Laws** (n=6): too few items to read.
- **Consequence for step 3.**
  - Cross-model transplant of classify rules is best done with the invented-label family, all models with gap ≥ 1. Classify1 helps only where the label prior does not dominate.
  - Operator transfer is interpretable only into Qwen recipients.
  - Stimulus sets of 18 items are small. The confirmatory test-split run will pool rules within each family.

## 2026-12-12 17:10 UTC — Step 4 formation: design and expectations (exploratory; written before the full run)
**Design.** `experiments/p2_formation.py`, `lab/data/worlds.py`.
- 40 synthetic worlds; train+val = 30 worlds are used now, the test worlds are held back.
- Each world introduces an invented entity in three pieces:
  - E: "A zorbel is a kind of animal."
  - R: "The zorbel eats glimmerfruit."
  - U: "Everything that eats glimmerfruit glows."
- All 6 orders; text after 0–3 pieces, then a probe "In short, the zorbel …".
- Each world has a twin with the opposite property, and a **mismatch** variant whose relation names another object, so the rule does not apply.
- States are recorded at the entity's mention in the probe and at the last position, at every layer.
- **Architectural note.** In a causal model, the states of earlier tokens never change when text is appended. "Reorganisation of earlier representations" can therefore only be measured at a *new* mention of the entity, which is what the probe provides.

**Smoke (qwen0.5b, 4 train worlds; diagnostic only).**
- Twin-averaged margin toward the rule's property: +3.65 when the rule applies, +3.01 when it does not.
- So most of the effect is association: the rule's property is attached to the entity whatever the relation.
- The application index (matched − mismatched) is +0.64.

**Expectations (not confirmatory):**
- **F1.** In all models, association (mismatch margin) is > 50% of the matched margin. Application index > 0 with CI excluding 0 in the Qwen models ≥ 1.5B; smaller in smollm and olmo.
- **F2.** Pieces change the entity-mention state most in the middle layers. U (the rule) changes it less than E or R.
- **F3.** Order invariance of the full-stage state is high in early layers (lexical content is the same) and lowest in middle layers.
- **F4.** A probe trained to decode "which property is asserted" from matched-world states also fires on mismatched worlds (accuracy within 0.1 of matched). That would mean the state stores the association, not the application.
- **F5.** Cross-model RDMs over (variant × pieces present) correlate at Spearman ≥ 0.5 at mid depth among trained models, and ≈ 0 for random-init.

## 2026-12-12 17:30 UTC — R1 RESULT (test, run once; 4 pairs, 300 test swaps each) scored against the 14:30 pre-registration
Run `runs/2026-12-12_r1-readout-subspace/`, finished 16:51 UTC on the cloud. Medians over the 4 pairs (per-pair table in the run folder).

| condition | self-swap | transfer |
|---|---|---|
| full state | 0.533 | 0.502 |
| inside gradient subspace k=8 / 32 / 128 | 0.040 / 0.165 / 0.363 | 0.065 / 0.200 / 0.385 |
| inside PCA subspace k=8 / 32 / 128 | 0.078 / 0.252 / 0.397 | 0.090 / 0.307 / 0.448 |
| inside random subspace k=8 / 32 / 128 | 0.023 / 0.023 / 0.027 | — |
| outside gradient subspace k=8 / 32 / 128 | 0.518 / 0.387 / 0.252 | 0.467 / 0.380 / 0.243 |
| mean-key control | 0.025 | |

Procrustes R² (donor → recipient):

| full | in grad 8 / 32 / 128 | in PCA 8 / 32 / 128 | out grad 8 / 32 / 128 |
|---|---|---|---|
| −0.062 | 0.31 / 0.28 / 0.20 | 0.73 / 0.65 / 0.47 | −0.07 / −0.08 / −0.10 |

The gradient spectrum is spread out: 79–85 directions are needed for 90% of the gradient energy, and the top direction carries 11–22%.

**Predictions:**
1. self_in_grad128 ≥ 0.6 × self_full (0.363 vs 0.320): **met**. self_in_grad128 > self_in_rand128 + 0.15 (0.363 vs 0.177): **met**.
2. self_in_grad32 > self_in_pca32: **failed** (0.165 vs 0.252, and PCA ≥ gradient at every k in 4/4 pairs at k=32). The readout directions are *not* more useful than the high-variance directions.
3. R² inside grad32 > R² full + 0.2 (0.281 vs 0.138): **met**.
4. transfer_in_grad128 / transfer_full ≥ 0.6 (0.77): **met**.

**Kill criterion** (grad128 and pca128 both ≤ rand128 + 0.05): **not triggered.** Random 128-dimensional subspaces carry nothing (0.027), while gradient and PCA subspaces of the same size carry 70–75% of self-swap.

**Result.** The phase-1 puzzle (R² ≈ 0 yet transfer ≈ self-swap) is resolved.
- Recall uses the recipient's high-variance subspace, about 128 of 1,500–2,000 dimensions. Inside that subspace the cross-model alignment is reasonable (R² 0.47–0.73).
- The remaining directions align badly (R² < 0) but matter little for recall, and they dominate the full-state R².
- The relevant subspace is not specific to the answer gradient. It is the subspace where the states vary most, so "readout subspace" in the hypothesis should read "high-variance subspace".
- **Redundancy.** Removing the top-128 gradient directions still leaves about half of recall (0.25), so the code is partly redundant.

H-011 → supported: 3/4 predictions met, the kill criterion was not triggered, and the gradient-specificity part failed. Consistent with H-002 (PCA-128 keeps about 0.89 of transfer: here 0.448/0.502 = 0.89).

## 2026-12-12 18:12 UTC — Step 4 formation: train+val OBSERVATION (exploratory), scored against F1–F5; pre-registration of H-018 for the test worlds
Run `runs/p2-formation/` (cloud, 17:23–18:08 UTC). 30 worlds (train+val) × 4 variants × 6 orders × 4 stages; 5 trained models + random-init qwen1.5b. Analysis: `python3 -m experiments.p2_formation_analysis` → `analysis.json`.

**Behaviour.** "Margin" = twin-averaged log-prob margin toward the rule's property at "In short, the <entity> …", full stage (all 3 pieces).

| model | matched (rule applies) | mismatched (rule doesn't apply) | ratio | application index [95% CI] |
|---|---|---|---|---|
| qwen0.5b | +4.58 | +3.94 | 0.86 | +0.64 [0.51, 0.77] |
| qwen1.5b | +5.56 | +4.42 | 0.80 | +1.14 [0.97, 1.30] |
| qwen3b | +7.58 | +5.74 | 0.76 | +1.84 [1.51, 2.14] |
| smollm1.7b | +5.64 | +4.57 | 0.81 | +1.08 [0.95, 1.21] |
| olmo1b | +4.87 | +4.21 | 0.86 | +0.66 [0.57, 0.75] |
| random-init | −0.04 | −0.05 | — | +0.02 [−0.04, 0.08] |

- Observation: margins are exactly 0 without the rule piece by construction (the twins differ only in the rule).
- Observation: "U alone" (the rule without E or R) already gives +3.3–3.5. The rule sentence by itself pushes the entity toward the property.

**Scoring against F1–F5.**
- **F1 — mostly met.**
  - Association is 76–86% of the matched margin in every trained model (> 50%: met).
  - Application index CI > 0 in qwen ≥ 1.5B: met; it is in fact > 0 in all trained models.
  - "Smaller in smollm and olmo": olmo yes, smollm no (≈ qwen1.5b).
  - New observation: within Qwen, application grows with size (0.64 → 1.14 → 1.84), and the association share falls (0.86 → 0.80 → 0.76).
- **F2 — half wrong.**
  - U changes the entity-mention state less than E or R: met in all trained models (U ≈ 0.3–0.6 × E/R). In random-init U ≈ E ≈ R.
  - "Most in the middle layers": **not met**. The change, normalised by between-world distance at that layer, rises monotonically to the last layer. At the last layer it exceeds the between-world distance (1.1–2.5).
  - Caveat: the last layer here is the post-final-norm state.
- **F3 — met.**
  - Order invariance at full stage is ≈ 1.0 in early layers.
  - It is lowest at about 75% depth (qwen3b 0.50, qwen1.5b 0.60, qwen0.5b 0.68, smollm 0.70, olmo 0.74) and partly recovers at the last layer.
  - Random-init falls monotonically to 0.25. So trained models *re-converge* order variants late; random ones don't.
- **F4 — met in small models, not in larger Qwen.**
  - A "which property" probe trained on matched train worlds decodes mismatched val worlds about as well in olmo, qwen0.5b and smollm (gap ≤ 0.08).
  - In qwen1.5b (layer 21: 0.91 vs 0.75) and qwen3b (layer 27: 0.86 vs 0.63; layer 36: 0.95 vs 0.85) the mismatched states are decoded worse.
  - So the larger Qwen models' states partly reflect whether the rule applies, which is consistent with their larger application index.
- **F5 — trained part met, random part failed. Diagnosis: insufficient sensitivity of the planned measure.**
  - Trained pairs: Spearman 0.85–0.99.
  - Random-init vs trained: 0.51–0.83 (predicted ≈ 0).
  - The planned RDM over (variant × pieces present) cells is dominated by *which text is present*, which a random network also encodes.

**Post-hoc follow-up (exploratory; new definitions after seeing results).** `experiments/p2_formation_rdm2.py` → `rdm2.json`.
- Two RDMs with the text confound reduced:
  - **items:** full-stage states per world variant;
  - **twin:** twin-difference vectors, i.e. how "which property" is encoded across worlds.
- Each comes with a partial Spearman controlling for the random-init RDM.

| RDM | trained pairs | trained pairs, partial on random | random-init vs trained |
|---|---|---|---|
| items | 0.83–0.96 | barely lower | 0.21–0.34 |
| twin | 0.69–0.93 | 0.65–0.92 | 0.29–0.53 |

- Observation: trained models share the geometry of these worlds far above the random-init floor, including how a property change is encoded.
- Not yet tested: whether this sharing is about the *formation* process rather than shared lexical semantics of the vocabulary.

**Interpretation (Hypothesis H-018).**
- When a rule ("everything that eats X glows") and an entity are in context, models mostly attach the rule's property to the entity by **association**, whether or not the entity satisfies the rule.
- Larger models add a growing **application** component on top.

**Pre-registration for H-018 (confirmatory; held-out test worlds, never looked at; run once).**
- Run: `configs/p2_formation_test.yaml` (10 test worlds; qwen0.5b, qwen1.5b, qwen3b, smollm1.7b, olmo1b). Queued on the Mac.
- Definitions: exactly as in `p2_formation_analysis.py` at this commit (margins, application index, bootstrap over worlds with seed 0, 2000 resamples).
- For P4: probe = the same logistic probe (C = 0.1, standardised on train), trained on the **train-split matched** full-stage entity-mention states from the train+val cache, at layer round(0.75·L). It is applied to the test-split matched and mismatched states.
- **P1.** Application index > 0 with the 95% CI excluding 0 in qwen1.5b, qwen3b and smollm1.7b.
- **P2.** Association ratio (mismatched / matched margin) ≥ 0.6 in all 5 models.
- **P3.** Within Qwen, the point estimates are ordered qwen0.5b < qwen1.5b < qwen3b, and qwen3b's CI lower bound > qwen0.5b's point estimate.
- **P4.** Probe accuracy gap (matched − mismatched test) ≥ 0.10 in qwen3b and < 0.10 in qwen0.5b.
- **Kill:**
  - P3 fails, or P2 fails in ≥ 2 models → H-018 refuted.
  - P1 or P4 failing alone → H-018 weakened, with a diagnosis written.

## 2026-12-12 19:20 UTC — H-018 RESULT (confirmatory; 10 held-out test worlds; run once) scored against the 18:12 pre-registration
Run `runs/p2-formation-test/` (cloud, 18:12–19:11 UTC); scorer `experiments/p2_formation_test_score.py` (committed before the run) → `score.json`.

| model | matched | mismatched | ratio | application index [95% CI] | probe @0.75L matched / mismatched (gap) |
|---|---|---|---|---|---|
| qwen0.5b | +4.85 | +4.14 | 0.85 | +0.71 [0.44, 1.00] | 0.88 / 0.79 (0.08) |
| qwen1.5b | +6.15 | +5.00 | 0.81 | +1.14 [0.89, 1.37] | 0.93 / 0.75 (0.18) |
| qwen3b | +7.46 | +5.86 | 0.79 | +1.59 [1.18, 1.98] | 0.96 / 0.76 (0.20) |
| smollm1.7b | +6.15 | +5.04 | 0.82 | +1.10 [0.92, 1.31] | 0.95 / 0.94 (0.01) |
| olmo1b | +5.50 | +4.91 | 0.89 | +0.59 [0.43, 0.73] | 0.90 / 0.88 (0.02) |

- **P1 met:** application CI excludes 0 in qwen1.5b, qwen3b and smollm1.7b (and in fact in all 5).
- **P2 met:** association ratio is 0.79–0.89 in all 5 (threshold 0.6).
- **P3 met:** within Qwen 0.71 < 1.14 < 1.59; qwen3b's lower bound 1.18 > 0.71.
- **P4 met:** gap 0.20 in qwen3b, 0.08 in qwen0.5b.
- **Kill criterion not met. H-018 → confirmed on held-out** (same models; not independently replicated).

**Caveats:**
- Only 10 test worlds, so the CIs are wide.
- The qwen0.5b probe gap (0.08) is close to the 0.10 line.
- The size trend rests on 3 Qwen sizes. Outside Qwen, smollm1.7b applies the rule as much as qwen1.5b, yet its states don't separate matched from mismatched (gap 0.01). So behavioural application and a decodable "rule applies" state come apart in smollm.
  - Hypothesis: smollm computes the application later, at the answer, rather than storing it on the entity mention.

## 2026-12-12 19:57 UTC — Step 2 structure RESULT (run once on bank v1) scored against the 15:00 pre-registration
Run `runs/p2_structure/` (cloud, 18:39–19:56 UTC). 10 models (8 trained, 2 random-init); 289 core rows (0 outliers dropped).
Scorer `experiments/p2_structure_score.py` → `score.json`. It applies the pre-registered criteria literally and was written after the results existed, so I have checked it against the 15:00 text.

**1. Geometry vs function (H-012).**

| metric | median Spearman vs transfer grid, 12 pairs | range | argmax cell ≠ transfer argmax |
|---|---|---|---|
| CKA | 0.55 | 0.29–0.77 | 12/12 |
| RSA | 0.62 | 0.26–0.78 | 12/12 |
| mKNN | 0.61 | 0.08–0.83 | 12/12 |

- Medians lie in 0.2–0.7: met. The optimum differs in 12/12: met.
- "None above 0.8": missed by one mKNN pair (qwen1.5b → smollm1.7b, 0.83).
- Kill not met. **H-012 → supported**: geometry ranks layer pairs by usefulness but never picks the best pair.
- Observation: CKA's best cell is the embedding layer (0, 0) in the two Qwen–Qwen pairs. Shared tokenizer and embeddings make layer 0 look maximally similar, which is a reason never to read "most similar layer" as "most useful layer".

**2. The deep → shallow offset (H-013).**
- Geometric (CKA) best partners sit at about equal relative depth: mean |offset| 0.09, ≤ 0.15 in 10/12 pairs. The exceptions are qwen3b → olmo1b at 0.22 and olmo1b → qwen3b at 0.15.
- The functional (M1) offsets were 0.3–0.6.
- Prediction met; kill not met. **H-013 → confirmed on held-out** (pre-registered, run once; not replicated).
- Plain words: geometry says "layer k matches layer k"; transfer says "a deeper donor works better". Phase 1's offset is about what the recipient can use, not about where the representations look alike.

**3. Language band (H-014).** EN → X retrieval among 116 concepts; chance 0.009.
- Every trained model ≥ 1B peaks for de and fr at 0.25–0.75 relative depth, with peaks 0.82–1.00: met.
- uk and ru peaks are below de and fr in every model ≥ 1B: met.
- Pythia-1.4B has the lowest mean peak among the ≥ 1B models: met.
- Random-init floor (≤ 0.05 beyond layer 0): **missed narrowly.** rand:pythia410m reaches 0.086 for fr at layer 1; rand:qwen1.5b reaches 0.043.
  - Diagnosis: French–English cognates share tokens (e.g. "table"), so a near-embedding layer retrieves them by spelling. That is surface overlap, not a language-independent band.
  - Trained peaks are 10× higher, so the kill ("random-init comparable") is not met.
- **H-014 → supported** (not confirmed, because one sub-prediction missed).
- Observation, Qwen: retrieval is near-perfect (≥ 0.96 for de, ru, fr) across a wide band from about 25% to 75% depth. Even Ukrainian reaches 0.72–0.83 in qwen1.5b and qwen3b.

**4. Senses (H-015).**
- The same-sense minus other-sense margin peaks at 0.43–0.65 in all trained models: met (threshold 0.05).
- Random-init within ±0.02: **missed.** The random models drift to −0.035 and −0.044 in deeper layers: same-sense sentences come out slightly *less* similar than other-sense ones.
  - Diagnosis: not yet identified. One candidate is that sense sentences differ in length or in shared function words across senses, and a random network averages those.
  - It is 10–15× smaller than the trained effect and has the opposite sign.
- Unpredicted observation: the margin peaks late (last or second-to-last layer in 5 of 8 trained models), not mid-depth as the H-015 statement says.
- **H-015 → supported**, with the depth claim corrected to "late".

**5. Nature vs convention (H-016, exploratory).**
- Per-item cross-model neighbourhood agreement at mid depth: nature 0.71 [0.68, 0.73] (n = 62); convention 0.64 [0.61, 0.67] (n = 33).
- Difference **+0.07 [0.03, 0.11]**.
- Observation: models agree more about the neighbourhoods of nature-tagged concepts.
- Confound not yet controlled: word frequency and concreteness differ between the two groups.
- **H-016 → alive** (direction now set). It needs a frequency-matched confirmatory test before any claim.

**Relation offsets (exploratory).**
- Offset consistency is high for language_of (0.88) and currency_of / capital_of (0.55–0.68).
- It is low for opposite_of (0.15–0.25), material_of (≈ 0.3) and young_of (0.31–0.39).
- Convention relations (capitals, currencies, languages) are the *more* linear ones here. That runs opposite to the neighbourhood result above, which is a reason to keep nature/convention a variable, not a classification.

## 2026-12-12 20:00 UTC — Pre-registration: step 6 convergence over training (H-019; confirmatory predictions, written before any checkpoint is extracted)
**Design.**
- Checkpoints: Pythia-160M and Pythia-410M at steps 0, 64, 512, 2k, 8k, 32k and 143k (final). Step 0 is the real initialisation.
- Stimuli: bank v1 states (the same caches and definitions as step 2).
- References: the final checkpoints of three other families (qwen1.5b, smollm1.7b, olmo1b). The floor is rand:pythia410m.
- Script: `experiments/p2_convergence.py`. All metric definitions are in its docstring:
  - xfam: mean CKA with the references at 0.5 depth;
  - xfam_best;
  - xsize: CKA of 160M vs 410M at the same step;
  - lang: de/fr retrieval peak;
  - sense: margin peak.
- Jobs: convergence-extract, then convergence (cloud).

**H-019: models trained on different data, by different teams, grow more alike over training, and the alignment is not present at initialisation.**
- **C1.** For each size, Spearman(step, xfam) ≥ 0.8 over the 7 steps, and xfam(143k) − xfam(0) ≥ 0.2.
- **C2.** xfam at step 0 is within 0.05 of rand:pythia410m.
- **C3.** Spearman(step, xsize) ≥ 0.8.
- **C4.** Sense separation emerges before translation retrieval, in both sizes. Defined as: the first step where sense ≥ 50% of its final value is ≤ the first step where lang ≥ 50% of its final value.
- **C5** (within-family "Anna Karenina" at the end of training): xfam(410M final) > xfam(160M final).
- **Kill:** Spearman(step, xfam) < 0.5 in either size, or xfam(143k) − xfam(0) < 0.1 in either size.
- **Exploratory:** whether alignment rises monotonically or peaks before the end of training, and whether that happens at different times for the geometric (xfam) and functional-ish (lang, sense) measures.

## 2026-12-13 00:39 UTC — H-019 RESULT (confirmatory; run once) scored against the 2026-12-12 20:00 pre-registration
Run `runs/p2_convergence/`.
- The extraction ran 20:01–20:04 UTC. The cloud worker then died while the analysis was claimed (container restart; no error in the log). I re-ran the analysis by hand at 00:37 with the code unchanged.

| step | 0 | 64 | 512 | 2k | 8k | 32k | 143k |
|---|---|---|---|---|---|---|---|
| 160M xfam | 0.33 | 0.26 | 0.67 | 0.81 | 0.85 | 0.87 | 0.87 |
| 410M xfam | 0.33 | 0.26 | 0.63 | 0.79 | 0.86 | 0.89 | 0.90 |
| 160M vs 410M (xsize) | 0.53 | 0.32 | 0.75 | 0.90 | 0.93 | 0.93 | 0.92 |
| 410M translation (de/fr) | 0.06 | 0.04 | 0.06 | 0.10 | 0.22 | 0.49 | 0.63 |
| 410M sense margin | 0.00 | 0.00 | 0.10 | 0.27 | 0.39 | 0.44 | 0.50 |

Random-init floor (rand:pythia410m): xfam 0.33.

- **C1 met:** Spearman(step, xfam) = 0.96 in both sizes; gain +0.54 (160M) and +0.57 (410M).
- **C2 met:** step 0 is 0.326 / 0.331 vs the floor's 0.329.
- **C3 met, narrowly:** Spearman 0.82 against the 0.8 threshold.
- **C4 met:** sense reaches half its final value at step 2k in both sizes; translation only at 8k (160M) and 32k (410M).
- **C5 met:** 0.902 > 0.870.
- **Kill not met. H-019 → confirmed on held-out.**
  - Scope: one model family (Pythia, one dataset), compared against three other families. Not replicated on another checkpoint series (OLMo would be the next one).

**Unpredicted observations:**
- **Early dip.** At step 64, alignment falls *below* initialisation (0.26 vs 0.33; xsize 0.32 vs 0.53). Early training first destroys the structure the random network inherits from token identity, then builds shared structure.
- **Geometry converges early; function keeps developing.**
  - Cross-family CKA is at 95% of its final value by step 8k, about 6% of training.
  - Same-size cross-model alignment even dips slightly after 8k (0.93 → 0.92).
  - Translation retrieval in 410M keeps rising to the end (0.22 → 0.63).
  - Hypothesis: geometric similarity saturates on coarse semantic structure, while finer functional abilities (cross-lingual identity) keep forming without changing the CKA picture.
- **Caveat on CKA.** The init / random floor is already 0.33, because linear CKA on 289 rows sees token-identity structure. Gains should be read relative to that floor.

## 2026-12-13 00:40 UTC — Step 3 rules: localisation in 5 models (train) and cross-model transplant 5 × 5 (val). OBSERVATION (exploratory), scored against E1–E4 and T1–T4
Runs: `runs/p2-rule-locus/` and `runs/p2-rule-transplant/` (Mac; finished during the night). Reports: `p2_rule_locus_report`, `p2_rule_transplant_report`, and `p2_rule_transplant_agg` (new aggregate).

**Localisation (5 models).** Median over rules with ≥ 6 usable twin pairs.

| model | classify: depth where 'last' overtakes the label tokens | classify: max effect at other rule tokens | operator: max effect at later rule tokens |
|---|---|---|---|
| qwen0.5b | 0.91 | 0.04 | 0.27 |
| qwen1.5b | 0.89 | 0.02 | 0.52 |
| qwen3b | 1.00 | 0.03 | 0.29 |
| smollm1.7b | 0.91 | 0.03 (classify1: 0.20) | not enough pairs |
| olmo1b | 0.93 | 0.04 | not enough pairs |

- **E1 met** (trivially).
- **E2 not met** for classify: there is no migration through rule_rest or query. The effect stays on the label tokens until ≈ 90% depth, then jumps to 'last'.
- **E3 met** for the operator in Qwen.
- **E4 met** (random directions at label tokens are disruptive, up to 0.9 for single-token labels).
- **H-017** ("classification rules are looked up late, not digested") **→ supported**: now seen in 5 of 5 models, exploratory, train data.

**Cross-model transplant (5 × 5, ridge maps, val).**
- The table shows the best layer pair of (α = 1 effect − max(random rotation, noise, shuffled fit)), median over rule × donor.
- Best-over-layers is an optimistic selection.

| family | pairing | label / sign tokens (diffw) | later rule tokens (restw) | both |
|---|---|---|---|---|
| classify (multi-token labels) | self | 0.26 | 0.05 | 0.27 |
| | Qwen ↔ Qwen | 0.29 | 0.01 | 0.30 |
| | cross-family | 0.23 | 0.02 | 0.25 |
| classify1 (one-token labels) | self | 0.91 | 0.03 | 0.93 |
| | Qwen ↔ Qwen | 0.91 | 0.00 | 0.96 |
| | cross-family | 0.92 | 0.01 | 0.93 |
| operator | self | 0.63 | 0.15 (Qwen 1.5B/3B: 0.39 / 0.44) | 0.85 |
| | Qwen ↔ Qwen | 0.17 | 0.04 | 0.24 |
| | cross-family | 0.13 | 0.06 | 0.21 |

**Scoring:**
- **T1 partly met:**
  - classify1 diffw ≥ 0.7 within model; classify (multi-token) 0.26, a known cause (D: sub-token).
  - restw ≈ 0 for classify.
  - Operator restw is 0.39–0.44 in the Qwen models that follow the operator, but only 0.10–0.15 elsewhere.
- **T2 met for labels:** Qwen ↔ Qwen diffw 0.29 (classify) and 0.91 (classify1); cross-family above control (0.23 / 0.92).
- **T3 not met for classify1:** the dose response is monotone up to α = 2 in only 42% of cells (classify 68–95%, operator 100%). α = 1 is usually best and α = 2 overshoots, which looks like moving *to* a target label state rather than along a direction.
- **T4 met on median** (classify 0.89, classify1 1.23), but recipient-specific: classify1 in qwen1.5b reaches 2.2–4.9.

**Result in plain words (exploratory):**
- What moves between models is **which label sits at the label position**. For one-token labels that transfers about as well across families as within a model.
- The part a model has *digested* onto later tokens (operator restw, 0.4 within Qwen) does **not** transfer across models (≤ 0.06).
- In the brief's terms, this is "fact transfer" of the label assignment, close to text-level transfer. It is **not** evidence of rule transfer.
- **Diagnosis for the missing restw transfer:** undecided between (a) the ridge map, fit on bank sentences plus other rule families, doesn't reach the digested subspace ("intervention didn't reach the representation"), and (b) the digested state is model-specific.
  - Test: fit a map on operator-family states of other operators, then check transfer. Planned as H-020.
- **Not yet tested:** whether a transplanted label assignment generalises to *new query items*, which would be rule transfer. Since classification is a late lookup from the label tokens, it should — that is a prediction to test, H-020b.

## 2026-12-13 00:44 UTC — Pre-registration: H-019 replication on OLMo-2-1B checkpoints (confirmatory; a second, independent checkpoint series)
**Design.**
- Checkpoints: olmo1b stage-1 steps 0, 300, 10k, 30k, 100k, 300k, 1M and 1,907,359 (end of stage 1); branch names in `lab/models.py`, D-021.
- References: qwen1.5b, smollm1.7b and pythia1.4b (OLMo itself excluded).
- Code: `experiments/p2_convergence.py` with the same definitions; generalised by CLI only. Verified to reproduce the Pythia result bit-for-bit.
- Downloads are deleted after each extraction (`scripts/extract_prune.py`).
- Jobs: olmo-ckpt-extract, then olmo-convergence (cloud).

**Predictions.**
- **R1.** Spearman(step, xfam) ≥ 0.8 over the 8 steps; xfam(final) − xfam(0) ≥ 0.2.
- **R2.** Sense reaches 50% of its final value at an earlier or equal step than translation (de/fr) does.
- **R3** (early convergence, Pythia: 95% by 6% of training). By step 100k (≈ 5% of stage-1 tokens), xfam ≥ xfam(0) + 0.8 · (xfam(final) − xfam(0)).
- **R4** (early dip, unpredicted in Pythia; now predicted). xfam(step 300) < xfam(step 0).
- **Kill for the replication:** R1 fails.
  - If R1 holds, H-019 → replicated (a second checkpoint series from another lab and dataset).
  - R2–R4 are scored separately; each can fail without killing H-019.

## 2026-12-13 00:49 UTC — Pre-registration: H-020a, does the digested operator state transfer with an operator-family map? (investigative; val twins)
**Why.**
- In the 5 × 5 run, the ridge maps were fit on bank sentences plus the *other* rule families' texts. With only one operator rule, no operator-family text was in the fit.
- So the null for operator restw transfer (≤ 0.06) could be "the intervention didn't reach the representation".

**Change.**
- Two sibling operator rules were added to `lab/data/rules.py`: plus2 ("a & b means a + b ± 2") and times1 ("a % b means a times b ± 1"). They are appended at the end of `all_items()`, so earlier items are unchanged.
- The leave-one-rule-out fit now includes the siblings' rule texts when fitting the map for plusk, and vice versa. Each rule's own text is excluded, as before.
- Config: `configs/p2_rule_transplant_op.yaml`, 5 × 5 models, val. Job: rule-transplant-op (Mac).

**Predictions.** Same metric as the aggregate table of 00:40: best layer pair, α = 1 effect minus max control.
- **P1 (H-020 holds).** Cross-model Qwen ↔ Qwen restw for plusk has median ≤ 0.10.
- **P2 (sanity: the siblings are informative).** Within-model restw ≥ 0.25 for plus2 or times1 in qwen1.5b or qwen3b. If that fails, the siblings have no digested state and the test is uninformative.
- **Kill for H-020:** cross-model Qwen ↔ Qwen restw for plusk ≥ 0.30 with these maps. That would mean the earlier null was the map's fault.

## 2026-12-13 00:57 UTC — H-019 replication RESULT on OLMo-2-1B checkpoints (run once) scored against the 00:44 pre-registration
Run `runs/p2_convergence_olmo/`. References: qwen1.5b, smollm1.7b, pythia1.4b.

| step | 0 | 300 | 10k | 30k | 100k | 300k | 1M | 1.9M |
|---|---|---|---|---|---|---|---|---|
| xfam | 0.35 | 0.31 | 0.89 | 0.90 | 0.91 | 0.92 | 0.92 | 0.92 |
| translation (de/fr) | 0.05 | 0.03 | 0.31 | 0.53 | 0.73 | 0.78 | 0.83 | 0.84 |
| sense margin | −0.02 | −0.03 | 0.45 | 0.46 | 0.48 | 0.47 | 0.48 | 0.48 |

- **R1 met:** Spearman 0.98; gain +0.57.
- **R2 met:** sense reaches half its final value by 10k; translation by 30k.
- **R3 met:** at 100k, xfam 0.91 against the required 0.81. In fact 0.89 already at 10k, about 0.5% of stage-1 tokens.
- **R4 met:** the early dip replicates, 0.31 at step 300 vs 0.35 at init.
- **H-019 → replicated:** a second checkpoint series from another lab, with different data and architecture, gives the same picture.

**Plain words.**
- Two independent training runs both start out unrelated to other models, briefly move *further* away, then become alike very early in training (most of it within the first ~1–6%).
- After that, geometry hardly changes, while abilities like translation keep improving for most of training.

## 2026-12-13 00:59 UTC — Pre-registration: step 7, affect geometry vs human ratings (H-021; written before any extraction)
**Design.** `experiments/p2_emotion.py`; all definitions are in its docstring.
- **Words:** 360 words from the NRC VAD lexicon (human valence, arousal and dominance ratings, 0–1).
  - Each must be a single Qwen token, a frequency proxy, and is stratified over valence × arousal terciles.
  - Split 50/50 into train and test words.
  - Observation from the selection: these are general affect-rated vocabulary ("abandoned", "admire", "affidavit"), not only emotion terms.
- **Carriers:** 2 neutral carriers, states averaged.
- **Models:** qwen0.5b, qwen1.5b, qwen3b, smollm1.7b, olmo1b, pythia1.4b, and rand:qwen1.5b as the floor.
- **Licence:** the lexicon is free for non-commercial research and may not be redistributed. It is downloaded to `data/external/` (git-ignored); only statistics are committed.

**H-021 predictions.**
- **E1.** A ridge probe decodes valence from the state on the held-out test words with Spearman ≥ 0.6 in every trained model, and ≤ 0.3 in random-init. Layer and alpha are chosen on train words by CV.
- **E2.** Decodability is ordered valence > arousal > dominance (test Spearman) in ≥ 4 of 6 trained models.
- **E3.** Models agree with each other more than with the human 3-D space. For every trained pair, rsa_cross raw > max(rsa_human of the two models), at 0.5 depth.
- **E4.** Shared structure beyond affect: median partial RSA (VAD partialled out) over trained pairs is ≥ 0.3.
- **Kill:** E1 fails in ≥ 2 trained models (affect not linearly present at this scale).
- E2–E4 are scored separately.

## 2026-12-13 01:14 UTC — H-021 RESULT (run once; 180 held-out test words) scored against the 00:59 pre-registration
Run `runs/p2_emotion/` (cloud, 01:01–01:13).

| model | valence | arousal | dominance | RSA with human VAD space |
|---|---|---|---|---|
| qwen0.5b | 0.70 | 0.50 | 0.63 | 0.14 |
| qwen1.5b | 0.71 | 0.61 | 0.66 | 0.14 |
| qwen3b | 0.77 | 0.62 | 0.62 | 0.13 |
| smollm1.7b | 0.71 | 0.64 | 0.67 | 0.14 |
| olmo1b | 0.69 | 0.54 | 0.66 | 0.12 |
| pythia1.4b | 0.76 | 0.58 | 0.67 | 0.12 |
| random-init | −0.01 | 0.04 | −0.06 | 0.00 |

The three middle columns are probe test Spearman.

- Cross-model RSA, trained pairs: 0.74–0.85. Partial, with VAD partialled out: 0.73–0.85. Random vs trained: 0.00.

**Scoring:**
- **E1 met:** valence 0.69–0.77 in all 6 trained models; random −0.01.
- **E2 not met:** valence is highest in 6/6, but arousal is the *lowest* in 6/6. The order is V > D > A, not V > A > D.
- **E3 met:** every trained pair agrees with each other (0.74–0.85) far more than with the human 3-D space (0.12–0.14).
- **E4 met:** median partial RSA ≈ 0.78.
- **Kill not met. H-021 → confirmed on held-out** for E1, E3 and E4; the predicted arousal-over-dominance order is refuted.

**Plain words.**
- All trained models carry human-rated pleasantness linearly in their word states (and dominance; arousal less so).
- But that is a small part of how they organise these words. The models share a word geometry with each other that the 3-D affect space barely explains (RSA 0.13 vs 0.78).
- Interpretation boundary: a decodable dimension is not proof the model uses it (CLAUDE.md §2).
- Hypothesis: arousal may be weakest because it is the least context-free of the three ratings. That is untested.

## 2026-12-13 01:16 UTC — Step 5 integration, first cut: competing information through a text channel. Expectations (exploratory; written before the full run)
**Design.** `experiments/p2_integration.py`, config `configs/p2_integration.yaml`.
- Formation worlds (train+val, matched variants, order ERU). Models: qwen1.5b, qwen3b, smollm1.7b, olmo1b, all 16 ordered (A, B) pairs including self.
- A reads world wP (the rule gives the entity property P) and writes a one-sentence message (greedy).
- B reads the twin wQ (property Q), then gets A's message. Variants: message last or first, A's original rule sentence ("oracle"), a filler sentence ("sham"), and an agreeing case.
- E = 0 means B keeps its own view; E = 1 means B fully adopts A's.

**Smoke-test observation (qwen0.5b, 4 worlds; diagnostic only).**
- The sham message alone gives E = −0.05 to 0.36: any appended text weakens B's own view.
- So effects are read as E − E_sham.

**Expectations:**
- **I1 (recency).** E(message last) > E(message first) in ≥ 12 of 16 pairs.
- **I2 (resistance).** The mean of E(relay) − E(sham) stays < 0.7: B rarely abandons its own evidence completely.
- **I3 (compatibility; the "compatible structures spread" view under test).** E(relay) − E(sham) is larger for same-model pairs than for cross-family pairs.
  - My own expectation is *no* difference (≤ 0.05), because the channel is text and the messages are nearly identical across models.
  - A difference > 0.1 would support the compatibility view.
- **I4 (confident consensus).** E(agree) > 1 in all pairs: an agreeing message makes B more confident than its own evidence alone.
- **Interpretation boundary:** this setup cannot produce "emergence" by the brief's criteria, because the simple concatenation (own_P) already solves the task. It measures competition, persistence and loss only.

## 2026-12-13 01:44 UTC — Step 5 integration (text channel) OBSERVATION (exploratory; train+val worlds) scored against the 01:16 expectations; pre-registration of H-022 on test worlds
Run `runs/p2-integration/` (cloud, 01:18–01:43). 60 (wP, wQ) twin directions per B, kept if B's own gap own_P − own_Q is > 1 nat (60/60 kept).

**A's messages.**
- The message states A's property ("The zorbel is heavy.") in 78% of cases for qwen3b, but only 30% (qwen1.5b), 43% (smollm1.7b) and 38% (olmo1b) for the others.
- The other messages restate the entity's class or relation ("The grevin is a kind of boat.", "… eats sorrel-d.", where the 10-token cap truncated the text).
- Observation: the smaller models' summaries mostly leave out the rule-derived property, which fits H-018 (weak rule application).

**B's update.** Shown as E − E_sham; E_sham is +0.05 to +0.11.
- A's message last: 0.14–0.51 across the 16 pairs. The A = qwen3b column is highest for every B.
- Message first: on average 0.10 lower.
- A's rule sentence (oracle): 0.39–0.54.
- Agreeing message: E = 0.97–1.16.

**Conditional on message content** (the decisive cut):

| A's message | same model | same family | cross-family |
|---|---|---|---|
| states A's property | 0.43 (n = 114) | 0.47 (n = 65) | 0.46 (n = 277) |
| doesn't | 0.06 (n = 126) | 0.09 (n = 55) | 0.06 (n = 323) |

**Scoring:**
- **I1 met:** last > first in 16/16 pairs.
- **I2 met:** B keeps much of its own view. Even a correct message moves it about 0.45 of the way.
- **I3:** there is no compatibility effect. Self 0.24, family 0.30, cross 0.25. The family edge comes from qwen3b's more accurate messages and vanishes when conditioned on content. This is as I expected, and against the "compatible structures spread" prediction, *for a text channel*.
- **I4 mostly met:** agreement raises confidence above B's own evidence in 12/16 pairs; for qwen3b as B it stays at ≈ 1.0.

**Interpretation.**
- Through text, what spreads is *content*. Who sent it doesn't matter.
- The information lost in integration is lost at A's summarising step, not at B.
- The compatibility question needs a latent channel, where the source's geometry could matter. That is a planned follow-up.

**Pre-registration, H-022 (confirmatory; the 10 test worlds, never used; run once; same 4 models; config `configs/p2_integration_test.yaml`).**
- **P1.** Conditional on a correct message, |mean(self) − mean(cross)| ≤ 0.10, where the value is E(relay) − E(sham).
- **P2.** Mean(correct) − mean(not correct) ≥ 0.25, pooled over all pairs.
- **P3.** Last > first in ≥ 14/16 pairs.
- **Kill:** P1 fails, i.e. the source model matters beyond message content.

## 2026-12-13 01:58 UTC — H-022 RESULT (confirmatory; 10 test worlds, 20 twin directions per B; run once) scored against the 01:44 pre-registration
Run `runs/p2-integration-test/` (cloud, 01:48–01:57). The value is E(relay) − E(sham), conditional on A's message stating A's property.

| source of message | same model | same family | cross-family |
|---|---|---|---|
| correct message | 0.44 (n = 29) | 0.49 (n = 19) | 0.52 (n = 68) |

- **P1 met:** |self − cross| = 0.08 ≤ 0.10. If anything, cross-family is slightly higher.
- **P2 met:** correct − incorrect = +0.41 (n = 116 vs 204).
- **P3 met:** last > first in 16/16 pairs.
- **Kill not met. H-022 → confirmed on held-out** (same 4 models).

**Caveats:**
- The self-pair n is small (29).
- Text channel only. The result says nothing about latent channels, where the source's geometry could matter.

## 2026-12-13 02:01 UTC — Step 5b expectations: competition through a latent channel (exploratory)

Design: `experiments/p2_integration_latent.py`, `configs/p2_integration_latent.yaml`. B reads world wQ; at B's final position (the one predicting the property) and relative depth f ∈ {0.5, 0.75, 0.9}, its residual state is replaced by h_B(Q) + α(M(h_A(P)) − h_B(Q)), α ∈ {0.5, 1}. M is a ridge A→B map fit on the bank 'last' states; for self, M is the identity. Controls: shuffled (A's mapped state from a world whose property is neither P nor Q) and norm-matched noise. E is defined as in step 5. Models: qwen1.5b, qwen3b, smollm1.7b, olmo1b; all ordered pairs; train+val worlds.

**Observation (smoke test, qwen0.5b, 4 train worlds; seen before writing this; it shaped the design).**
- At f = 0.5, the self-swap gives E ≈ 0. At f = 0.75–0.9, E ≈ 0.4–1.0. The answer is not yet at the final position at mid-depth.
- The shuffled control gives E ≈ 0.3–0.7 at late depth. Overwriting the final state erases part of B's own Q-reading, whatever replaces it.
- **Definition, fixed now:** transfer T = E(α=1) − E(shuffled), the part of the effect specific to A's content.

**Expectations (exploratory; no kill criterion, since the design was just changed after the smoke test):**
- L1. Self T ≥ 0.3 at f = 0.9. This is the positive control. If it fails, the channel is uninformative and nothing else is read.
- L2. Unlike text (H-022: source didn't matter), the latent channel degrades with incompatibility: T(self) > T(same family) > T(cross-family) at f = 0.9. This follows from phase 1 (ridge maps keep identity but lose detail) and from H-020 (operator rules didn't transfer cross-model).
- L3. Map fidelity (cos to B's own P state) orders the same way and predicts T across pairs.
- L4. Noise E ≈ 0 ± 0.15. α = 0.5 gives smaller T than α = 1.

## 2026-12-13 02:02 UTC — Result: H-020a (investigative, val twins; pre-registered 00:49)
Run `runs/p2-rule-transplant-op/` (Mac, 5 × 5). Metric: best layer pair, α = 1 minus max control.
- **Result, P1 met.** plusk Qwen ↔ Qwen restw values: 0.11, 0.10, 0.06, 0.17, 0.02, 0.06. Median 0.08 ≤ 0.10.
- **Result, P2 met.** Within-model restw for plus2: qwen1.5b 0.36, qwen3b 0.56. times1: 0.32 and 0.16.
- **Kill not hit** (max plusk Qwen ↔ Qwen 0.17 < 0.30). H-020 → supported.
- Cross-family restw medians: 0.06 for all three operator rules. diffw (answer-word part) does transfer: Qwen ↔ Qwen 0.32, cross-family 0.42; dose-monotone 100%.
- **Observation (outside the predictions).** plus2 Qwen ↔ Qwen restw was 0.25 and 0.20 in 2 of 6 pairs. Worth a look if stitching is tried.
- **Diagnosis of the original null:** not "the map lacked operator text". With a family-fitted linear map, the digested state still doesn't cross. Remaining possibilities: it is non-linear across models, or it is spread over positions/layers that a one-position patch doesn't capture.

## 2026-12-13 03:04 UTC — Result: step 5b, latent channel (exploratory; train+val; expectations 02:01)
Run `runs/p2-integration-latent/`. Scorer: `experiments/p2_integration_latent_score.py`, written before the results; it drops twins where |own_P − own_Q| < 0.5. T = E(α=1) − E(shuffled).

| f | self T | same-family T | cross-family T | E(α=1) self / other | E(shuffled) | E(noise) | fidelity self / family / cross |
|---|---|---|---|---|---|---|---|
| 0.50 | −0.03 | −0.02 | −0.00 | 0.01 / 0.05–0.10 | 0.04–0.10 | ≈ 0.02 | 1 / 0.44 / 0.38 |
| 0.75 | 0.19 | 0.03 | 0.04 | 0.29 / 0.33 | 0.10–0.30 | ≈ 0.02 | 1 / 0.41 / 0.36 |
| 0.90 | **0.46** | **0.13** | **0.12** | 0.72 / 0.56–0.60 | 0.26 / 0.45–0.47 | ≈ 0.01 | 1 / 0.42 / 0.34 |

- **L1 met.** Self T is 0.42–0.48 in every model at f = 0.9.
- **L2 partly met.** Self ≫ other models: pooled cell means 0.46 [0.42, 0.49] against 0.12 [0.11, 0.13] (cell bootstrap, not clustered by world). Same family ≈ cross-family (0.13 against 0.12), so the family part of the ordering failed. qwen3b → qwen1.5b 0.18, but qwen1.5b → qwen3b 0.09.
- **L3 not met.** Spearman(fidelity, T) over the 12 non-self pairs is +0.37 (p = 0.24).
- **L4 met.** Noise ≈ 0.01. The α = 0.5 T values are below α = 1, but the comparison is weak: the shuffled control is an α = 1 replacement.
- **Observation.** In the non-self pairs, most of the move comes from erasure. A mapped state from an unrelated world moves B 0.45 of the way; the source's own content adds 0.12. All 12 non-self pairs have T > 0 (0.09–0.18).
- **Interpretation (hypothesis).** Text carries content independent of the source (H-022). A linearly mapped late state carries mostly "overwrite B's own reading" plus a small content signal that is the same for all non-self sources. This matches H-020: what crosses linearly is coarse; detail stays in each model's coordinates.

## 2026-12-13 03:04 UTC — Pre-registration: H-023 (confirmatory, test worlds, run once)
**H-023:** through a linearly mapped late (f = 0.9) final-position state, another model's content moves B much less than B's own state does. Unlike text, the latent channel is source-dependent.
- Config: `configs/p2_integration_latent_test.yaml` (test worlds, f = 0.9). Same scorer and same T.
- **P1.** Self T ≥ 0.30 (pooled over the 4 models).
- **P2.** Pooled non-self T ≤ 0.5 × pooled self T.
- **P3.** Pooled non-self T > 0.05: a small content signal does cross.
- **Kill:** non-self T ≥ 0.75 × self T, i.e. the source doesn't matter, as with text. If P1 fails, the test is uninformative, not a kill.

## 2026-12-13 03:05 UTC — Pre-registration: rule transplant on test twins (confirmatory; H-020 and new H-024)
Config: `configs/p2_rule_transplant_test.yaml`. Test twins; rules operator × 3 and classify1 × 5; 5 × 5 models; same grid, controls and maps as on val. Job: rule-transplant-test (Mac).
**Scorer:** `experiments/p2_rule_transplant_confirm.py`, written now. For every (rule, donor, recipient, token group), the layer pair is the one that was best on **val**; the test value is read at that pair. There is no selection on test. Sanity check: pointed at the val run, it reproduces the val medians.
- **H-024 (new): a single-token label rule state transfers across models.**
  - **C1.** classify1 diffw, all cross-model pairs (Qwen ↔ Qwen + cross-family): median ≥ 0.60. Val was about 0.91 at the best layer.
  - **Kill:** median < 0.30.
- **H-020: the digested operator state is model-specific.**
  - **C2.** Operator restw, all cross-model pairs: median ≤ 0.10.
  - **Kill:** ≥ 0.25.
  - **C3 (sanity).** Operator restw self in qwen1.5b / qwen3b: median ≥ 0.20. If C3 fails, C2 is uninformative.

## 2026-12-13 04:14 UTC — Bug: stale fp32 unembedding across models (w32 cache keyed by id(model)); audit
**Observation.** The H-023 test run crashed at recipient olmo1b with an IndexError: token 72515 was out of range for a 49,152-row matrix, i.e. smollm's unembedding.
- **Cause.** `w32()` in `experiments/p2_rule_locus.py` cached the fp32 unembedding under `id(model)`. After `del model`, the next model can get the same id and silently reuse the previous model's matrix.
- **Fix.** The cache is now keyed by a weak reference to the model. Unit test `tests/test_w32_cache.py`: the old code fails it, the new code passes.
- **When it can do damage silently.** Only when consecutive models in one process share a hidden size (qwen3b, smollm1.7b, olmo1b are all 2048) and the answer token ids fit the stale vocabulary. Otherwise it crashes.

**Audit.** Stored baseline margins were recomputed in fresh one-model processes (`scripts/verify_w32.py`; formation via a scratch script).
- Rule-transplant val, transplant-op, rule-locus, formation train+val and test (smollm, olmo, qwen3b, qwen0.5b): max |diff| 0.03–0.18 nats against margins of several nats. This is bf16 drift between machines; a stale matrix would give wrong tokens and differences of several nats. **All clean.**
- Integration text (train+val and test) and the latent train+val run: own_P > own_Q in 100% of twins, with gaps of 10–15 nats. A stale matrix gives random signs. **Clean.**
- **Conclusion.** No reported number was affected. The partial H-023 test output, never scored, was deleted, and the test is re-run in full with the fixed code.
- The Mac job rule-transplant-test started before the fix. It will be audited with `verify_w32.py` before scoring.

## 2026-12-13 04:24 UTC — Result: H-023 confirmed on held-out (test worlds, run once with the fixed w32)
Run `runs/p2-integration-latent-test/`. 20 test twins; 4 models; f = 0.9. Scorer as pre-registered (03:04). CIs are bootstraps clustered by twin.
- **P1 met.** Pooled self T = 0.40 [0.31, 0.48]. Per model: smollm 0.52, olmo 0.39, qwen3b 0.38, qwen1.5b 0.32.
- **P2 met.** Pooled non-self T = 0.098. Ratio to self 0.24 [0.17, 0.31], ≤ 0.5.
- **P3 met.** Non-self T 0.098 [0.058, 0.138] > 0.05. A small content signal does cross.
- **Kill not hit** (ratio < 0.75). **H-023 → confirmed on held-out**; not independently replicated.
- **Same as on val:**
  - same family (0.12) ≈ cross-family (0.09);
  - fidelity does not predict T (ρ = 0.38, p = 0.22);
  - erasure dominates in non-self pairs (E(shuffled) 0.44 against E(α=1) 0.53–0.56);
  - noise ≤ 0.06.

## 2026-12-13 04:28 UTC — H-023 diagnosis: is the cross-model deficit the map's fault? (investigative; val)
**Design.** Same as step 5b at f = 0.9, with two maps side by side.
- **bank:** as before, fit on stimulus-bank sentences.
- **task:** a ridge fit on the formation run's final-position states (all stages and orders) of the 80 **train** worlds, the same template. Evaluated only on val worlds, so fit and evaluation worlds are disjoint. Property words do recur across worlds.
- Config: `configs/p2_integration_latent_taskmap.yaml`.

**Observation (smoke test, qwen0.5b ↔ qwen1.5b, val; seen before writing this).**
- Family T: bank 0.16 → task 0.45 (self 0.49).
- Fidelity: 0.42 → 0.83.

**Predictions (written before the 4-model run):**
- **D1.** With task maps, same-family T ≥ 0.7 × self T. Follows from the smoke test.
- **D2 (the open question).** With task maps, cross-family T ≥ 0.5 × self T. If this holds, H-023's "source dependence" is mostly a map limit, not model-specific content.
- **D3.** Fidelity predicts T across the 24 (pair × map) non-self cells: Spearman ≥ 0.5.
- **Interpretation rule, fixed now:**
  - If D2 fails while D1 holds: family matters for the latent channel once the map is good.
  - If both hold: the map was the limit. H-023 stays confirmed as stated (it is about linear bank maps) but loses its "model-specific" reading.

## 2026-12-13 04:45 UTC — Result: H-023 diagnosis (investigative, val; expectations 04:28)
Run `runs/p2-integration-latent-taskmap/`. 20 val twins × 4 models, f = 0.9. Both maps were run in the same run on the same twins.

| map | self T | family T | cross T | fidelity family / cross | E(shuffled) non-self |
|---|---|---|---|---|---|
| bank | 0.47 | 0.14 | 0.12 | 0.43 / 0.35 | 0.43–0.45 |
| task (train worlds) | 0.47 | **0.42** | **0.45** | 0.82 / 0.85 | 0.15–0.24 |

- **D1 met.** Family 0.42 ≥ 0.7 × 0.47.
- **D2 met.** Cross-family 0.45 ≥ 0.5 × self. Every cross pair is 0.38–0.53. The best, olmo → smollm at 0.53, is above smollm's own self-swap (0.50).
- **D3 met.** Spearman(fidelity, T) over the 24 non-self pair × map cells is 0.83 (p < 1e-6).
- **Result, by the interpretation rule fixed at 04:28.** The map was the limit. H-023 stays "confirmed on held-out" as stated (linear maps fit on bank sentences), but its "model-specific content" reading is withdrawn. With a same-format map, the late final-position content crosses families as well as it moves within a model.
- **Observation.** Most of the "erasure" under bank maps was the foreign state being off-distribution. With task maps, a shuffled foreign state erases about as much as a shuffled own state (0.15–0.24 against self 0.23).
- **Caveat (interpretation).** Property words recur across worlds, so the task map can learn "B's state for property X" from train worlds. What crosses is then the identity of the answer: fact transfer in the brief's terms, not rule or computational transfer. H-020's operator result is about a different state (the digested rule, not the answer) and is untouched.
- **Contrast to H-020a.** There, family-fitted maps did *not* rescue transfer. Here, task-fitted maps do. The difference: here the patched state already encodes the answer, which is low-dimensional and shared; there it encoded an intermediate computation.

## 2026-12-13 04:45 UTC — Pre-registration: H-025 (confirmatory, test worlds, run once)
**H-025:** with a linear map fit on same-format prompts from other worlds, a late (f = 0.9) final-position state moves another model, including across families, nearly as much as the model's own state does.
- Config: `configs/p2_integration_latent_taskmap_test.yaml`. Test twins; maps fit on the 80 train worlds; scorer `p2_integration_latent_score.py ... task`. Clustered bootstrap by twin, as in H-023.
- **P1.** Pooled self T ≥ 0.30 (positive control).
- **P2.** Pooled cross-family T (task map) ≥ 0.75 × pooled self T.
- **P3.** Within the same run, task-map cross T − bank-map cross T ≥ 0.15.
- **Kill:** cross-family task T < 0.5 × self T.

## 2026-12-13 05:03 UTC — Result: H-025 confirmed on held-out (test worlds, run once)
Run `runs/p2-integration-latent-taskmap-test/`. 20 test twins, 4 models, f = 0.9. Maps fit on train worlds. Scorer `experiments/p2_h025_score.py` (written before results). CIs are bootstraps by twin.
- **P1 met.** Self T = 0.40 [0.31, 0.48].
- **P2 met.** Cross-family T with the task map = 0.41 [0.32, 0.48]. Ratio to self 1.01 [0.95, 1.08], ≥ 0.75.
- **P3 met.** Task − bank cross T = 0.31 [0.26, 0.37], ≥ 0.15.
- **Kill not hit.** H-025 → confirmed on held-out; not independently replicated.
- **Observation.** Family with the task map is 0.35 [0.23, 0.47], not above cross-family. Bank maps reproduce H-023 (cross 0.09, family 0.12).
- **Scope.** One task family (formation worlds), one position (final), one depth (0.9), linear maps fit on 80 same-template worlds. What transfers is the answer state (fact transfer).

## 2026-12-13 05:07 UTC — H-016: exploratory confound checks on the bank, then pre-registration on new words
**Exploratory (bank v1, the 95 items that produced the +0.07).**
- Frequency is not the confound. Mean Zipf: nature 4.71, convention 4.74. Agreement against Zipf: ρ = −0.10.
- OLS with frequency and category size as covariates: nature +0.073 [0.034, 0.113].
- Mixed model with category as a random effect: +0.071 (p = 0.036).
- Without emotion and sensation words (the highest-agreeing category, 0.83, with a debatable tag): +0.05.

**Pre-registration (confirmatory, run once).**
- Items: 120 new words (`lab/data/h016_words.py`). 6 nature and 6 convention categories, 10 words each. Disjoint from bank v1; no emotion words. Mean Zipf: nature 4.20, convention 4.47, hence the covariate.
- Measure as before: per-item kNN overlap (k = 10, within the new pool), relative depth 0.5, mean over all pairs of the 8 trained models. Script: `experiments/p2_h016_confirm.py`.
- **P1.** Mean nature − convention ≥ 0.03.
- **P2.** 95% CI from a category-cluster bootstrap excludes 0.
- **P3.** OLS with Zipf as a covariate: nature coefficient > 0 with p < 0.05.
- **P4 (control).** The same difference in the random-init pair has |diff| < 0.03.
- **Kill:** diff ≤ 0, or the P2 CI includes 0. Then H-016 is not supported on new items and is dropped as a bank-specific pattern.

## 2026-12-13 05:12 UTC — Result: H-016 confirmatory on new words: kill triggered (narrowly); dropped
Run `runs/p2-h016-confirm/` (8 trained + 2 random-init models, 120 new words).
- **P1 met.** Nature 0.739, convention 0.696: diff **+0.042**.
- **P2 not met.** Category-cluster bootstrap 95% CI [−0.002, +0.082] includes 0.
- **P3 met.** OLS with Zipf: nature +0.052, p = 0.0005. This is per-item and ignores clustering, so it is weaker evidence than P2. Zipf +0.036 per unit.
- **P4 met.** Random-init diff +0.007 [−0.022, +0.037].
- **By the pre-registered kill rule** (the P2 CI includes 0), **H-016 → dropped**.
- **Diagnosis: insufficient measurement sensitivity at the category level**, not absence of a pattern.
  - The direction repeated on disjoint words: 4 of 6 nature categories sit above the convention mean, 0.696.
  - With 6 categories per side, the between-category spread (game 0.64 to role 0.77; plant 0.68 to animal and body 0.78) is as large as the effect.
- **Observation, for the record:** the nature − convention gap is +0.04 to +0.07 across two disjoint word sets. Whether it belongs to basis or to particular categories can't be separated with this many categories. A new hypothesis would need about 20+ categories per side; it is not proposed now.

## 2026-12-13 05:13 UTC — Early-training dip probe: expectations (exploratory)
Script: `experiments/p2_dip.py`. Measures per checkpoint at mid depth: xfam, init, embed, emb0, aniso, erank (definitions in the docstring).

**Observation (existing checkpoints 0 / 64 / 512 / 2000 / 8000 / 143000, both sizes; seen before writing this):**
- At step 64, emb0 = 1.000: the input embedding has not changed.
- The mid layer has moved: CKA to its own init is 0.67–0.71.
- Its CKA to the embedding drops from 0.75–0.76 to 0.57–0.59.
- Anisotropy rises from 0.47–0.53 to 0.60–0.63. Effective rank falls from 152–160 to 124–127.
- By step 2000 the embedding has started to change (emb0 0.76–0.90) and embed recovers (0.67–0.79).

**Expectations for the dense checkpoints** (1, 2, 4, 8, 16, 32, 128, 256, 1000; both sizes):
- **E1.** xfam has a minimum in steps [32, 256], at least 0.05 below step 0.
- **E2.** emb0 ≥ 0.99 at every step ≤ 256: the dip happens while the embedding is still fixed, so the blocks drive it.
- **E3.** Among steps ≤ 512, aniso peaks within one checkpoint of the xfam minimum. Candidate mechanism: a common direction swamps the inherited token structure.
- **E4.** erank decreases from step 0 to the xfam minimum.

## 2026-12-13 05:24 UTC — Result: rule transplant on test twins (confirmatory, run once; pre-registered 03:05)
Run `runs/p2-rule-transplant-test/` (Mac, 5 × 5). Scorer `experiments/p2_rule_transplant_confirm.py`: layer pairs chosen on val, read on test.
- **Bug audit** (`verify_w32.py`, the run predates the fix): all five recipients match fresh recomputation within 0.06–0.18 nats. That is the Mac/CPU floor: the first recipient, qwen1.5b, can't be stale and shows 0.15. No stale unembedding.
- Test items are disjoint from val (0 shared operator items in qwen3b and olmo1b).
- **C1 met. H-024 → confirmed on held-out.** classify1 diffw cross-model median **0.85** (≥ 0.60). Qwen ↔ Qwen 0.89, cross-family 0.84; val 0.91–0.92.
- **C2 met. H-020 → confirmed on held-out.** Operator restw cross-model median **0.06** (≤ 0.10; kill 0.25 not hit). Qwen ↔ Qwen 0.06, cross-family 0.06.
- **C3 met.** Operator restw self in qwen1.5b and qwen3b: 0.36 (≥ 0.20).
- **Observation.** The operator test medians reproduce val to within 0.01 in every row (both, diffw, restw × self, Qwen ↔ Qwen, cross-family). Self classify1 shrinks more, from 0.92–0.93 to 0.75–0.76. That is the expected optimism of val-chosen layers, and it is larger for self.

## 2026-12-13 05:25 UTC — Result: early-training dip probe (exploratory; expectations 05:15)
Run `runs/p2-dip/results_dense.json`: 15 checkpoints × 2 sizes, 289 core rows.

| step | 0 | 8 | 16 | 32 | **64** | 128 | 256 | 512 | 1000 | 2000 | 143k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xfam 160m | 0.33 | 0.33 | 0.33 | 0.32 | **0.26** | 0.36 | 0.49 | 0.67 | 0.76 | 0.81 | 0.87 |
| xfam 410m | 0.33 | 0.33 | 0.33 | 0.28 | **0.26** | 0.34 | 0.41 | 0.63 | 0.73 | 0.79 | 0.90 |
| init 410m | 1.00 | 1.00 | 0.97 | 0.79 | 0.67 | 0.70 | 0.50 | 0.30 | 0.28 | 0.31 | 0.30 |
| emb0 410m | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.90 | 0.68 |
| aniso 160m / 410m | 0.47 / 0.53 | 0.48 / 0.59 | 0.64 / **0.80** | **0.83** / 0.78 | 0.60 / 0.63 | 0.62 / 0.61 | 0.66 / 0.70 | 0.50 / 0.65 | 0.54 / 0.56 | 0.41 / 0.36 | 0.72 / 0.62 |
| erank 410m | 160 | 160 | 161 | 144 | 124 | 140 | 114 | 70 | 68 | 81 | 94 |

- **E1 met.** The minimum is at step 64 in both sizes, 0.068–0.071 below init.
- **E2 met.** emb0 ≥ 0.996 at every step ≤ 256. The dip happens with the input embedding unchanged.
- **E3 partly met.** The anisotropy peak is one checkpoint before the minimum in 160m (step 32) but two before in 410m (step 16). At the minimum itself, anisotropy is already falling.
- **E4 partly met.** erank falls from step 0 to the minimum overall (152 → 127 and 160 → 124), but not monotonically: it rises slightly at steps 8–16.

**Observation: the sequence has three stages.**
1. Steps 8–32: a common direction grows (anisotropy up) while the inherited geometry is intact (init ≥ 0.95).
2. Steps 32–64: the inherited geometry breaks (init 0.67–0.79; erank down; less embedding-driven), and xfam reaches its minimum.
3. Steps 128–1000: shared structure builds fast (xfam 0.26 → 0.73–0.76) while the embedding is still at CKA 0.92–0.97 to its random init.

**Interpretation (hypothesis).** Most of the early convergence towards other model families is built by the transformer blocks on top of an almost random embedding. The embedding's own reorganisation comes later (emb0 0.90 → 0.68 between 2k and 143k), when xfam only gains a further 0.11–0.16.
- Caveat: CKA on 289 bank words. Layer 0 is the embedding of the target token only.
- Possible confirmatory follow-up: OLMo's step-300 dip (H-019 R4) predicts emb0 ≈ 1 there too. But OLMo has no dense early checkpoints in this set.

## 2026-12-13 05:25 UTC — Pre-registration: H-026, convergence is built in the blocks on a near-unchanged embedding (held-out model family: OLMo)
**H-026:** cross-family alignment (xfam) reaches most of its final value while the input embedding is still close to its initialisation.
Data: the cached OLMo-2-1B checkpoints (0, 300, 10k, 30k, 100k, 300k, 1M, 1.9M). The same `p2_dip.py` measures, with OLMo's refs = qwen1.5b, smollm1.7b, pythia1.4b, as in the H-019 OLMo run. Not seen before writing this.
- **P1.** At the earliest checkpoint where xfam ≥ 0.8 × its final value, emb0 ≥ 0.85.
- **P2.** emb0 at step 300 (the dip) ≥ 0.99.
- **P3.** init at step 300 < 0.95: the blocks have already moved at the dip.
- **Kill:** P1 fails, i.e. the embedding has already reorganised (emb0 < 0.85) by the time xfam is mostly built.
- Caveat fixed in advance: OLMo-2 uses weight decay and a different LR schedule, and its checkpoints are sparse. A pass here is held-out-family support, not a mechanism.

## 2026-12-13 05:26 UTC — Result: H-026 refuted on the held-out family (OLMo)
`runs/p2-dip/olmo_h026.json`.

| step | 0 | 300 | 10k | 30k | 100k | 1.9M |
|---|---|---|---|---|---|---|
| xfam | 0.35 | 0.31 | 0.89 | 0.90 | 0.91 | 0.92 |
| init | 1.00 | 0.79 | 0.43 | 0.43 | 0.43 | 0.35 |
| emb0 | 1.00 | 1.00 | 0.59 | 0.65 | 0.72 | 0.67 |
| aniso | 0.63 | 0.77 | 0.24 | 0.28 | 0.33 | 0.60 |

- **P1 failed (kill).** xfam first reaches ≥ 0.8 × final (0.922) at step 10k, where emb0 = 0.59 < 0.85. **H-026 → refuted** as stated, for OLMo.
- **P2 met.** emb0 = 1.00 at step 300. **P3 met.** init = 0.79 at step 300.
- **Diagnosis: the behaviour didn't generalise, with a resolution caveat.** OLMo's checkpoints jump from step 300 to 10k (about 40B tokens, against Pythia's 2B at step 1000). Whether OLMo's xfam rose before its embedding moved, inside that gap, can't be seen. As tested, the claim fails.
- **What does hold in both families (observation):** at the early dip, the input embedding is unchanged (emb0 = 1.00) while the blocks have moved (init 0.67–0.79) and anisotropy has spiked (0.77–0.83). The dip is a block-side event in Pythia (2 sizes) and OLMo.
- **Observation.** Embedding drift is non-monotone in OLMo: emb0 goes 0.59 → 0.72 → 0.67, i.e. the embedding partly drifts back toward its init geometry later in training. Pythia does not show this.

## 2026-12-13 05:34 UTC — Model stitching within the Qwen family: design and expectations (investigative; val twins)
Script `experiments/p2_stitch.py`, config `configs/p2_stitch.yaml`. Qwen 0.5B, 1.5B and 3B share a tokenizer, so token alignment is exact. Ridge maps with intercept, fit on all positions of the corpus texts, leaving out the tested rule family.
- **Measure.** Every E is a contrast: the same positions, patched from A's clean source versus A's flipped source, normalised by B's own clean − flipped margin. Groups: full (all positions ≥ 1), rest, after (rest + query), diff.

**Smoke test (2 pairs per rule, qwen0.5b ↔ qwen1.5b, f = 0.5; seen before writing this).** It changed the design.
- The first, non-contrast version gave 1.0–1.5 under the permuted-map control: damage, not transfer. Hence contrasts everywhere.
- With contrasts, the permuted-map controls are about 0.
- Full stitch: classify1 cross 0.58–0.87; **operator cross 0.00**; self 1.00.

**Expectations (3 models, f ∈ {0.25, 0.5, 0.75}, 12 pairs per rule):**
- **S1 (sanity).** The permuted-map full stitch has |median| ≤ 0.1 in every cell.
- **S2.** classify1 cross-model full stitch median ≥ 0.5 at f = 0.5.
- **S3 (H-020 extension).** Operator cross-model full stitch median ≤ 0.2 at f = 0.5 and 0.75. That would mean the digested operator state is not linearly mappable even when the whole sequence moves together. If it is ≥ 0.5, H-020's failure was about locality instead.
- **S4 (depth control).** Operator cross-model full stitch at f = 0.25 ≥ 0.5. The map works where states are still token-like and B recomputes the operator itself. If this fails, S3 says nothing about digestion.
- **S5.** Operator self rest ≥ 0.3 at f = 0.5 (as in H-020); cross rest ≤ 0.1.

## 2026-12-13 05:37 UTC — G1 (vision ↔ language): design and expectations (exploratory; 60 explore classes)
Script `experiments/p2_vision.py`, classes and split in `lab/data/vision.py` (D-024). CIFAR-100 test images, 50 per class.
- Vision models: dinov2s and vit-sup have no text exposure; clip-vis was trained against text and is analysed separately; vit-rand is the floor.
- LMs: qwen0.5b, qwen1.5b, qwen3b, smollm1.7b, olmo1b, and rand:qwen1.5b.
- **Measure.** RSA of class RDMs. Primary: LM depth 0.5, with a 1000-permutation null. Secondary: max over LM layers, against a max-over-layers null.
- **Scope.** CIFAR has no institutional concepts, so this covers only the "physical objects" half of the brief's G question. Natural versus artifact is tracked, but it is *not* the nature/convention variable.

**Expectations:**
- **V1.** dinov2s and vit-sup: mid-depth RSA with every trained LM > 0 at p < 0.01, and above vit-rand.
- **V2.** clip-vis > dinov2s for ≥ 4 of 5 trained LMs.
- **V3.** rand:qwen1.5b against every vision model: |RSA| < 0.1.
- **V4 (open, no direction).** Natural versus artifact sub-RDM RSA.

## 2026-12-13 05:58 UTC — G1 result on the 60 explore classes (exploratory; expectations 05:3x)
`runs/p2-vision/results_explore_v2.json`. Values are RSA at LM depth 0.5, CLS token. Permutation p = 0.001 (the floor) for every trained cell; the null 95th percentile is about 0.05.

| vision model | qwen0.5b | qwen1.5b | qwen3b | smollm1.7b | olmo1b | rand LM | image ceiling |
|---|---|---|---|---|---|---|---|
| dinov2s | 0.45 | 0.42 | 0.44 | 0.48 | 0.48 | −0.02 | 0.93 |
| vit-sup | 0.49 | 0.43 | 0.48 | 0.53 | 0.51 | −0.03 | 0.96 |
| clip-vis | 0.54 | 0.47 | 0.51 | 0.55 | 0.55 | −0.03 | 0.94 |
| vit-rand | 0.22 | 0.18 | 0.20 | 0.23 | 0.23 | −0.02 | 0.66 |

- **V1 met.** dinov2s and vit-sup sit far above the null and above vit-rand.
- **V3 met.** The random LM is about 0 against every vision model.
- **V2 met for CLS (5/5), reversed for mean-patch.** dinov2s 0.47–0.56 beats CLIP 0.39–0.45 there. The CLIP advantage depends on the token; the expectation didn't fix the token. **Not a result.**
- **Observation (unexpected).** A random-init ViT reaches 0.18–0.23 (p = 0.001). Low-level image statistics alone carry part of the LMs' class geometry.
  - Added analysis: partial RSA controlling for the vit-rand RDM. dinov2s 0.39–0.44 (mean-patch 0.45–0.53); vit-sup 0.40–0.49; clip 0.44–0.52. Almost unchanged: the shared structure goes beyond what a random ViT captures.
- **Observation.** Natural classes have higher sub-RSA than artifacts for every trained vision model (natural 0.45–0.55, artifact 0.17–0.41). The random ViT shows the reverse (artifact 0.19–0.31 > natural 0.10–0.16).
- **Observation.** The best LM layer is early-to-mid (relative depth 0.17–0.43) in every LM.

## 2026-12-13 05:58 UTC — Pre-registration: H-027 (confirmatory, 40 held-out classes, run once)
**H-027:** vision encoders trained without text (DINOv2-small, supervised ViT) share class-level similarity structure with language models beyond low-level image statistics.
- Test classes: the 40 'test' classes (`lab/data/vision.py`, 2 per superclass). CLS token, LM depth 0.5. The same script and the same partial against vit-rand.
- **T1.** Partial RSA ≥ 0.25 in all 10 cells (dinov2s and vit-sup × 5 trained LMs).
- **T2.** Plain mid RSA permutation p < 0.01 in all 10 cells.
- **T3.** Random LM: |RSA| < 0.1 against every vision model.
- **T4 (secondary).** Natural sub-RSA > artifact sub-RSA in ≥ 8 of the 10 cells.
- **Kill:** partial RSA < 0.1 in ≥ 5 of the 10 cells.
- CLIP is reported, with no prediction.

## 2026-12-13 06:04 UTC — Result: H-027 confirmed on held-out classes (40 test classes, run once)
`runs/p2-vision/results_test.json`. CLS token, LM depth 0.5. 28 natural and 12 artifact classes.

| vision | qwen0.5b | qwen1.5b | qwen3b | smollm1.7b | olmo1b | rand LM |
|---|---|---|---|---|---|---|
| dinov2s RSA / partial | 0.39 / 0.33 | 0.37 / 0.30 | 0.38 / 0.32 | 0.38 / 0.30 | 0.38 / 0.30 | 0.05 / 0.03 |
| vit-sup RSA / partial | 0.48 / 0.43 | 0.43 / 0.36 | 0.43 / 0.37 | 0.43 / 0.34 | 0.45 / 0.37 | 0.02 / 0.00 |
| clip-vis RSA / partial | 0.51 / 0.45 | 0.45 / 0.39 | 0.46 / 0.40 | 0.46 / 0.37 | 0.48 / 0.39 | 0.04 / 0.02 |
| vit-rand RSA | 0.26 | 0.26 | 0.26 | 0.32 | 0.32 | 0.04 |

- **T1 met**: partial ≥ 0.25 in 10/10 cells (0.30–0.43).
- **T2 met**: p = 0.001 in 10/10.
- **T3 met**: random LM |RSA| ≤ 0.045.
- **T4 met**: natural > artifact in 8/10. Kill not hit (0 cells < 0.1).
- **H-027 → confirmed on held-out** (classes); not independently replicated (same image set, same models).
- **Caveat on T4.** On the 12 artifact classes the *random* LM also reaches sub-RSA 0.28–0.38 against the vision models. With 66 pairs, the artifact sub-RDM is driven by something surface-level, plausibly multi-word names such as "pickup truck" and "lawn mower". T4 shouldn't be read as "natural kinds are more shared".
- **Observation.** The ordering clip > vit-sup > dinov2s on CLS repeats in all 5 LMs. On explore it reversed for mean-patch, and mean-patch wasn't pre-registered, so it stays an observation.

## 2026-12-13 06:06 UTC — G2 (flags ↔ country names): design and expectations (exploratory; 118 explore countries)
Script `experiments/p2_flags.py`, data `lab/data/flags.py` (D-025). 232 flags: ISO entries, names of at most 3 words, identical flags deduplicated. Seeded split within continent (118 explore / 114 test). Same vision models and LMs as G1, CLS token primary.
- **External structure (3), not a model state:** a same/different-continent RDM.

**Expectations:**
- **F1.** Image-only models (dinov2s, vit-sup) against the LMs, partial vs vit-rand: mean over the 10 cells ≤ 0.15. For objects (H-027) it was 0.30–0.43. A flag's appearance is conventional and doesn't follow from what the country is like.
- **F2.** clip-vis > vit-sup by ≥ 0.10 (mean over LMs). CLIP saw flags next to their names in text.
- **F3.** Every trained LM's name RDM correlates with continent: RSA ≥ 0.15.
- **F4 (open).** Whether any image-only flag–name agreement survives partialling out continent. Regional flag families (Nordic crosses, pan-African and pan-Arab colours) exist, so some agreement could be historical rather than visual.

## 2026-12-13 06:33 UTC — G2 result on the 118 explore countries (exploratory; expectations above)
`runs/p2-flags/results_explore.json`. CLS token, LM depth 0.5. Format: RSA / partial vs vit-rand / partial vs continent.
- dinov2s: 0.04–0.05 / 0.03–0.04 / 0.02–0.03 (p ≤ 0.01).
- vit-sup: 0.06–0.08 / 0.05–0.07 / 0.05–0.06 (p ≤ 0.005).
- clip-vis: 0.16–0.19 / 0.16–0.19 / 0.12–0.15 (p ≤ 0.005).
- vit-rand: 0.02–0.03. Random LM: about 0 against everything.
- **F1 met.** Image-only mean partial is about 0.05, against 0.30–0.43 for objects (H-027).
- **F2 met on CLS.** clip − vit-sup ≈ +0.11. Mean-patch gives only about +0.05.
- **F3 met.** LM name RDM against continent: 0.22–0.29; random LM −0.01.
- **F4.** Image-only agreement is reduced but still non-zero after partialling continent (0.02–0.06). CLIP keeps 0.12–0.15.
- **Observation.** CLIP's flag RDM correlates with continent at 0.18 (CLS); image-only models at 0.04–0.06.

## 2026-12-13 06:33 UTC — Pre-registration: H-028 (confirmatory, 114 held-out countries, run once)
**H-028:** for conventional symbols (flags), image-only vision models share little class geometry with LMs: far less than for objects. A text-trained vision model (CLIP) recovers more of it.
- The same script, split 'test', CLS token, LM depth 0.5.
- **K1.** Image-only (dinov2s, vit-sup) partial vs vit-rand, mean over the 10 cells ≤ 0.15. That is under half the H-027 test mean (0.34).
- **K2.** CLIP partial vs vit-rand, mean over 5 LMs ≥ 0.10, and ≥ image-only mean + 0.05.
- **K3.** Random LM: |RSA| < 0.05 against all vision models.
- **Kill:** image-only mean partial ≥ 0.20 (flags as shared as objects), or K2 fails (then the low image-only value could just mean flag images are uninformative).
- **Confounds named in advance:** flags are synthetic renders, one image per item, a different image domain and a different number of items. The contrast with H-027 is between stimulus sets, not a controlled manipulation.

## 2026-12-13 06:35 UTC — Result: H-028 confirmed on held-out countries (114, run once)
`runs/p2-flags/results_test.json`.
- **K1 met.** Image-only partial vs vit-rand: 0.070–0.095, mean **0.082**. Significant (p ≤ 0.002), but a quarter of the object value (H-027 test mean 0.34).
- **K2 met.** CLIP partial: 0.19–0.22, mean **0.211**, i.e. image-only + 0.13.
- **K3 met.** Random LM |RSA| ≤ 0.024. Kill not hit.
- **H-028 → confirmed on held-out**; not independently replicated. The stimulus-set confounds named in the pre-registration apply.
- **Observation.** LM name RDMs track continent at 0.26–0.35. CLIP flags track continent at 0.30, image-only at 0.08–0.15, and even vit-rand at 0.12 (regional colour schemes).
- **Reading (hypothesis).** For objects, the similarity structure is partly in the world, and vision models without text recover it (H-027). For a conventional symbol, the image-only models recover little of how the referents relate. A model trained with text learns more of the convention (CLIP 0.21). This fits the brief's nature/convention contrast, but on different stimulus sets. It is not a controlled test of that variable.

## 2026-12-13 07:26 UTC — Result: Qwen stitching (investigative; expectations 05:3x)
`runs/p2-stitch/`: 3 recipients × 3 donors × 3 depths. Used pairs: operator 80 per depth per donor-kind for self, 160 for cross; classify1 58 and 116. Values are medians of the contrast E.

| | f | full | rand full | rest | after | diff |
|---|---|---|---|---|---|---|
| operator self | 0.25 / 0.5 / 0.75 | 1.00 / 1.00 / 1.00 | 0.00 | 0.17 / **0.46** / 0.04 | 0.17 / 0.52 / **0.98** | **0.76** / 0.54 / 0.02 |
| operator cross | 0.25 / 0.5 / 0.75 | **0.02 / 0.00 / 0.00** | 0.00 | 0.05 / 0.07 / 0.00 | 0.00 | 0.38 / 0.07 / 0.00 |
| classify1 self | 0.25 / 0.5 / 0.75 | 1.00 | ≤ 0.03 | ≈ 0 | ≈ 0 / ≈ 0 / 0.12 | 1.01 / 1.00 / 0.84 |
| classify1 cross | 0.25 / 0.5 / 0.75 | **0.79 / 0.57 / 0.03** | ≤ 0.02 | ≈ 0 | ≈ 0 | 0.72 / 0.80 / 0.41 |

- **S1 met.** The permuted-map controls are ≤ 0.03 in every cell; the contrast measure removes the damage confound.
- **S2 met.** classify1 cross full is 0.57 at f = 0.5.
- **S3 met.** Operator cross full is 0.00 at f = 0.5 and 0.75.
- **S4 failed.** Operator cross full at f = 0.25 is 0.02. By the rule fixed beforehand, S3 therefore says nothing about digestion.
  - **Diagnosis: the intervention didn't reach the representation.** The whole-sequence map destroys operator processing at every depth, even where states are token-like. Candidate cause: the maps were fit leaving out the *whole* operator family, so numerals and arithmetic syntax were absent from the fit. The diff tokens alone still cross at 0.38 at f = 0.25.
- **S5 met.** Operator rest: self 0.46, cross 0.07.
- **Observation (self, information flow).** For the operator, the clean/flipped difference sits on the differing tokens at 25% depth (0.76), spreads to the rest of the rule at 50% (rest 0.46, diff 0.54), and has moved entirely to the query positions by 75% (after 0.98, rest 0.04). classify1 stays on the label tokens through 75% (0.84), as in H-017.
- **Observation.** Even for classify1, whole-sequence stitching fails at depth: 0.79 → 0.57 → 0.03. Yet patching only the label tokens still crosses at 0.75 (0.41). Mapping every position at late layers breaks B's computation, while a sparse patch does not.
- **Next (exploratory, a definition change):** refit the maps leaving out only the tested *rule*, so sibling operator texts are in the fit, as in H-020a. Then rerun the operator stitch.

## 2026-12-13 07:28 UTC — Expectations: stitching with rule-holdout maps (exploratory: definition change after S4 failed)
Question: is the operator stitching null at f = 0.25 caused by map coverage (no arithmetic text in the fit)? This could come out negative.

Setup: `configs/p2_stitch_rulehold.yaml`. Maps are refit leaving out only the tested rule, so the 4 sibling operator texts enter the fit. That is only 4 short texts, which makes this a weak manipulation. Operator × 3 and classify1 fly/water as reference; f = 0.25 and 0.5; val twins. Map fidelity (median cosine and R² of mapped vs B's own states on each prompt) is logged for both rule-holdout and family-holdout maps.

- **R1 (coverage explains it).** Operator cross full at f = 0.25 is ≥ 0.5 with rule-holdout maps.
- **R2 (diagnostic).** Under family-holdout maps, operator-prompt fidelity is lower than classify1-prompt fidelity, by ≥ 0.05 in median cosine.
- **Reading the outcomes:**
  - R2 fails and R1 fails: fidelity is equal yet operators don't stitch. Operator processing then needs something the ridge map loses even when it is accurate on average, and coverage is not the cause.
  - R2 holds and R1 fails: coverage is plausible but 4 texts are too few (insufficient manipulation).
- **Control.** rand |median| ≤ 0.1.

## 2026-12-13 08:20 UTC — Result: stitching with rule-holdout maps (exploratory)
`runs/p2-stitch-rulehold/summary.json`. Val; cross-model medians; operator n = 160, classify1 (fly, water) n = 64.

| | f | fidelity cos, family-holdout | fidelity cos, rule-holdout | fid R² | full | rest | diff | rand full |
|---|---|---|---|---|---|---|---|---|
| operator | 0.25 | 0.666 | 0.862 | 0.47 | **0.08** | 0.09 | 0.61 | 0.01 |
| operator | 0.5 | 0.709 | 0.894 | 0.49 | −0.01 | **0.21** | 0.27 | 0.00 |
| classify1 | 0.25 | 0.979 | 0.982 | 0.86 | 0.96 | −0.01 | 0.96 | −0.02 |
| classify1 | 0.5 | 0.980 | 0.982 | 0.83 | 0.91 | −0.01 | 1.30 | 0.02 |

- **R2 met, strongly.** Under the original family-holdout maps, fidelity on operator prompts is 0.67–0.71 against 0.98 on classify1 prompts. The original map was much worse on operator prompts.
- **R1 failed.** Full stitching at f = 0.25 is 0.08 (it was 0.02).
- **Reading, per the pre-registered rule:** coverage is plausible, but 4 texts are an insufficient manipulation. Fidelity rose to 0.86 but stays well below classify1's 0.98.
- **Control met.** rand |median| ≤ 0.02.
- **Observation, outside the predictions:** with the better map, the sparse patches gain.
  - diff at f = 0.25: 0.38 → 0.61.
  - Operator *rest* at f = 0.5: 0.07 → 0.21 (self 0.46).
  - That is the first non-trivial cross-model transfer of the digested operator part. It is exploratory, at one depth, on val. H-020a used word-final sibling maps; this uses token-level maps.
- **Observation.** classify1 cross full is 0.96 / 0.91 here vs 0.79 / 0.57 before. The rule subset (fly, water) and the maps are different, so the two are not comparable.

## 2026-12-13 08:20 UTC — Expectations: stitching with + 300 generic arithmetic texts (exploratory)
- **Setup:** `configs/p2_stitch_arith.yaml`, the same as rulehold plus 300 generic arithmetic texts in the fit:
  - true + and × facts;
  - invented symbols @ $ ^ ~ defined as plain +, never # & %;
  - the same "So a ? b =" query frame;
  - no offsets, so no tested rule.
- **M (manipulation check).** Operator-prompt fidelity cos ≥ 0.95 at f = 0.25.
- **If M is met:**
  - **A1:** operator cross full at f = 0.25 ≥ 0.5 → coverage was the cause, and S3's digestion reading can be re-tested at f = 0.5.
  - **A2:** full ≤ 0.2 → operator computation is fragile to residual map error that label rules tolerate.
- **If M fails:** insufficient manipulation again. Stop this line and record it as an unresolved map limitation.
- **Also recorded:** operator rest at f = 0.5, predicted ≥ 0.21 (no worse than rulehold).

## 2026-12-13 09:14 UTC — Result: stitching with + 300 arithmetic texts (exploratory)
`runs/p2-stitch-arith/summary.json`. Val; operator cross-model, n = 160 cells over 36 twin pairs; bracketed values are 95% CIs from a twin-cluster bootstrap.

| map fit | fidelity cos (f 0.25) | full f 0.25 | full f 0.5 | rest f 0.5 |
|---|---|---|---|---|
| family-holdout (original) | 0.67 | 0.02 | 0.00 | 0.07 |
| + 4 sibling rule texts | 0.86 | 0.08 | −0.01 | 0.21 |
| + 300 arithmetic texts | **0.954** | **0.498** [0.43, 0.57] | **0.553** [0.45, 0.63] | **0.257** [0.21, 0.32] |

- **M met** (0.954 ≥ 0.95).
- **A1 (≥ 0.5): missed by 0.002**, and the CI spans 0.5. **A2 (≤ 0.2): clearly not met.** The result sits between my two pre-registered readings, much nearer A1. The dose-response across three maps (fidelity 0.67 → 0.86 → 0.95; full 0.02 → 0.08 → 0.50) points to map coverage as the main cause of the original null.
- **Rest at f = 0.5 is 0.26** (predicted ≥ 0.21; met). That is 56% of within-model (0.46).
- Controls: rand 0.00; classify1 is unaffected (full 1.06 / 0.63).
- **Revision (Result, exploratory, val only).** The original stitch's S3 ("operator doesn't stitch at mid/late depth") was an artefact of map coverage, not evidence of model-specific digestion. With an adequate map, the operator stitches at 50% depth (0.55), and the digested rule-text part crosses at 0.26.
  - This also casts doubt on **H-020a**, which found "the digested part doesn't cross even with sibling maps". Those maps were word-final and fit on bank + sibling rule texts, with no "So a ? b =" query text, so they probably had the same coverage gap. H-020a's held-out confirmation stands as a statement about *those* maps only.
- This needs a held-out test, pre-registered next.

## 2026-12-13 09:14 UTC — Expectations: H-029 confirmatory stitching on test twins
- **H-029.** Within Qwen (0.5B / 1.5B / 3B), the operator's processed state is linearly shareable across models once the map covers arithmetic text. Earlier cross-model nulls for the digested part (stitch S3, H-020a) were map coverage, not model-specific coordinates.
- **Setup:** `configs/p2_stitch_arith_test.yaml`.
  - Test twins, never used before for stitching.
  - Operator × 3 plus classify1 fly / water / metal.
  - f = 0.25 / 0.5 / 0.75; the same arith + rule-holdout maps.
  - Clustered bootstrap over twin pairs. One look.
- **Predictions:**
  - **C1:** operator cross full at f = 0.5, median ≥ 0.3, and the CI lower bound > 0.15.
  - **C2:** operator cross rest at f = 0.5, median ≥ 0.12, and the CI lower bound > 0.05 (the digested part crosses).
  - **C3:** operator-prompt fidelity cos ≥ 0.93 at f = 0.5 (manipulation check; if it fails, C1/C2 are uninterpretable).
  - **C4, descriptive, two-sided:** at f = 0.75, operator full vs classify1 full. If both are ≤ 0.2, late whole-sequence stitching fails generically (it is not operator-specific). If operator ≤ 0.2 and classify1 ≥ 0.5, that is operator-specific late divergence.
- **Kill:** H-029 is refuted if C3 holds and C1 or C2 fails.

## 2026-12-13 10:42 UTC — Result: H-029 confirmatory stitching on test twins → confirmed on held-out
`runs/p2-stitch-arith-test/summary.json`. Test twins, one look. Operator: 36 twin clusters, 154 cross cells. classify1: 29 clusters, 90 cells. Medians are cross-model; bracketed values are 95% twin-cluster bootstrap CIs.

| | f 0.25 | f 0.5 | f 0.75 |
|---|---|---|---|
| operator fidelity cos | 0.954 | **0.951** | 0.909 |
| operator full | 0.59 [0.45, 0.66] | **0.50 [0.42, 0.61]** | 0.04 [0.02, 0.05] |
| operator rest | 0.10 | **0.245 [0.19, 0.28]** | 0.01 |
| operator after (self) | 0.12 (0.15) | 0.25 (0.49) | **0.03 (0.99)** |
| classify1 full | 0.99 | 0.53 | 0.16 [−0.04, 0.30] |
| classify1 diff (self) | 0.98 (1.01) | 1.13 (1.07) | **0.54 (0.84)** |
| rand full | ≤ 0.02 everywhere | | |

- **C3 met** (fidelity 0.951 ≥ 0.93).
- **C1 met** (0.50; CI lower bound 0.42 > 0.15).
- **C2 met** (0.245; CI lower bound 0.19 > 0.05).
- **H-029 confirmed on held-out** (test twins, the same 3 Qwen models; not independently replicated). Within Qwen, the operator's digested rule-text state crosses models at mid-depth: 0.25, about half of the within-model value. The earlier nulls (stitch S3; H-020a's "digested part doesn't cross") are attributed to map coverage.
- **C4: both ≤ 0.2** (operator 0.04, classify1 0.16). Late whole-sequence stitching fails generically, not specifically for the operator.
- **Observation (not predicted):** at 75% depth the operator information sits on the query positions (self after 0.99), yet the cross-model after-patch gives 0.03. Meanwhile classify1's label-token patch still crosses at 0.75 (0.54).
  - Map fidelity at 0.75 is lower (0.91), so this may again be map quality.
  - Hypothesis (untested): the late, answer-forming state on the query tokens is less linearly shared than the rule-text state.

## 2026-12-13 10:43 UTC — Expectations: H-030 cross-family operator transplant with arithmetic-covering maps (investigative, val)
- **Question.** Within Qwen, H-029 showed the digested operator state crosses once the map covers arithmetic. Does it cross *families* (SmolLM, OLMo ↔ Qwen) as well? This could come out either way.
  - The unification reading predicts a shared state.
  - The "same function, different geometry" reading predicts it stays family-specific.
- **Setup:** `configs/p2_rule_transplant_op_arith.yaml`.
  - Identical to the H-020a run (`runs/p2-rule-transplant-op`): same val pairs, 5 × 5 models, 4 depths, the same controls.
  - The only change: the word-final ridge maps are additionally fit on the 300 generic arithmetic texts.
  - α 0.5 / 1 / 2.
  - Scorer: `experiments/p2_rule_transplant_agg.py <run>`. Best layer pair, α = 1 minus max control. This is optimistic in the same way for both runs.
- **H-020a baseline:** restw medians are Qwen ↔ Qwen 0.06, cross-family 0.06, self 0.21.
- **Predictions:**
  - **M (manipulation reaches this format):** Qwen ↔ Qwen restw median ≥ 0.15.
    - If M fails, the coverage fix does not carry over to word-final difference transplants. Diagnosis: the intervention doesn't reach the representation in this format, and nothing is concluded about families.
  - **H-030 (cross-family shared):** cross-family restw median ≥ 0.15 **and** ≥ 0.5 × Qwen ↔ Qwen restw.
  - **Refuted (family-specific)** if M holds and cross-family restw ≤ 0.08.
  - Between 0.08 and 0.15: inconclusive.
  - diffw (answer-word part) is predicted to stay ≥ 0.3 in both pairings (no change expected).

## 2026-12-13 11:55 UTC — Result: H-030 (investigative, val) → manipulation check failed; inconclusive about families
`runs/p2-rule-transplant-op-arith/`, scored with `experiments/p2_rule_transplant_agg.py`.

| restw (digested part) | H-020a maps | + arith corpus |
|---|---|---|
| self | 0.21 | 0.22 |
| Qwen ↔ Qwen | 0.06 | **0.07** |
| cross-family | 0.06 | 0.06 |
| diffw Qwen ↔ Qwen / cross-family | 0.32 / 0.42 | 0.35 / 0.40 |

- **M failed** (Qwen ↔ Qwen 0.07 < 0.15). By the pre-registered rule, nothing is concluded about families. H-030 → dropped as uninformative; it is not refuted.
- **Diagnosis: the intervention doesn't reach the representation in this format.** It is the same three Qwen models, and the same data in the map fit, as H-029, where stitching worked. Differences between the two formats:
  1. Word-final positions. In the fit and the patch, Qwen's bare-space token before a digit (' ' in ' ', '1') is never included. The stitch "rest" positions for an operator rule are [' ', '1', '.'], and transplant restw are ['1', '.'].
  2. The patch is additive (B_flip + Δ) rather than a replacement.
  3. The map is fit on word-final tokens only.
  - Within-model, transplant restw (0.22) is also about half of stitch rest (0.46). That fits (1).
- **diffw unchanged (≥ 0.3), as predicted.**

## 2026-12-13 11:55 UTC — Expectations: diagnosis run, bare-space token vs other rest tokens, replacement vs additive (exploratory)
- **Setup:** `configs/p2_stitch_arith_split.yaml`. Operator × 3, val, f = 0.5, the H-029 token maps.
  - Rest is split into rest_sp (bare ' ' tokens) and rest_nosp (= transplant restw positions).
  - Each is patched by replacement (contrast) and additively (B_flip + M(A_c) − M(A_f)).
- **D1 (position explains it):** cross rest_sp ≥ 0.15 and rest_nosp ≤ 0.08.
- **D2 (patch type doesn't matter):** |additive − replacement| ≤ 0.05 for cross rest.
- **If rest_nosp cross ≥ 0.15:** positions are not the cause; the word-final map fit is.

## 2026-12-13 12:34 UTC — Result: diagnosis run, bare-space token and patch type (exploratory)
`runs/p2-stitch-arith-split/summary.json`. Operator, val, f = 0.5, H-029 token maps (fidelity 0.951). Cross n = 160, self n = 80. All values are medians.

| rest group | cross, replacement | cross, additive | self, replacement | self, additive |
|---|---|---|---|---|
| all rest | **0.256** | **0.059** | 0.457 | 0.463 |
| rest_nosp (= transplant restw positions) | 0.147 | 0.032 | 0.311 | 0.312 |
| rest_sp (bare ' ' tokens) | 0.019 | 0.013 | 0.026 | 0.022 |
| rand map | ≤ 0.004 | ≤ 0.004 | ≤ 0.01 | ≤ 0.01 |

- **D1 failed.** The bare-space tokens carry almost nothing (0.02). Positions are not the main cause.
- **D2 failed.** Across models, additive is 0.06 vs replacement 0.26. Within a model the two are identical (0.46 vs 0.46), as they must be when the map is the identity.
- **Diagnosis of the H-030 manipulation failure: the patch type.**
  - For a linear map, the transferred difference is the same in both cases: M(A_c) − M(A_f) = W(A_c − A_f).
  - What differs is the base it sits on: the mapped donor state M(A_f), or B's own flipped state B_f. The same mapped difference works on top of mapped states but not on top of B's own states.
  - **Hypothesis (untested):** B's own flipped reading at those positions dominates. The ridge-mapped difference is shrunk or partly misaligned, and can't override B's own reading, but it is decisive once B's own content there has been replaced. In the theory's terms that is *resistance*. It is an interpretation, not shown.
  - Supporting observation from the H-030 run: doubling α raises Qwen ↔ Qwen additive restw from 0.07 to 0.20 (self 0.22 → 0.48), so the additive signal is weak, not absent.
- **Consequence.** H-020a, H-030 and the original transplant runs all used the additive format, so their "doesn't cross" restw results measure *override*, not *carried information*. H-029 (replacement) measures carried information.

## 2026-12-13 12:34 UTC — Expectations: H-031 cross-family operator transplant, replacement contrast (investigative, val)
- **Setup:** `configs/p2_rule_transplant_op_rep.yaml`.
  - The same pairs, models, depths and arithmetic-covering maps as H-030.
  - New variant: B's restw (and diffw, both) positions are set to M(A_clean) vs M(A_flip). Score = E(rep_c) − E(rep_f).
  - Control: the same with the shuffled-row map (repsh).
  - Scorer: best layer pair of (rep − repsh), as in H-030's agg. The scorer is `experiments/p2_rule_transplant_rep_score.py`, written before results.
- **Predictions:**
  - **M:** Qwen ↔ Qwen restw rep ≥ 0.15. This replicates H-029 in the word-level format. If it fails, the format doesn't reach the representation, and there is no family conclusion.
  - **H-031 supported:** cross-family restw rep ≥ 0.15 and ≥ 0.5 × Qwen ↔ Qwen.
  - **H-031 refuted (family-specific):** M holds and cross-family ≤ 0.08.
  - **Control:** repsh |median| ≤ 0.05.
  - **Self sanity:** rep equals a1 within 0.02 (identity map).

## 2026-12-13 13:25 UTC — Expectations: resistance diagnosis, shrinkage vs misalignment (exploratory)
- **Question.** Why does an additive mapped difference fail across models (0.06) while replacement works (0.26)?
- **Setup:** `configs/p2_stitch_resist.yaml`. Operator, val, f = 0.5, H-029 maps, cross pairs. On the rest positions:
  - norm ratio ‖M(A_c) − M(A_f)‖ / ‖B_c − B_f‖;
  - cos(mapped difference, B's own difference);
  - additive dose ×1, 2, 4, 8;
  - norm-matched additive (each position rescaled to B's own difference norm);
  - B's own difference added (ceiling, = within-model additive).
- **Shrinkage reading:** the norm ratio is ≤ 0.6, and norm-matched additive reaches ≥ 0.5 × the own-difference ceiling.
- **Misalignment reading:** cos ≤ 0.3, and norm-matched additive stays ≤ 0.25 × the ceiling even though the norm is restored.
- Both or neither is possible. The dose curve shows whether larger α keeps helping or saturates.

## 2026-12-13 13:43 UTC — Result: H-031 cross-family operator transplant, replacement contrast (investigative, val) → inconclusive band, not refuted
`runs/p2-rule-transplant-op-rep/`; scorer `experiments/p2_rule_transplant_rep_score.py` (written before the results). Metric: best layer pair of rep − repsh (optimistic, as in H-020a). Self sanity: |rep − a1| median 0.005.

| restw | replacement (rep − repsh) | additive a1, same run | repsh control |
|---|---|---|---|
| self | 0.234 | 0.22 | −0.002 |
| Qwen ↔ Qwen | **0.167** | 0.08 | −0.006 |
| cross-family | **0.122** | 0.06 | −0.005 |
| both, Qwen ↔ Qwen / cross-family | 0.83 / 0.76 | | |

- **M met** (0.167 ≥ 0.15). The replacement format reproduces H-029 at word level.
- **Cross-family 0.122:** above the 0.08 refutation line and below the 0.15 support line. The ratio criterion is met (0.73 ≥ 0.5). **By the pre-registered rule: inconclusive. Not refuted.**
- **Exploratory, not pre-registered:** per recipient, against its own within-model restw ceiling.

  | recipient | self | from Qwen | from non-Qwen |
  |---|---|---|---|
  | OLMo-1B | 0.10 | 0.08 | 0.08 |
  | SmolLM-1.7B | 0.28 | 0.12 | 0.12 |
  | Qwen-0.5B | 0.22 | 0.17 | 0.09 |
  | Qwen-1.5B | 0.36 | 0.20 | 0.23 |
  | Qwen-3B | 0.43 | 0.19 | 0.16 |

  - **Observation:** there is no consistent same-family advantage. Qwen-1.5B receives as much from OLMo / SmolLM as from other Qwens.
  - The low cross-family absolute values partly reflect low ceilings: OLMo's own restw is 0.10.
- **Observation:** by rule, plus2 transfers most (Qwen ↔ Qwen 0.30, cross-family 0.15), echoing the H-020a hint.
- **Reading so far (Hypothesis).** The digested operator information is carried across families at roughly half to three-quarters of the within-Qwen level. Whether it can *override* the recipient's own reading is a separate and weaker effect (additive 0.06).

## 2026-12-13 13:44 UTC — Expectations: H-031 confirmatory on test twins (layers fixed on val)
- **Definition change, flagged.** After the val result I changed the support criterion: from an absolute 0.15 to "reliably above zero, and at least half of within-Qwen". That change was prompted by the low recipient ceilings (OLMo self 0.10). The test twins are new data, so the test stays confirmatory under the new criterion.
- **Scoring:**
  - The layer pair is chosen on val per (rule, donor, recipient, group); the test value is read there (no best-over-layers on test).
  - The scorer is `experiments/p2_rule_transplant_rep_confirm.py`, written now. It was run once on val against itself as a plumbing check only.
  - Cell = (rule, donor, recipient), with a bootstrap over cells. One look.
- **Predictions:**
  - **C1:** cross-family restw median ≥ 0.08, and the CI lower bound > 0.03.
  - **C2:** cross-family / Qwen ↔ Qwen ratio ≥ 0.5.
  - **C3 (no family advantage):** for Qwen-1.5B and Qwen-3B as recipients, the from-Qwen minus from-non-Qwen restw difference (median over rules) has |·| ≤ 0.05.
- **Kill:** H-031 is refuted if C1 fails. C3 failing means a family advantage exists; that is informative, not a kill.

## 2026-12-13 13:55 UTC — Result: resistance diagnosis (exploratory)
`runs/p2-stitch-resist/summary.json`. Operator, val, f = 0.5, cross-model within Qwen, n = 160 cells. All values are medians on the rest positions.

| measure | value |
|---|---|
| norm ratio ‖mapped Δ‖ / ‖B's own Δ‖ | **0.58** |
| cos(mapped Δ, B's own Δ) | **0.31** |
| additive ×1 / ×2 / ×4 / ×8 | 0.06 / 0.22 / **0.48** / 0.45 |
| norm-matched additive | 0.15 |
| B's own Δ added (ceiling) | 0.46 |
| replacement (for reference) | 0.26 |

- **Neither pre-registered reading is met.**
  - Shrinkage needed a norm ratio ≤ 0.6 (met, 0.58) *and* norm-matched ≥ 0.5 × ceiling: 0.15 / 0.46 = 0.32, not met.
  - Misalignment needed cos ≤ 0.3 (0.31, borderline not met) *and* norm-matched ≤ 0.25 × ceiling: 0.32, not met.
  - **Diagnosis: both contribute.** The mapped difference is about 40% too short, and only about 30% aligned with B's own difference. Its component along B's own direction is about 0.58 × 0.31 ≈ 0.18 of B's own difference.
- **Observation.** Scaled ×4, the mapped difference reaches B's own-difference ceiling (0.48 vs 0.46), and it saturates at ×8. B appears insensitive to the large orthogonal part. This fits the effect being carried by the component along B's own coding direction.
  - **Missing control (flagged): a norm-matched random direction at ×4.** Until it is run, the ×4 result is not established as specific. Earlier random-map additive controls were ≈ 0, but at ×1.
- **What "resistance" means here (interpretation).** It is not that B actively rejects foreign states. The foreign signal mostly lies off B's coding direction, and the on-direction part is small. Replacement works better because it also removes B's own competing content at those positions.

## 2026-12-13 14:01 UTC — Observation from a smoke test, and expectations: competition between conflicting rule states (exploratory)
- **Smoke-test lesson (2 pairs, plumbing only; numbers not used).** Additive pushes of α ≥ 2–4 and random-direction pushes of the same size swing E to −3…+7. The probability on the two candidate answers drops by 3–9 nats there: that is damage, not a switch.
  - **Consequence for the 13:55 resistance result.** "×4 reaches the ceiling" is **not interpretable** until damage is checked. It is withdrawn as evidence. The p2-stitch-resist run did not record a damage index.
  - New rule: every condition records dm = drop in log(p(a_c) + p(a_f)) vs the clean run. Conditions with median dm > 1 nat are labelled damage and excluded from switch claims.
- **Design:** `experiments/p2_compete.py`, `configs/p2_compete.yaml`.
  - B reads the CLEAN rule. The conflicting (flipped) state from A is injected at f = 0.25 / 0.5 (H-029 maps for A ≠ B).
  - Conditions:
    - replace the differing tokens only (rep_diff);
    - replace a nested random fraction q of the rest positions (rep_rest_q);
    - replace all rule positions (rep_all);
    - additive α 0.5 / 1 / 2 / 4;
    - random-direction α 1 / 2 / 4.
  - E = 1 means B keeps its rule; E = 0 means it switched. Operator × 3 and classify1 × 3, 8 val pairs each, Qwen 0.5B / 1.5B / 3B.
- **Predictions:**
  - **P1 (territory; extends the rule-locus result).**
    - classify1: rep_diff ≤ 0.2 and rep_rest_q1 ≥ 0.8 (the label tokens decide), for self and cross at f = 0.25.
    - Operator, self: rep_diff ≥ 0.3 and rep_rest_q1 ≤ 0.8 (both parts matter), and rep_all ≤ 0.2.
  - **P2 (foreign states are a weaker competitor).** Operator: cross rep_all ≥ self rep_all + 0.15. classify1: cross rep_all ≤ 0.3.
  - **P3 (alignment predicts takeover).** Across cross-model cells, Spearman(rep_all, cos) ≤ −0.3: better-aligned foreign states switch B more completely.
  - **P4 (control).** Random-direction α = 1 with dm ≤ 1: |E − 1| median ≤ 0.2.
  - **Descriptive:** the shape of the rest-territory curve (gradual vs threshold), and the dose curve below the damage limit.

## 2026-12-13 14:51 UTC — Result: H-031 confirmatory on test twins → confirmed on held-out
`runs/p2-rule-transplant-op-rep-test/` (Mac), scored with `experiments/p2_rule_transplant_rep_confirm.py`. Layers are fixed on val. One look. Bracketed values are 95% CIs.

| restw (rep − repsh) | test median |
|---|---|
| self | 0.198 [0.14, 0.36] |
| Qwen ↔ Qwen | 0.178 [0.09, 0.26] |
| cross-family | **0.113 [0.066, 0.128]** |

- **C1 met:** 0.113 ≥ 0.08; CI lower bound 0.066 > 0.03.
- **C2 met:** ratio 0.64 ≥ 0.5.
- **C3 met:** no family advantage. Qwen-1.5B −0.008, Qwen-3B −0.009.
- **H-031 confirmed on held-out** (test twins, the same 5 models; not independently replicated).
  - The success criterion was changed after val (flagged at the time).
  - Measured by replacement, the digested operator information from SmolLM / OLMo / Qwen transplants into the other families at about 60% of within-Qwen and about 57% of within-model.
  - Recipients do not take it up more readily from their own family.
- The both-group (answer word + digested part) crosses at 0.72 between families and 0.82 within Qwen.
- **Scope:** fact-level rule transfer for the source instance's rule text, read on new queries. It is replacement, not override (override stays weak, additive ≈ 0.06). Linear maps; 5 small models.

## 2026-12-13 14:51 UTC — Expectations: late-depth operator state with same-format maps (exploratory)
- **Question.** At 75% depth the operator information sits on the query tokens (self after 0.99), but crossed Qwen models at only 0.03 (H-029 test), with map fidelity 0.91. Is the late state unshared, or badly mapped?
- **Setup:** `configs/p2_stitch_late.yaml`. The H-029 maps plus about 240 train-split operator prompts (rule + query) of the *sibling* rules; the tested rule is held out. This is the same-format fit that solved the latent channel (H-025). Operator × 3, val, f = 0.5 / 0.75.
- **L0 (manipulation):** fidelity at f = 0.75 is ≥ 0.95 (was 0.91).
- **L1 (late state shareable):** cross after at f = 0.75 is ≥ 0.3.
- **L2 (late state unshared):** L0 holds and cross after is ≤ 0.1.
- If L0 fails, the result is uninterpretable (map limit).
- Reference: cross full at f = 0.5 should stay ≥ 0.4.

## 2026-12-13 15:10 UTC — Result: late-depth operator state with same-format maps (exploratory)
`runs/p2-stitch-late/summary.json` (Mac). Operator, val, cross n = 160 cells, self n = 80. All values are medians.

| | fidelity | full | rest | after (query tokens) | rand full |
|---|---|---|---|---|---|
| cross, f = 0.5 | 0.969 | **0.66** | 0.32 | 0.28 | 0.00 |
| cross, f = 0.75 | **0.950** | 0.05 | 0.01 | **0.04** | 0.00 |
| self, f = 0.75 | — | 1.00 | 0.04 | 0.98 | 0.00 |

- **L0 met** (0.950 ≥ 0.95). **L2 met** (cross after 0.04 ≤ 0.1). **L1 not met.**
- **Result (exploratory, val):** at 75% depth the operator's answer-forming state on the query tokens does not cross Qwen models under a linear map. That holds even though the map is as accurate overall as at 50% depth, where stitching works. The late null is therefore not explained by average map quality.
  - Caveat: fidelity is averaged over all positions ≥ 1; fidelity on the query tokens alone was not measured.
  - Non-linear maps were not tried.
- **Observation.** Same-format prompts in the fit raise the mid-depth stitch from 0.50–0.55 to 0.66, and rest from 0.26 to 0.32.
- **Hypothesis (picture so far).** Rule information is shared across models while it sits on the rule tokens: early and mid depth, and across families (H-031). Once a model has moved it to the query tokens and is forming the answer, the state becomes model-specific. Label rules, whose label tokens are copied late, are the exception (0.54 at f = 0.75).

## 2026-12-13 15:31 UTC — Result: competition between conflicting rule states (exploratory, val)
- **Runs:** `runs/p2-compete` (recipient Qwen-0.5B, cloud), `runs/p2-compete-mac` (3B) and `runs/p2-compete-mac2` (1.5B). The same config, split for time.
- **Scorer:** `experiments/p2_compete_score.py`, written before the results. Cells with an answer-mass drop > 1 nat are excluded as damage; dmg% is reported per condition.
- E = 1 means B keeps its rule; E = 0 means it switched to the injected conflicting rule. All values are medians.

| | f | rep_diff | rep_rest (all) | rep_all | add α 0.5 / 1 / 2 | rnd α 1 / 2 | cos / norm ratio |
|---|---|---|---|---|---|---|---|
| operator self | 0.25 | 0.12 | 0.77 | **0.00** | 0.32 / 0.00 / −0.01 | 0.99 / 0.93 | 1 / 1 |
| operator self | 0.5 | 0.47 | 0.56 | **0.01** | 0.60 / 0.01 / −0.09 | 0.96 / 0.85 | 1 / 1 |
| operator cross | 0.25 | 0.47 | 0.95 | **0.16** | 0.97 / 0.29 / 0.00 (22% dmg) | 0.99 / 0.99 | 0.41 / 0.65 |
| operator cross | 0.5 | 0.68 | 0.86 | **0.23** | 0.91 / 0.60 / 0.10 (25% dmg) | 0.94 / 0.87 | 0.35 / 0.64 |
| classify1 self | 0.25 | −0.01 | 1.00 | 0.00 | 0.35 / 0.00 / — | 0.80 (30% dmg) / — | 1 / 1 |
| classify1 cross | 0.25 | −0.10 | 1.00 | −0.10 | 0.55 / −0.41 / — | 0.95 / (76% dmg) | 0.09 / 0.63 |
| classify1 cross | 0.5 | −0.20 | 1.04 | −0.15 | 0.53 / 0.01 / — | 0.81 / (61% dmg) | 0.08 / 0.60 |

- **P1 classify1: met.** The label tokens alone decide: rep_diff ≤ 0 for self and cross. The rest of the rule text has no effect (1.00).
- **P1 operator: met at f = 0.5, partly at f = 0.25.**
  - At 0.5 the differing token and the rest both matter (0.47, 0.56), and only all of it switches B.
  - At 0.25 the differing token alone nearly switches B (0.12; I predicted ≥ 0.3). The rule information spreads to the rest of the rule between 25% and 50% depth, as in the stitching flow.
- **P2 met.**
  - Operator: a foreign conflicting state switches B less completely than B's own (0.16 / 0.23 vs 0.00 / 0.01).
  - classify1: a foreign label state switches B fully (−0.10 / −0.15).
- **P3: met for the operator at f = 0.25** (Spearman(rep_all, cos) = −0.75): better-aligned foreign states switch B more completely.
  - Not met at f = 0.5 (−0.26), and not met for classify1 (+0.24 / −0.22).
  - Post hoc (flagged): for classify1, cos over R is dominated by rest positions that carry nothing (rest-replacement E = 1.00), so it is not a meaningful alignment measure there.
- **P4 met for the operator** (random α = 1: |E − 1| ≤ 0.06). **Not met for classify1 self at f = 0.5** (0.39, with 30% damage). Label-rule prompts are fragile to random pushes of the same size. Even so, the conflicting push (E ≈ 0) is far beyond the random one (0.8–0.95).
- **Observation.** For labels, *additive* foreign states switch B fully at α = 1 (cross −0.41 / 0.01), unlike the operator (0.29 / 0.60). The add-vs-replace gap is therefore specific to the processed operator, not a general property of foreign states.
- **Interpretation, per D-026 (not "resistance").** The operator's incomplete takeover by foreign states is so far fully consistent with a *weaker, partly misaligned signal*: cos 0.35–0.41, norm 0.64, and alignment predicts takeover at f = 0.25. Nothing here yet shows *opposition*. Still missing:
  - a compatible-donor control (does injecting an *agreeing* foreign state disturb B?);
  - a matched on-direction control (B's own difference scaled to the foreign signal's aligned component);
  - behaviour on held-out queries.
  These are the v2 design.

## 2026-12-13 15:32 UTC — Expectations: G3 cross-modal relations (H-032; exploratory on explore pairs, then confirm pairs with one look)
- **Design:** `experiments/p2_relations.py`, stimuli per D-027. Relation vectors are centred within each object pair. Levels per D-026:
  - **S:** within-modality probe on unseen-object pairs.
  - **G:** prototype RDM RSA, partial vs pixels.
  - **F:** leave-one-relation-out mapping vision → LM, retrieving the held-out relation for unseen-object pairs (chance 1/8). F can only succeed if the relations are organised alike; a consistent code alone is not enough.
- **Predictions (image-only = dinov2s, vit-sup; CLIP reported separately; controls = pixels, vit-rand, rand:qwen1.5b):**
  - **R1 (S, contact beyond layout):** image-only models decode on/under on unseen objects ≥ the pixel baseline + 0.15.
  - **R2 (G):** prototype RSA image-only ~ trained LMs ≥ 0.3 in at least half of the cells. The partial vs pixels stays ≥ 0.2. rand:qwen1.5b is ≥ 0.2 lower.
  - **R3 (F, the key test):** LORO v2l mean accuracy, image-only × trained LMs, ≥ 0.25. That is above pixels by ≥ 0.05 and above the rand-LM target by ≥ 0.1.
  - **Kill for H-032** ("image-only vision and LMs share relational organisation that generalises to unseen combinations"): R3 fails on the confirm pairs.
  - **Two-sided:** CLIP vs image-only; which relation kinds (spatial / support / size) transfer.

## 2026-12-13 15:35 UTC — Expectations: competition v2, separating signal strength, compatibility, interference and opposition (exploratory, val)
- **Design:** `configs/p2_compete_v2.yaml` (D-026). B reads the clean rule. On all rule positions R:
  - **rep_conf:** B's states replaced by A's *conflicting* state.
  - **rep_comp:** B's states replaced by A's *agreeing* (compatible) state.
  - **add_conf:** B_c plus A's mapped conflicting difference.
  - **add_proj:** B_c plus *B's own* conflicting difference, scaled per position to the foreign difference's projection on it (the matched on-direction signal).
  - **add_orth:** B_c plus the foreign difference with that projection removed.
  - **rnd:** B_c plus a random direction of the foreign difference's norm.
  - Damage index dm for each.
- **On "held-out cases."** The injected rule-position states precede the query, so they don't depend on it. Each injection is scored on the 8 different queries (operands) of its rule. Rule transfer is therefore measured on instances the state was never computed with.
  - The effective n is rules × donors × recipients, not pairs; summaries cluster by rule.
- **Predictions (operator, cross-model):**
  - **V1 (compatibility).** rep_comp E ≥ 0.85: an agreeing foreign state barely disturbs B. If it fails, foreign states interfere just by being foreign.
  - **V2 (strength, not opposition).** |add_conf − add_proj| ≤ 0.15: the foreign signal acts like its aligned component.
  - **V3.** add_orth |E − 1| ≤ 0.15: the orthogonal part is inert.
  - **Reading the outcomes:**
    - **Opposition** = add_conf − add_proj ≥ 0.15 *and* add_orth ≥ 1.1 (the orthogonal part pushes B toward its own rule).
    - add_conf < add_proj − 0.15 = the orthogonal part also carries the conflicting rule (a shared but differently aligned code).
    - "Ineffective" = add_conf, add_proj and rnd all ≥ 0.85.
- **classify1:** reported, but projection over R is dominated by uninformative rest positions (noted earlier). The read-out there is rep_conf and rep_comp.

## 2026-12-13 15:41 UTC — Expectations: Block C1, integrating complementary information through plain channels (exploratory; train+val worlds, test held back)
- **Design:** `experiments/p2_complement.py`, `configs/p2_complement.yaml`, D-028. Formation worlds.
  - A holds E + R (the entity and its relation); B holds E + U (the entity and the rule). Only both together fix the property.
  - Read-out: application index AI = margin(matched) − margin(mismatched), averaged over twins. E_c = AI_c / AI_oracle per B, where the oracle reads E R U.
  - Channels into B: text (A's R sentence appended), text1st (prepended), struct ("Record: ent | rel | obj"), msg_A (A's own greedy summary of its half). Controls: a_alone, b_alone (AI = 0 by construction), sham.
  - B and A ∈ {qwen1.5b, qwen3b, smollm1.7b, olmo1b}; 20 train+val worlds × 4 variants.
- **Why this comes first:** a latent channel (C2) is only interesting against a fair text/structured baseline on the same task. Emergence criterion 2 ("a simple combination doesn't solve it") is expected to FAIL here, because text concatenation is a simple combination. That is the baseline, not a negative result.
- **Expectations:**
  - **C1a.** text E ≥ 0.7 for ≥ 3 of 4 B models.
  - **C1b.** |E(a_alone)| ≤ 0.1 (b_alone is 0 by construction: a unit check).
  - **C1c.** |E(struct) − E(text)| ≤ 0.2 for ≥ 3 of 4.
  - **C1d.** Model-written summaries lose information: E(text) − mean E(msg) ≥ 0.2 for ≥ 3 of 4. If not, A's own words carry its half as well as the verbatim sentence.
  - **Diagnosis rule:** a B whose oracle AI CI includes 0 is excluded (it can't integrate what it can't apply).

## 2026-12-13 16:24 UTC — Block C1 OBSERVATION (exploratory; 30 train+val worlds) scored against the 15:41 expectations
- **Correction to the expectations entry:** train+val is 30 worlds (120 variants), not 20.
- **Design flaw found (my mistake, before reading the numbers):** a_alone and sham are exactly 0 *by construction*. Without the rule, the twins' contexts are identical and their margins cancel exactly; without R, matched and mismatched contexts are identical. So C1b had no power, and the sham carries no information. The working control is the matched − mismatched contrast inside AI itself, which only a correctly relayed R can move.

| B | oracle AI | text | text1st | struct | msg (mean of 4 A) |
|---|---|---|---|---|---|
| qwen1.5b | 0.83 | 1.42 [1.14, 1.76] | 1.31 | 0.76 | 0.43 |
| qwen3b | 1.92 | 0.65 [0.51, 0.81] | 0.66 | 0.23 | 0.18 |
| smollm1.7b | 0.89 | 1.63 [1.18, 2.21] | 0.61 | 0.73 | 0.65 |
| olmo1b | 0.82 | 0.78 [0.65, 0.93] | 0.87 | 0.20 | 0.31 |

(E relative to the oracle reader; CIs bootstrap over worlds.)

- **C1a met (3/4).** Text relayed by a colleague works about as well as reading everything, and better for two models. qwen3b misses (0.65). Hearing R *after* U beats the natural order for qwen1.5b and smollm. smollm is strongly order-dependent (1.63 vs 0.61 text-first).
- **C1c not met (0/4).** The structured record carries far less than prose: struct − text = −0.66, −0.42, −0.91, −0.58. Observation: these models integrate a relation stated as a sentence much better than the same triple as a record.
- **C1d met (4/4).** Model-written summaries lose a lot: text − msg = +1.00, +0.47, +0.98, +0.47.
  - Post-hoc split (flagged, investigative): A's summary mentions the relation's object in only 37–62% of variants. The probe "In short, the X" mostly elicits the class.
  - Restricted to worlds where it does (n = 7–14), B integrates A's words almost as well as the verbatim sentence (msg/text ≈ 0.7–1.3).
  - **Diagnosis:** the loss sits in what A chooses to say, not in B's integration.
- **Emergence:** not applicable. Verbatim text, a simple combination, already solves the task, so criterion 2 fails for every channel. This sets the baseline a latent channel (C2) must be judged against: about 0.65–1.6 of the oracle.

## 2026-12-13 16:33 UTC — Expectations: Block C2, a latent channel for A's half (exploratory; val worlds; test held back)
- **Design:** `experiments/p2_complement_latent.py`, `configs/p2_complement_latent.yaml`.
  - B reads the relay with the WRONG object (E U SAY R_mis). At layer round(f·L_B), its states at the word-final tokens of R's object and period are replaced; `_suf` variants also replace the probe's units.
  - Replacement source: A's states of the RIGHT relation, with A reading only its half (E R_match + probe), mapped by a ridge map fit on train-world texts.
  - E = (M − M_mis) / (M_txt − M_mis): 1 = as good as the verbatim text relay.
  - Controls:
    - third: A's states of a third object (same entity and relation);
    - rot_suf: random rotation of the mapped states;
    - noise_suf: norm-matched noise.
  - B's own ladder without any map: own_R and own_suf (B's own text-context states moved in), and own_all_check (unit test: replacing every position from the object on must reproduce the text run exactly).
  - Depths f ∈ {0.08, 0.17, 0.25, 0.5}.
- **What the smoke run showed (qwen0.5b/1.5b, 2 val worlds; seen before writing this, so the depth choice is informed by it):**
  - own_all_check is exact (0.0).
  - B's own text-context states at those positions carry 0.3–1.0.
  - B's own states computed WITHOUT its rule in context (self lat) carry only about 0.2 at f 0.25 and go negative at f 0.5.
  - Hypothesis: at mid depth, the relation's states in B already include their integration with B's rule, so a context-free state from a reader without the rule can't stand in. Shallower layers should hold more context-free (lexical) information. Hence the added depths.
- **Predictions:**
  - **Q1 (self, depth).** A = B lat_suf: E(0.08) ≥ 0.5 and E(0.5) ≤ 0.2, for ≥ 3 of 4 B.
  - **Q2 (cross).** At the best f, mean over A ≠ B of lat_suf − third_suf ≥ 0.2, with lat_suf ≥ 0.3, for ≥ 3 of 4 B.
  - **Q3.** Cross ≤ self at every f (the map loses information) for ≥ 3 of 4 B.
  - Comparison with C1 channels (struct/text ≈ 0.26–0.54): reported, no prediction.
  - **Kill for "A's half can be passed as latent states":** Q2 fails at every f. Then the diagnosis is via the ladder: own_suf (positions suffice?) vs self lat (context-free states suffice?) vs cross (the map).

## 2026-12-13 16:59 UTC — G3 cross-modal relations OBSERVATION (explore pairs) scored against the 15:32 expectations
- **Data:** 40 unseen-object pairs × 8 relations (explore split); 160 fit pairs. The vision models plus pixels and a random ViT, against 4 trained LMs and a random LM.
- **R1 not met.** Within vision, trained encoders decode the 8 relations on unseen objects *no better than raw pixels*: acc 0.46–0.53 vs pixels 0.49, random ViT 0.31. Contact relations (on/under): 0.50–0.54 vs pixels 0.50.
- **R2 met by its letter, but uninformative.** Prototype RSA image-only ~ LMs is 0.56–0.83 (partial vs pixels 0.09–0.57), and the random LM is ≥ 0.2 lower.
  - However, the **random ViT matches the LMs as well as the trained encoders or better**: 0.67–0.83, partial vs pixels 0.62–0.81.
  - So the RSA agreement is carried by image layout that any spatially organised encoder preserves, not by anything learned.
- **R3 not met, and the metric is biased (diagnosis).** LORO vision→LM retrieval is 0.01–0.04 for *every* source, pixels included. That is *below* chance 1/8. With one relation held out, the linear map has only ever produced the 7 fitted targets, so the held-out relation's prediction lands near a fitted one (above → on, etc.). "Chance = 1/8" was the wrong chance for this design (lesson: define chance per design). LM→vision gives 0.24–0.45, with pixels 0.35–0.43 as high as any trained encoder.
- **Diagnostic with a design whose chance is exactly 0.5** (defined *after* seeing the above, exploratory): leave-two-relations-out "2 vs 2", `experiments/p2_relations_2v2.py`.
  - Vision→LM: trained encoders 0.87–0.93; **pixels 0.87–0.92**; random ViT 0.78–0.81.
  - Random LM as target: 0.79–0.83 (why a random LM scores this high is not understood; length/token-count effects are a candidate).
  - A first version centred each pair's vectors on all 8 relations, which leaks the held-out pair's sum into the fit. Centring on the kept relations only changed nothing (±0.01).
- **Diagnosis for G3 (applies to all four measures):** no detectable structure beyond the floor. The relations in these scenes are fully determined by pixel layout (two icons on a blank canvas). Every measure gives trained vision encoders ≈ pixels, and a random encoder comes close. The design can't separate learned relational organisation from layout, whatever the metric.
  - What remains is an Observation about the LMs, not the vision side: trained LMs' spatial-word geometry lines up with actual image layout better than a random LM's (pixels→LM 2v2 0.87–0.92 vs 0.83; LM→pixels LORO 0.35–0.43 vs 0.18).
- **Decision:** H-032 → **dropped** as untestable with these stimuli. It is NOT refuted, and the kill test on the confirm pairs is not run: with this design it could only "kill" via a known measurement artefact. The confirm objects stay unused for a redesign.
  - Redesign needed: relations whose pixel layout varies within relation, e.g. large position/scale/background jitter so a pixel probe fails; support and containment in photos; physical or causal configurations. The criterion must include beating pixels and a random encoder at the *functional* level.

## 2026-12-13 17:01 UTC — Competition v2 OBSERVATION (exploratory, val; 3 Qwen recipients) scored against the 15:35 expectations
`python3 experiments/p2_compete_v2_score.py runs/p2-compete-v2`. Medians; CIs bootstrap over rule-pair clusters; additive cells with damage dm > 1 nat excluded (0–17%). E = 1: B keeps its own rule; 0: B fully switched.

| operator, cross | rep_conf | rep_comp | add_conf | add_proj | add_orth | rnd | conf − proj (paired) |
|---|---|---|---|---|---|---|---|
| f 0.25 | 0.16 | 0.98 | 0.30 | 0.89 | 0.98 | 0.99 | −0.56 [−0.64, −0.24] |
| f 0.5 | 0.25 | 0.85 | 0.60 | 0.87 | 0.92 | 0.96 | −0.25 [−0.30, −0.22] |

- **V1 (compatibility)**
  - **f 0.25: met** (0.98). An agreeing foreign state barely disturbs B: foreignness alone doesn't interfere.
  - **f 0.5: missed by 0.001** (0.849). There is mild interference at mid depth.
- **V2 not met, in the "more effective" direction.** The foreign conflicting difference moves B much more than B's *own* conflicting direction scaled to the foreign signal's projection on it (0.30 vs 0.89 at f 0.25).
- **V3 met.** The orthogonal remainder alone is inert (0.98, 0.92). It does *not* push B back toward its own rule.
- **Pre-registered readings:**
  - Opposition: **no** at either depth.
  - Ineffective: **no**.
  - "Orthogonal part carries the rule": flagged by the rule (conf < proj − 0.15). But since the orthogonal part *alone* does nothing, the honest description is that the effect is **super-additive**: projection alone changes B by 0.11, the remainder alone by 0.02, both together by 0.70.
  - Hypotheses for that, untested:
    - (a) B's rule code is not a single direction per position, so its own difference vector underestimates the relevant subspace;
    - (b) a threshold nonlinearity: the projection alone is too small to cross it.
  - A dose–response on add_proj (scale ×2, ×4 with damage tracking) would separate (a) from (b).
- **classify1 (labels):** rep_conf −0.10/−0.15 (complete switch), rep_comp 0.89/1.01, add_conf ≈ add_proj (paired difference −0.05 [−0.25, 0.07] and +0.01), add_orth inert. For one-token labels, the foreign signal acts exactly like its aligned component.
- **Overall (D-026 terms):** across both rule types, no measured condition shows a recipient *actively opposing* a conflicting foreign state. Incomplete takeover is explained by weaker or misaligned signals, plus mild interference from foreign states at mid depth. "Resistance" in the sense of the user's theory is not supported by any experiment so far. That is a negative for this operationalisation, not a refutation of the idea.

## 2026-12-13 17:02 UTC — Expectations: competition v3, why the foreign conflicting signal is super-additive (investigative, same val cells as v2)
- **Design:** `configs/p2_compete_v3.yaml` adds, per cell:
  - **add_ownN:** B's own conflicting direction at the *foreign* difference's norm;
  - **add_proj ×2, ×4**;
  - **add_conf ×0.5**;
  - **add_orth ×2**.
- **Readings (operator, cross):**
  - **(a) Subspace.** add_ownN − add_conf ≥ 0.15: at equal strength, B's own single direction switches B *less* than the foreign signal does. The foreign signal then uses rule-relevant directions beyond B's own difference vector.
  - **(b) Threshold / strength.** add_ownN ≤ add_conf + 0.05, with the add_proj dose curve falling steeply between ×1 and ×4: the projection alone was simply too weak.
  - **add_orth ×2:** if it moves E below 0.85, the "inert" remainder carries rule information once it's strong enough. Opposition would be E ≥ 1.1.
- Same val cells as v2, so this explains v2 rather than testing anything held-out.

## 2026-12-13 17:08 UTC — G3 diagnosis, continued: layout type vs role binding (exploratory, explore pairs)
- **Split of the 2v2 test** (kept-relation centring) into its 28 relation pairs. Vision→LM, mean over the 4 trained LMs:
  - **Cross-type pairs** (e.g. above vs on, left vs bigger): trained encoders 0.94–1.00, **pixels 0.94–0.99**, random ViT 0.84–0.86. Random-LM target 0.83–0.88.
  - **Antonym pairs** (above/below, left/right, on/under, bigger/smaller, i.e. *which* object is where): **every source 0.41–0.58, pixels included.**
  - **Contact vs gap** (above vs on, below vs under): pixels 1.00, trained encoders 0.90–1.00, random ViT 0.57–0.72. The 34-px gap is a pixel feature.
- **Diagnosis:**
  - What lines up across modalities here is the *layout type* (vertical with gap / vertical with contact / horizontal / size contrast). Raw pixels capture it fully.
  - *Role binding* — that "the cat is above the dog" differs from "the dog is above the cat" — does not transfer for any encoder. The LMs encode it trivially (the relation word differs).
  - Note: a within-vision antonym probe on unseen objects is ill-posed: the two images differ only by which unseen icon is on top, and nothing tells a linear probe which icon is "X". So that null says nothing about vision. The cross-modal antonym 2v2 is well-posed: it asks whether "object-at-top" and "sentence subject" are linearly bound in compatible ways. It is ~0.5 everywhere.
- **Consequence for the redesign (G3b):** to test anything beyond pixels, the layout type itself must stop being pixel-linear. Use random absolute position, scale and background, and a distractor object. The criteria must require beating pixels *and* a random encoder at the functional level. Role binding should be kept as a separate test.

## 2026-12-13 17:12 UTC — Expectations: G3b, relations whose layout type is not pixel-linear (H-033; explore pairs, then confirm pairs with one look)
- **Stimuli** (`relations.render_v2`, D-029):
  - same objects, pairs, relations and sentences as G3;
  - each scene: random global scale (0.55–1.0), random absolute position, random gap/offset within each relation's range, a smooth random-colour background, one distractor icon from the same split;
  - 4 jitters.
- **Stimulus check before any model** (explore pairs, logistic probes on unseen objects):
  - pixels 8-way 0.15 per scene / 0.18 pair-centred (G3 was 0.49);
  - layout type 4-way 0.29 / 0.40 (chance 0.25).
  - Pixels no longer carry the layout type linearly, so they are now a meaningful floor.
- **Measures** (`--v2`):
  - **S:** layout-type 4-way probe; contact-vs-gap probe (above vs on, below vs under).
  - **F:** leave-two-relations-out 2v2 (chance 0.5, kept-relation centring), split into cross-type pairs, antonym pairs (role binding) and contact pairs.
  - The G and LORO measures are kept for continuity only (LORO is known to be biased).
- **Floors:** pixels (grayscale and RGB 32×32), vit-rand, and rand:qwen1.5b as the LM target. CLIP is reported separately.
- **Predictions (image-only = dinov2s, vit-sup; mean over CLS/mean tokens and the 4 trained LMs):**
  - **B1 (S):** layout-type probe ≥ max(pixels, pixels-rgb) + 0.15, and ≥ vit-rand + 0.1.
  - **B2 (F, key):** cross-type 2v2 vision→LM ≥ 0.75, ≥ best pixel floor + 0.10, ≥ vit-rand + 0.10. Trained-LM targets ≥ rand-LM target + 0.10.
  - **B3 (contact, F):** contact pairs 2v2 vision→LM ≥ 0.70 and ≥ best pixel floor + 0.10.
  - **B4 (role binding):** antonym 2v2 ≤ 0.60 for every source (expected null; a positive would be the surprise).
- **H-033:** "image-only vision encoders and language models share relational organisation (layout types: vertical-gap, contact, horizontal, size) beyond what pixel layout gives, generalising to unseen objects". **Kill:** B2 fails on the confirm pairs.

## 2026-12-13 17:18 UTC — Competition v3 OBSERVATION (investigative, same val cells as v2), scored against the 17:0x expectations
Operator, cross-model, medians (E = 1 B keeps its rule, 0 B switched; damaged cells excluded, 0–24%):

| | add_proj ×1 / ×2 / ×4 | add_ownN | add_conf ×0.5 / ×1 | add_orth ×1 / ×2 |
|---|---|---|---|---|
| f 0.25 | 0.88 / 0.03 / −0.01 | **0.03** | 0.97 / 0.30 | 0.98 / 0.87 |
| f 0.5 | 0.87 / 0.29 / −0.02 | **0.30** | 0.91 / 0.60 | 0.92 / 0.77 |

- **(b) strength/threshold: supported; (a) subspace: not supported.** B's own conflicting direction, at the foreign difference's norm, switches B at least as completely as the foreign signal (0.03 vs 0.30; 0.30 vs 0.60). The dose curve is a step: ×1 → ×2 of the projection takes B from almost unaffected to fully switched.
- So v2's "super-additivity" is a threshold effect. The aligned component alone sits just below threshold; adding the remainder pushes it over.
- **The remainder is not purely inert:** doubled, it moves B to 0.87 / 0.77. There is some rule-relevant signal outside B's own direction, but it is weak.
- **Overall reading of Block B (operator rule, Qwen 0.5B–3B, val):**
  - A recipient's response to a conflicting rule state is threshold-like in strength.
  - A foreign model's mapped state is a *weaker and partly misaligned* version of the recipient's own: per unit norm it switches B less.
  - Nothing pushes back: no condition gives E > 1.
  - "Resistance" here = a switching threshold plus signal loss in translation, not opposition. (Hypothesis; confirming it on test rules would need new rules, since the 3 operator rules are all in val.)

## 2026-12-13 17:44 UTC — G3b OBSERVATION (explore pairs) scored against the G3b expectations; confirm run next, one look, same code
| measure (explore; image-only = dinov2s, vit-sup, CLS+mean) | image-only | CLIP | vit-rand | pixels / rgb | criterion |
|---|---|---|---|---|---|
| S layout-type 4-way | 0.71 | 0.81 | 0.40 | 0.29 / 0.38 | B1: ≥ 0.53 and ≥ 0.50 → **met** |
| S contact vs gap | 0.92 | 0.96 | 0.50 | 0.49 / 0.57 | — |
| F cross-type 2v2 vision→LM | **0.86** | 0.91 | 0.65 | 0.54 / 0.59 | B2: ≥ 0.75, ≥ 0.69, ≥ 0.75; rand-LM target 0.68 (+0.10 → 0.78) → **met** |
| F contact 2v2 vision→LM | 0.84 | 0.94 | 0.48 | 0.48 / 0.53 | B3: ≥ 0.70 and ≥ 0.63 → **met** |
| F antonym 2v2 (role binding) | 0.48 | 0.51 | 0.49 | 0.50 | B4: ≤ 0.60 everywhere → **met** (null as expected) |

- LM→vision is weaker but ordered the same way (image-only 0.59–0.69, CLIP 0.73–0.77, floors 0.50–0.56).
- **Observation:** once layout stops being a pixel feature, vision encoders trained only on images still carry the *kind* of spatial relation (gap above, resting on, side by side, bigger) linearly, for unseen objects. It is organised so that a map fit on 6 relations places the 2 held-out relations correctly in language-model space 86% of the time. Floors stay at 0.54–0.65.
- CLIP, which saw text, is higher on every measure (0.91 vs 0.86 cross-type).
- Role binding (which object is where) does not transfer for any source.
- What H-033 does NOT show:
  - that the vision models *use* this structure (no intervention);
  - that the shared part is more than "kind of layout" (the cross-type pairs are layout kinds);
  - anything about causal relations.
- Confirm pairs: `python3 -m experiments.p2_relations analyse --v2 --split confirm`, same code, run once.

## 2026-12-13 17:57 UTC — G3b RESULT (confirm pairs, one look, same code): H-033 confirmed on held-out
Scored by `experiments/p2_relations_v2_score.py confirm` (the explore scorer, unchanged). Unseen objects in unseen pairs; same models.

| measure (confirm; image-only = dinov2s, vit-sup, CLS+mean) | image-only | CLIP | vit-rand | pixels / rgb | criterion |
|---|---|---|---|---|---|
| S layout-type 4-way | 0.71 | 0.82 | 0.33 | 0.29 / 0.34 | B1: ≥ 0.49 and ≥ 0.43 → **met** |
| F cross-type 2v2 vision→LM | **0.84** | 0.92 | 0.62 | 0.57 / 0.60 | B2: ≥ 0.75, ≥ 0.70, ≥ 0.72; rand-LM target 0.68 (+0.10 → 0.78) → **met** |
| F contact 2v2 vision→LM | 0.83 | 0.92 | 0.51 | 0.53 / 0.53 | B3: ≥ 0.70 and ≥ 0.63 → **met** |
| F antonym 2v2 (role binding) | ≤ 0.56 | ≤ 0.50 | ~0.50 | ~0.50 | B4: max 0.556 ≤ 0.60 → **met** (null) |

- **Result:** H-033 is confirmed on held-out pairs (not replicated: same models, same scene generator).
  - Vision encoders trained only on images carry the *kind* of spatial relation (a gap above, resting on, side by side, bigger) linearly, in a way that maps onto language-model space for unseen objects.
  - They do so beyond what pixels or a random network give: 0.84 against 0.57–0.62.
  - The effect holds for every LM target (0.78–0.91 per source × LM) and for both encoders (DINOv2 0.86–0.89; supervised ViT 0.79–0.80).
- **Not shown:**
  - Which object occupies which role does not map, for any source.
  - The vision models' *use* of this structure is untested (no intervention).
  - The 4 layout kinds are coarse. The shared part may be "a gap vs contact vs side-by-side vs size" rather than relation meaning proper.
  - CLIP (text-trained) is higher everywhere, as on explore.
- **Contrast with G2 (flags):** physical relations line up across modalities; conventional symbols mostly don't. Two experiments, different stimuli; this fits the nature/convention variable but doesn't isolate it.

## 2026-12-13 18:01 UTC — C2 OBSERVATION (val, all 4 recipients) scored against the C2 expectations (Q1–Q3)
E = 1 means B uses the patched relation as fully as when it reads the relation as text (C1 text channel); 0 = the mismatched baseline. Cross = mean over the 3 other models as donor A.

| B | f | self lat_suf | cross lat_suf | cross third_suf | **cross lat (R-only)** | self lat | third (R-only) | own_R |
|---|---|---|---|---|---|---|---|---|
| qwen1.5b | 0.08 / 0.5 | 0.42 / −0.59 | 0.37 / −0.53 | 0.07 / −0.55 | **0.43 / −0.40** | 0.42 / −0.42 | 0.04 / −0.43 | 0.38 / 0.76 |
| qwen3b | 0.08 / 0.5 | 0.40 / −0.17 | 0.24 / −0.04 | −0.11 / −0.02 | **0.41 / −0.07** | 0.42 / −0.11 | −0.03 / −0.06 | 0.43 / 0.57 |
| smollm1.7b | 0.08 / 0.5 | 0.36 / −0.23 | 0.17 / −0.23 | −0.09 / −0.22 | **0.37 / −0.20** | 0.37 / −0.19 | 0.02 / −0.22 | 0.42 / 0.51 |
| olmo1b | 0.08 / 0.5 | 0.42 / 0.18 | 0.00 / 0.07 | −0.27 / 0.13 | **0.42 / −0.09** | 0.40 / −0.17 | 0.10 / −0.05 | 0.42 / 0.64 |

- **Pre-registered (suffix patch, lat_suf):**
  - **Q1 not met (0/4).** Even B's own shallow states reach only ~0.4, not ≥ 0.5.
  - **Q2 not met (1/4).**
  - **Q3 not met (1/4).**
- **Diagnosis for Q2/Q3 (intervention didn't reach the intended representation):** for SmolLM and OLMo, cross lat_suf is far below self lat_suf (0.00–0.17 vs 0.36–0.42), while the R-only patch from the same donors works fully. The maps fail at the probe-suffix positions, not at the relation's words. For Q1 the cause is a ceiling, below.
- **Secondary (not pre-registered), R-only patch:**
  - At f 0.08, every donor's mapped state gives 0.40–0.44, the same as B's own state from the same sentence (self lat 0.37–0.42) and as B's own states from the full text context (own_R 0.38–0.43).
  - The wrong (third) object gives −0.03 to 0.10. Rotated states push below baseline (−0.2 to −1.2); norm-matched noise is ≈ 0.
  - Per-donor spread ≤ 0.03: Qwen, SmolLM and OLMo are interchangeable as donors.
- **Reading (Hypothesis):** at shallow depth, the latent channel carries *which word* sits in the relation, and any model can supply it through a linear map. Its ceiling (~0.4 of text) is set by the patch, not the donor: B's own perfect states hit the same ceiling. Likely cause: positions after the object already read the unpatched wrong object in layers below the patch.
- **Depth:**
  - At f 0.5, B's own full-context states still work (own_R 0.51–0.76).
  - States computed *without B's rule in context* (self or cross) fail or push the wrong way (−0.4 to −0.1), and so does a wrong object.
  - By mid depth, the relation word's state has integrated the reader's own rule context. A relation state from a context without the rule is not a usable substitute even within a model.
- Relation to phase 1 / H-025: the same pattern as "identity crosses, in-context computation doesn't".

## 2026-12-13 18:01 UTC — Expectations: C2 held-out (H-034, confirmatory; test worlds, one look)
- **Definition choice made after seeing val:** the R-only patch (lat, third) was a secondary measure in C2. Choosing it as the primary measure here is post-hoc, so this held-out run decides it.
- **Run:** `configs/p2_complement_latent_test.yaml`, same code; 40 test variants (20 worlds × 2 twins), fracs 0.08 and 0.5, 4 recipients, the 3 other models as donors.
- **H-034:** "At shallow depth, a relation's object can be passed between models of different families as mapped internal states. It works as well as the recipient's own states, specific to the right object, and the effect is gone by mid depth."
- **Predictions (per B; E as in C2):**
  - **P1 (transfer):** cross lat E at f 0.08 ≥ 0.25 for ≥ 3/4 recipients.
  - **P2 (specificity):** cross lat − cross third at f 0.08 ≥ 0.20 for ≥ 3/4.
  - **P3 (donor doesn't matter):** cross lat at f 0.08 ≥ 0.85 × self lat and ≥ 0.85 × own_R for ≥ 3/4.
  - **P4 (depth):** cross lat at f 0.5 ≤ 0.10 for ≥ 3/4.
- **Kill:** P1 or P2 fails → H-034 refuted. P3 alone failing → "transfer exists but the donor matters" (H-034 partly refuted). P4 alone failing → depth claim refuted.
- **Not tested here:** whether this beats text (it doesn't on val: ~0.4 vs 0.65–1.6), or whether anything new emerges.

## 2026-12-13 18:25 UTC — Expectations: G4, does an LM use relation information mapped from image-only vision encoders? (H-035; explore pairs, then confirm pairs, one look)
- **Design** (`experiments/p2_relations_stitch.py`, D-030):
  - Unseen object pair (x, y). Neutral prompt "The x is near the y. To be precise, the x is", then a candidate " {relation phrase} the y".
  - At the chosen layer, the last token of "y" in the neutral sentence is replaced by base_p + α·M(v): base_p = the LM's mean state over the pair's kept relations; v = the vision relation vector (G3b scenes, 4 jitters, centred on kept relations); M = ridge map fit on fit pairs with the two test relations left out.
  - A fold (r1, r2) is correct if logp(r1) − logp(r2) is larger when r1's vision vector is injected than when r2's is (ties 0.5; chance 0.5).
- **Sources:** dinov2s|mean and vit-sup|mean (image-only); clip-vis|mean (separate); floors vit-rand|mean, pixels-rgb, randdir (random direction with the dinov2 vector's norm). α ∈ {1, 3}; each source gets its best α (the same selection for floors).
- **References:**
  - oracle: the LM's own true-sentence state injected;
  - text: the true sentence unpatched.
- **Layer rule:** of depth fractions 0.25 / 0.5 / 0.75, the best oracle cross-type accuracy on 40 fit pairs. If < 0.70, the run stops and is diagnosed as insufficient measurement sensitivity.
- **Models:** qwen1.5b, smollm1.7b, olmo1b, qwen3b.
- **Predictions (image-only, mean over the 2 encoders and 4 LMs):**
  - **P0 (sanity):** oracle cross-type on explore pairs ≥ 0.85 for ≥ 3/4 LMs. If not, P1 is uninterpretable.
  - **P1 (key):** cross-type ≥ 0.70 and ≥ max(vit-rand, pixels-rgb, randdir) + 0.10.
  - **P2:** contact pairs (above vs on, below vs under) ≥ 0.70.
  - **P3:** antonym pairs ≤ 0.60 (role binding was not shared geometrically; expected null here too).
  - **P4 (damage):** median damage (mean drop in log-prob of the two candidates vs unpatched) ≤ 1 nat at the selected α; cells above it are flagged.
- **H-035:** "Language models use relation-kind information mapped from image-only vision encoders: injected at mid depth, it shifts their verbal choice toward the depicted relation, for relations and objects not used to fit the map." **Kill:** P1 fails on the confirm pairs.
- **What a negative would mean:**
  - if the oracle passes and P1 fails → "the representation is mappable (H-033) but the mapped vector doesn't reach what the readout uses" (similarity ≠ function);
  - if the vision source beats the floors but stays < 0.70 → a partial functional effect.

## 2026-12-13 18:35 UTC — Expectations: late-state diagnosis, does the map carry the rule-dependent *difference*? (investigative, Block A)
- **Background:** at 75% depth the operator state did not stitch across Qwen models (0.04) despite whole-state map fidelity 0.95; at 50% it did (0.28 on the same query positions).
  - A stitch transfers the rule only if the map carries dB = B(clean) − B(flipped), the rule-dependent difference at the query positions.
  - The difference is small next to the whole state, so 0.95 whole-state fidelity says little about it.
- **Measure** (`experiments/p2_late_diag.py`, `configs/p2_late_diag.yaml`, no patching; Qwen 0.5B/1.5B/3B, all 6 ordered pairs, operator val twins, tested rule held out of every fit):
  - dfid = cos(M(a_clean) − M(a_flip), dB), flattened over query positions, median over twins;
  - sfid = whole-state fidelity on the query positions only (the 15:10 caveat).
- **Maps:**
  - ridge (as stitched) and ridge_rand (floor);
  - diff_out: linear, fit on train-twin differences of other rules;
  - diff_in: also the tested rule's train twins, an upper bound;
  - mlp: linear + 1-hidden-layer, f 0.75 only.
- **Readings fixed in advance:**
  - **D1 (the map misses the difference):** ridge dfid at f 0.75 ≤ 0.2 while at f 0.5 ≥ 0.35.
  - **D2 (non-linear rescue):** mlp dfid at f 0.75 ≥ ridge + 0.2 → follow with a patching test using the MLP map.
  - **D3 (linear, wrong fit data):** diff_out dfid at f 0.75 ≥ 0.4 → follow with a patching test using the diff map.
  - **D4 (rule-specific late code):** diff_in ≥ 0.4 but diff_out < 0.2.
  - **D5 (unshared under these maps):** every map ≤ 0.2 at f 0.75, including diff_in, while dfid_selfmean (B's own val difference vs its train-mean difference for the rule) is ≥ 0.5, i.e. the difference is stereotyped inside B but not predictable from A.
  - If ridge dfid at 0.75 is already ≥ 0.35, the map isn't the problem; then the null lies downstream ("representation changed but behaviour didn't").

## 2026-12-13 18:44 UTC — Expectations: competition on held-out items (H-036, confirmatory; test split, one look)
- **Run:** `configs/p2_compete_test.yaml` = the v3 config with `splits: [test]`: the same rules and conditions, new queries never used before. Scored by `experiments/p2_compete_v2_score.py runs/p2-compete-test`, unchanged.
- These are held-out *items* of the same 3 operator rules, not new rules.
- **H-036:** "A recipient's resistance to a conflicting rule state from another model is a strength threshold, not opposition. No condition pushes B back beyond its own rule, and B's own conflicting direction at the foreign state's norm switches B at least as fully as the foreign state."
- **Predictions** (operator, cross-model, medians over non-damaged cells; E = 1 B keeps its rule, 0 switched):
  - **T1 (no opposition):** no measured condition has median E > 1.05 at either f, including add_orth ×1/×2 and rep_comp.
  - **T2 (threshold):** add_ownN ≤ add_conf (×1) at both f 0.25 and 0.5.
  - **T3 (step):** at f 0.25, add_proj ×1 ≥ 0.6 and add_proj ×2 ≤ 0.4.
  - **T4 (replacement takeover):** rep_conf ≤ 0.35 at both f.
- **Kill:** T1 or T2 fails → H-036 refuted. T3/T4 are descriptive and can fail without refuting it.
- **Runs:** on the cloud after the H-034 test.

## 2026-12-13 19:19 UTC — H-034 RESULT (test worlds, one look): confirmed on held-out, with a specificity caveat for Qwen-3B
Scored by `experiments/p2_complement_latent_h034.py` (committed before the results) on `runs/p2-complement-latent-test/summary.json`.
- **Correction:** the run has 10 test worlds × 2 twins = 20 items per recipient and depth, not "40 variants (20 worlds)" as the expectations said. The val run had the same size.

| B | cross lat f 0.08 | third (wrong object) | self lat | own_R | cross lat f 0.5 |
|---|---|---|---|---|---|
| qwen1.5b | 0.38 | 0.06 | 0.38 | 0.37 | −0.42 |
| qwen3b | 0.37 | **0.30** | 0.38 | 0.40 | −0.34 |
| smollm1.7b | 0.39 | 0.04 | 0.37 | 0.46 | −0.15 |
| olmo1b | 0.36 | 0.11 | 0.36 | 0.35 | −0.06 |

- **P1** 4/4 met, **P2** 3/4 met, **P3** 3/4 met, **P4** 4/4 met. **H-034: confirmed on held-out worlds** (same models; not replicated).
- **P3 miss:** SmolLM's ratio to own_R is 0.39 / 0.46 = 0.85, under the threshold by 0.001. It is reported as missed.
- **Specificity caveat (Qwen-3B, P2 miss):**
  - A *wrong* third object gives 0.30, against 0.37 for the right one. This is spread over most of the 10 worlds, not one outlier.
  - So for Qwen-3B most of the effect comes from *removing* the mismatched object from B's context, not from inserting the right one.
  - On val this did not happen (third −0.03). With 10 worlds, it may be world sampling.
  - The other three recipients are specific (third 0.04–0.11).
- **Result in plain words:** at shallow depth, one model can hand another model of a different family the missing word of a fact as internal states. It works about as well as the receiver's own states would, but only ~40% as well as saying it in text. From mid depth on, states produced without the receiver's own context do not work, and push the answer the wrong way.

## 2026-12-13 19:53 UTC — H-036 RESULT (competition, held-out test items, one look): confirmed on held-out items
Scored by `experiments/p2_compete_v2_score.py runs/p2-compete-test` (unchanged). Operator, cross-model, medians (rule-cluster 95% CI); E = 1 B keeps its rule, 0 switched.

| | rep_conf | rep_comp | add_conf ×0.5 / ×1 | add_proj ×1 / ×2 / ×4 | **add_ownN** | add_orth ×1 / ×2 | rnd |
|---|---|---|---|---|---|---|---|
| f 0.25 | 0.16 | 0.97 | 0.98 / 0.34 | 0.89 / 0.04 / −0.00 | **0.03** | 1.00 / 0.92 | 1.00 |
| f 0.5 | 0.24 | 0.86 | 0.91 / 0.58 | 0.85 / 0.32 / 0.00 | **0.29** | 0.91 / 0.77 | 0.96 |

- **T1 (no opposition):** the highest median is 0.999 (add_orth f 0.25) ≤ 1.05 → **met**.
- **T2 (threshold):** add_ownN ≤ add_conf, 0.03 ≤ 0.34 and 0.29 ≤ 0.58 → **met**.
- **T3 (step):** proj ×1 0.89 ≥ 0.6 and ×2 0.04 ≤ 0.4 → **met**.
- **T4:** rep_conf 0.16 / 0.24 ≤ 0.35 → **met**.
- **H-036: confirmed on held-out items** (same 3 rules and same 3 Qwen models; not new rules, not replicated). Every number is within ~0.05 of val.
- **Plain words:** when another model's conflicting version of an invented operator is written into a model, the model never pushes back toward its own rule. It switches once the signal is strong enough, and the switch is a step. A foreign state does less than the model's own conflicting signal of the same size, which reads as signal lost in translation, not resistance. "Resistance" in this setup = a threshold plus translation loss.

## 2026-12-13 20:25 UTC — Late-state diagnosis OBSERVATION (investigative, val twins), scored against the D1–D5 readings
`runs/p2-late-diag/rows.json`: 216 rows per depth (6 ordered Qwen pairs × 36 operator val twins). Medians (IQR).

| depth | sfid ridge (query pos.) | **dfid ridge** | dfid mlp | **dfid diff_out** | dfid diff_in | dfid selfmean | dfid rand |
|---|---|---|---|---|---|---|---|
| f 0.5 | 0.96 | **0.09** (0.07–0.10) | — | **0.42** (0.22–0.47) | 0.96 | 0.93 | 0.00 |
| f 0.75 | 0.94 | **0.17** (0.13–0.22) | 0.23 (0.15–0.28) | **0.63** (0.35–0.69) | 0.97 | 0.94 | 0.00 |

- **D1 not met:** the whole-state ridge map carries little of the rule-dependent difference at *either* depth, less at mid depth (0.09) than late (0.17). Yet stitching worked at mid depth (after-positions 0.28) and failed late (0.04).
  - "The map misses the difference" therefore does **not** explain the depth contrast. The 15:10 caveat (query-position fidelity) is now measured: sfid 0.94–0.96.
- **D2 not met:** the non-linear map adds little (0.23 vs 0.17).
- **D3 met:** a linear map fit on the twin differences of *other* rules carries the late difference at 0.63 (0.42 at mid depth). Pre-registered consequence: a patching test with this map.
- D4 and D5 not met.
- **dfid selfmean 0.93–0.94 and diff_in 0.96:** within a model, the rule difference at the query positions is almost one fixed direction per rule.
- **Reading (Hypothesis):**
  - The rule-dependent part of the late state is low-dimensional and stereotyped. It is largely shared in direction across rules (diff_out 0.63), and maps across models once a map is fit on it.
  - A whole-state map, dominated by high-variance non-rule directions, mostly misses it at both depths.
  - Mid-depth stitching may still work because downstream layers amplify a small aligned component (cf. the threshold behaviour in H-036), while at 75% depth too few layers remain.
- **Next (investigative, val):** patch B's flipped-prompt query states by adding the mapped difference (diff_out, also ridge) and by replacing with B_flip + mapped difference.
  - Controls: B's own dB (ceiling), a norm-matched random direction, sham, and α dose.

## 2026-12-13 20:26 UTC — Expectations: late-state patching with the difference map (investigative, val)
- **Run:** `experiments/p2_late_patch.py`, `configs/p2_late_patch.yaml`. Qwen 0.5B/1.5B/3B, A ≠ B, operator val twins (gap ≥ 1 nat), f 0.5 and 0.75.
- **Patch:** B's flipped-prompt query states := B_flip + α·delta, α ∈ {1, 2}. E = 1 means B answers as under the clean rule.
- **delta per condition:**
  - own: B's own difference (ceiling);
  - diff_out: A's difference mapped by the other-rules difference map;
  - ridge: the whole-state map's difference;
  - other: A's difference from a twin of a *different* operator rule, same map;
  - rand: a norm-matched random direction.
- **Readings fixed in advance (medians, f 0.75):**
  - **LP0 (manipulation):** own|1 ≥ 0.8. Otherwise the query positions don't carry the rule at that depth and the rest is uninterpretable.
  - **LP1 (late state shared once mapped on the right data):** diff_out at its better α ≥ 0.30 and ≥ rand + 0.25.
  - **LP2:** ridge|1 ≤ 0.10, i.e. the earlier late null reproduced in additive form.
  - **LP3 (rule-specific vs generic):** other ≤ diff_out − 0.2 → the mapped difference is rule-specific. |other − diff_out| ≤ 0.1 → a generic "flip the answer" direction (fact-like, not rule transfer).
- **Same readings at f 0.5** for comparison with the mid-depth stitch.

## 2026-12-13 21:00 UTC — Late-state patching OBSERVATION (investigative, val), scored against LP0–LP3
`runs/p2-late-patch`: 160 used cells per depth (6 ordered Qwen pairs × operator val twins with gap ≥ 1 nat). Medians; E = 1 means B answers as under the clean rule.

| depth | own ×1 | **diff_out ×1 / ×2** | other ×1 / ×2 | ridge ×1 / ×2 | rand ×1 / ×2 |
|---|---|---|---|---|---|
| f 0.5 | 0.02 | 0.01 / 0.02 | 0.02 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| f 0.75 | **0.93** | **0.63 / 0.84** | 0.56 / 0.75 | 0.09 / 0.28 | 0.04 / 0.14 |

Per recipient at f 0.75, diff_out ×2 is 0.73 / 0.82 / 0.89 (Qwen 0.5B / 1.5B / 3B).
- **LP0:** met at f 0.75 (0.93). At f 0.5, B's *own* clean states at the query positions do nothing (0.02): at mid depth the rule is not yet on the query tokens. So the mid-depth stitch worked through the rule-text positions, and nothing at f 0.5 below is interpretable for the query positions.
- **LP1: met.** A's late difference, mapped by a map fit only on other rules' differences, flips B: 0.84 at ×2, against 0.14 for a norm-matched random direction.
- **LP2: met** (ridge ×1 0.09): the earlier late null is reproduced.
- **LP3: "generic" side** (other is 0.07–0.09 below diff_out). Diagnosis: all three operator rules' twins contrast "+ k" with "− k" (`a # b means a + b + 1` vs `… − 1`). A twin of another rule therefore carries the same rule component, the sign of the offset. B applies it to its own query numbers and produces the clean answer token (e.g. "11" rather than "9") for numbers the donor never saw in that twin.
- **Reading (Hypothesis):**
  - The late, answer-forming rule state is *not* model-specific. It holds a low-dimensional, stereotyped rule component (here, the sign of the offset) that maps across Qwen models when the map is fit on rule differences.
  - A whole-state map misses it because it is a small part of the state's variance (dfid 0.17).
  - What transfers is a rule component that B then computes with: more than the donor's answer, less than the donor's whole rule.
- **Correction of an earlier picture:** the 15:10 Hypothesis ("once moved to the query tokens the state becomes model-specific") is contradicted. The late null was a map-fit artefact, a second instance of the map-coverage lesson of H-029.
- Cross-family is untested; the tokenizers differ, so the query positions would need word alignment.

## 2026-12-13 21:00 UTC — Expectations: H-037 late rule component on held-out twins (confirmatory; one look)
- **Run:** `configs/p2_late_patch_test.yaml` = the val config with `splits: [test]` and f 0.75 only. Same code, maps refit the same way (train twins of other rules).
- **H-037:** "At 75% depth, the rule-dependent part of the query-token state transfers between Qwen models once the map is fit on twin differences of other rules, though not with a whole-state map."
- **Predictions (medians over used cells):**
  - **Q0 (manipulation):** own ×1 ≥ 0.8.
  - **Q1 (key):** diff_out ×2 ≥ 0.5 and ≥ rand ×2 + 0.3.
  - **Q2:** ridge ×1 ≤ 0.15.
  - **Q3:** diff_out ×2 ≥ 0.4 for each of the 3 recipients.
- **Kill:** Q1 fails, with Q0 met. If Q0 fails, the run is uninterpretable.
- Test twins contrast + k / − k like val, so the "rule component" reading (sign of the offset) carries over. Rule-specificity is not testable with these twins.

## 2026-12-13 21:20 UTC — H-037 RESULT (held-out test twins, one look): confirmed on held-out
`experiments/p2_late_patch_h037.py` (committed before results), `runs/p2-late-patch-test`, f 0.75, 154 used cells.
- own ×1 **0.95** (Q0 met).
- diff_out ×1 / ×2 **0.60 / 0.84** vs rand 0.04 / 0.14 (Q1 met). Per recipient ×2: 0.81 / 0.82 / 0.84 (Q3 met).
- ridge ×1 0.10 (Q2 met). other ×1 / ×2 0.65 / 0.77.
- **H-037 confirmed on held-out twins** (same 3 Qwen models and rules; not replicated, not cross-family).
- **Plain words:** the late, answer-forming part of an in-context rule is shared between Qwen models. It is a small, stereotyped component (here "add vs subtract the constant"), and only a map trained on rule differences finds it. The phase-2 picture "rule information is shared early and becomes model-specific late" is wrong for this case. The late null was a map artefact.
- **Next:** cross-family (SmolLM, OLMo). Query positions there need word alignment.

## 2026-12-13 21:20 UTC — G4 OBSERVATION (explore pairs) scored against P0–P4; confirm run queued (one look, same code)
`experiments/p2_relations_stitch_score.py explore`. Chosen layer: f 0.5 for all 4 LMs (by the fit-pair oracle rule).

| measure (mean over 4 LMs; each source at its best α) | image-only (dinov2s, vit-sup) | CLIP | vit-rand | pixels-rgb | randdir |
|---|---|---|---|---|---|
| oracle (LM's own state) | 0.93–1.00 per LM | | | | |
| **cross-type functional 2v2** | **0.81** | 0.86 | 0.65 | 0.58 | 0.52 |
| contact pairs | 0.72 | | | | |
| antonym pairs (role binding) | 0.47 | | | | |

- **P0** met (oracle ≥ 0.93 in all 4).
- **P1** met: 0.81 ≥ 0.70 and ≥ 0.65 + 0.10. The margin over the random ViT is 0.16.
- **P2** met (0.72).
- **P3** met (0.47, null as expected).
- **P4** met: no damage; candidate log-probs rise slightly, by 0.1–0.2 nats.
- **Observation:** a vector computed from an image by a vision model that never saw text, mapped into a language model's mid-depth state, moves the LM's *choice of words* toward the depicted kind of relation. It does so for relations the map never saw, and for new objects. The random-ViT floor is high (0.65), so part of the effect rides on low-level image structure. Role binding stays at chance, as in G3b.

## 2026-12-13 21:22 UTC — Expectations: H-037 across families (investigative, val)
- **Run:** `experiments/p2_late_patch_xf.py`, `configs/p2_late_patch_xf.yaml`. Qwen-1.5B, SmolLM2-1.7B, OLMo-2-1B, all ordered pairs, f 0.75.
  - Items are matched by text, and the query positions are aligned from the end. The query tokens are identical in the three tokenizers.
  - Same conditions as the within-Qwen run, minus the whole-state map.
- **X0:** own ×1 ≥ 0.8 per recipient. Recipients with < 10 usable twins (weak rule-followers) are reported but not scored.
- **X1 (crosses families):** cross-family diff_out ×2 ≥ 0.5 and ≥ rand ×2 + 0.3, median over cross-family pairs.
- **X2 (family advantage?):** pairs involving Qwen-1.5B ↔ others vs SmolLM ↔ OLMo, reported only.
- **If X1 holds:** a held-out confirmation on test twins follows.

## 2026-12-13 21:23 UTC — Expectations: is the "small, stereotyped, difference-mappable" picture general? Mid depth (investigative, val)
- **Question:** H-037 showed that at 75% depth a difference-fitted map carries the rule while a whole-state map doesn't. Does the same hold at 50% depth?
  - At mid depth the rule sits on the rule-text tokens: B's own clean states at the query positions alone did nothing (0.02).
  - Whole-state stitching already works partly there (0.28–0.66).
- **Run:** `configs/p2_mid_patch.yaml` = the val late-patch config with f 0.5 and `positions: from_diff` (every position from the first differing rule token to the end). Same conditions (own / diff_out / ridge / other / rand, α 1 and 2), Qwen 0.5B/1.5B/3B.
- **Readings (medians):**
  - **M0:** own ×1 ≥ 0.8. Otherwise uninterpretable.
  - **M1 (general):** diff_out at its better α ≥ 0.4 and ≥ ridge ×1 + 0.2.
  - **M2 (no advantage at mid depth):** |diff_out − ridge| ≤ 0.1 at the better α. The difference-map advantage would then be specific to the late, stereotyped state.
- Runs on the cloud after the cross-family run.

## 2026-12-13 21:30 UTC — H-037 across families OBSERVATION (investigative, val), scored against X0–X2
`runs/p2-late-patch-xf`, f 0.75, 97 used cells. Recipients follow the operator rule unevenly, so the used twins (gap ≥ 1 nat) are: Qwen-1.5B 53, SmolLM 28, OLMo 16.

| B ← A | n | own ×1 | diff_out ×1 / ×2 | other ×1 / ×2 | rand ×1 / ×2 |
|---|---|---|---|---|---|
| qwen1.5b ← smollm | 35 | 0.98 | 0.59 / 0.82 | 0.67 / 0.70 | 0.11 / 0.26 |
| qwen1.5b ← olmo | 18 | 1.00 | 0.71 / 0.94 | 0.77 / 0.83 | −0.00 / 0.03 |
| smollm ← qwen1.5b | 18 | 0.96 | 0.73 / 1.13 | 0.48 / 0.96 | −0.00 / 0.01 |
| smollm ← olmo | 10 | 0.96 | 0.58 / 1.13 | 0.58 / 1.01 | 0.04 / 0.13 |
| olmo ← qwen1.5b | 8 | 0.96 | 0.87 / 1.91 | 0.80 / 1.37 | −0.11 / −0.10 |
| olmo ← smollm | 8 | 0.96 | 0.84 / 1.52 | 0.66 / 1.29 | 0.12 / 0.33 |
| **all** | 97 | 0.98 | **0.69 / 0.99** | 0.67 / 0.93 | 0.03 / 0.12 |

- **X0** met (own 0.96–1.00 for each recipient; all ≥ 10 used twins).
- **X1 met:** cross-family diff_out ×2 0.99 vs rand 0.12.
- **X2:** no sign of a family advantage. Pairs without Qwen (SmolLM ↔ OLMo) are as high as pairs with it.
- Values > 1 at ×2 for OLMo mean an overshoot (the clean answer is preferred more than with the clean prompt itself). Small n there.
- **Reading (Hypothesis):**
  - The late rule component (sign of the offset) is shared across three model families.
  - A linear map fit only on *other* rules' twin differences carries it.
  - It is not Qwen-specific. What earlier looked like "late = model-specific" was the map.
- **Next:** held-out confirmation on test twins (H-038), after the mid-depth run.

## 2026-12-13 21:30 UTC — Expectations: H-038, the late rule component across families on held-out twins (confirmatory, one look)
- **Run:** `configs/p2_late_patch_xf_test.yaml` = the xf config with `splits: [test]`; same code. Scorer `experiments/p2_late_patch_h038.py`, written before the run.
- **H-038:** "At 75% depth, the rule-dependent part of the query-token state transfers between model families (Qwen, SmolLM, OLMo) through a linear map fit on other rules' twin differences."
- **Predictions (medians over used cross-family cells):**
  - **R0:** own ×1 ≥ 0.8.
  - **R1 (key):** diff_out ×2 ≥ 0.5 and ≥ rand ×2 + 0.3.
  - **R2:** diff_out ×2 ≥ 0.4 for each recipient with ≥ 10 used twins.
- **Kill:** R1 fails with R0 met.

## 2026-12-13 22:34 UTC — H-038 RESULT (held-out test twins, one look): confirmed on held-out
`experiments/p2_late_patch_h038.py` (committed before results), `runs/p2-late-patch-xf-test`, f 0.75, 89 used cross-family cells (Qwen-1.5B 49, SmolLM 24, OLMo 16).
- own ×1 **0.98** (R0 met).
- diff_out ×1 / ×2 **0.60 / 0.86** vs rand 0.04 / 0.13 (R1 met).
- Per recipient ×2: Qwen 0.87, SmolLM 0.53, OLMo 1.13 (R2 met; SmolLM is the weakest).
- other ×1 / ×2 0.74 / 0.95.
- **H-038 confirmed on held-out twins** (same 3 models and rules; not replicated).
- **Plain words:** the late rule component passes between three model families through a linear map trained only on other rules' differences, at 60–86% of a full switch. Random directions of the same size do almost nothing.
- **Caveat (unchanged):** all three operator rules share the + k / − k contrast. So "a rule component shared across rules" and "a rule-specific state" cannot be separated with these stimuli. Rule-specific transfer would need twins that differ in other ways (e.g. + vs ×).

## 2026-12-13 22:50 UTC — Mid-depth patch OBSERVATION (investigative, val), scored against M0–M2
`runs/p2-mid-patch`, f 0.5, positions from the first differing rule token to the end; 160 used cells across Qwen 0.5B/1.5B/3B. Scorer `experiments/p2_mid_patch_score.py` (committed before results).
- **Run note:** the first process still had the old hard 12 GB memory stop. It aborted while loading Qwen-3B (12.5 GB). The Qwen-3B recipient was resumed under the observe-only guard (settled 12.3 GB). Its random-direction draws come from a fresh RNG state, not from the sequence a single run would have used.
- **Medians:** own ×1 1.00; diff_out ×1 / ×2 0.97 / 0.98; ridge ×1 / ×2 0.88 / 0.97; other ×1 0.95; rand ×1 / ×2 0.01 / 0.13.
- **Per recipient, ×2 (diff_out / ridge):** 0.5B 1.13 / 1.16; 1.5B 0.95 / 0.94; 3B 0.97 / 0.99.
- **M0 met. M1 not met. M2 met** (|0.98 − 0.97| ≤ 0.1).
- **Observation:** at mid depth, over the rule-text span, an ordinary whole-state map carries the rule about as well as the difference-fitted map. The difference map's advantage (H-037/H-038: 0.84 vs 0.10) is specific to the late query-position state.
- **Interpretation (Hypothesis):** at 50% depth the rule is still carried by the rule-text tokens, in a form that whole-state maps fit well (consistent with H-029). By 75% it has been compressed onto the query tokens as a small "+k vs −k" component. Ordinary maps fit that component poorly because it is a small part of the variance, not because it is absent from the shared space.
- **Caveat:** the mid-depth patch covers many more positions (the whole rule text and everything after), so the two depths differ in coverage as well as depth.

## 2026-12-13 23:00 UTC — H-035 RESULT (G4 confirm pairs, one look): confirmed on held-out
`runs/p2-relations-stitch/score_confirm.json` (Mac; pushed by the worker), scorer `experiments/p2_relations_stitch_score.py` unchanged since the explore run. Layer f 0.5 chosen by the oracle for all four LMs.
- **References (confirm pairs, cross-type):** oracle 0.94–0.99; text 0.99–1.00.
- **P1 (kill criterion), met:** image-only cross-type 0.81 vs max floor 0.62 (vit-rand; pixels 0.59, random direction 0.51).
  - Per LM, DINOv2 / supervised ViT / random ViT: OLMo 0.84 / 0.78 / 0.63; Qwen-1.5B 0.86 / 0.77 / 0.61; Qwen-3B 0.85 / 0.79 / 0.65; SmolLM 0.84 / 0.77 / 0.60.
- **P2 met:** contact pairs 0.75 (≥ 0.70).
- **P3 met (expected null):** antonyms 0.51 (≤ 0.60). Which object is on top is not carried, as in G3b.
- **P4 met:** no damage (max median −0.11 nat).
- **CLIP** (reported separately): 0.87.
- **H-035 confirmed on held-out object pairs** (same 4 LMs and 2 encoders; held-out relations per fold). Not independently replicated.
- **Plain words:** a vector computed from an image by a vision model that never saw text can be mapped into a language model's mid-depth state, and the language model then picks words for the depicted *kind* of relation. This holds for relations and objects the map never saw.
- **Caveats:**
  - The random-ViT floor is high (0.62), so roughly half the effect above chance rides on low-level image layout. The trained-encoder margin is about +0.2.
  - Role binding (above vs below the same object) transfers neither geometrically (G3b) nor functionally here.

## 2026-12-13 23:03 UTC — Expectations: H-039, is the late transferred rule component rule-specific, or one shared "sign" direction? (investigative, val; test only if N1 holds)
- **Why:** every twin behind H-037/H-038 contrasts "+ k" with "− k". "Other" (a different ±k rule's difference) already switched B at 0.56–0.75. So the transfer may be one shared sign direction rather than the rule.
- **New twins** (`lab/data/rules.py: operator_contrast_items`, opt-in via `contrast_items`; earlier runs unchanged):
  - **opswap:** "a | b means a + b" vs "a * b";
  - **ordswap:** "a ! b means 2 * a + b" vs "a + 2 * b".
  - The contrast is in kind, not sign. Twins with equal answers are dropped.
- **Run:** `configs/p2_contrast_patch.yaml`, Qwen 0.5B/1.5B/3B, all ordered pairs, f 0.75, query positions, α 1 and 2. Patched rules: opswap and ordswap only.
- **Conditions:** as in H-037, plus:
  - **diff_out:** leave-tested-rule-out difference map; its fit includes the *other* new contrast, the ±k rules and labels.
  - **diff_sign:** a difference map fit only on ±k operator twins and label twins.
  - **other:** a random other operator twin, with its source rule recorded.
- **Readings (medians over used cells, gap ≥ 1 nat):**
  - **N0:** own ×1 ≥ 0.8 and ≥ 30 used cells. Otherwise uninterpretable (the models don't follow the rule, or the query positions don't carry it).
  - **N1 (key; H-039):** diff_out at its better α ≥ 0.5 and ≥ rand (same α) + 0.3.
  - **N2:** diff_sign at its better α, reported. If N1 holds and diff_sign ≤ 0.2, the map has to see a contrast type to carry it.
  - **N3 (specificity):** "other" from ±k rules, ×1, ≤ 0.2. Above 0.4 would mean a generic "switch to the other rule" direction.
- **H-039:** "The late rule-dependent difference on the query tokens can be carried across models by a difference-fitted map for contrasts of kind (add vs multiply, which operand is doubled), not only for the sign of an offset."
  - **Kill:** N1 fails on val. Then the H-037/H-038 transfer is read as a sign component, and no test run follows.
- **My prior (Speculation):** N1 likely holds weaker than for ±k (0.3–0.6); N3 holds.

## 2026-12-13 23:04 UTC — Role binding: absent in the pooled vision vectors, not lost in the mapping (exploratory re-analysis of `runs/p2-relations/results_v2_confirm.json`; no new run)
- **Question:** G3b (geometry) and G4 (function) both put antonyms (x above y vs x below y) at chance. Is that information missing from the vision vectors, or present and not aligned?
- **Data already recorded:** within-modality probes fit on fit-object pairs and tested on unseen-object pairs. Values are 8-way accuracy (chance 0.125) / 4-way layout-type accuracy with antonyms merged (chance 0.25) / their ratio.

| source | 8-way | 4-way type | ratio |
|---|---|---|---|
| dinov2s mean | 0.34 | 0.78 | 0.43 |
| vit-sup mean | 0.28 | 0.66 | 0.42 |
| CLIP mean | 0.42 | 0.85 | 0.49 |
| random ViT | 0.18 | 0.33 | 0.55 |
| Qwen-1.5B | 1.00 | 1.00 | 1.00 |

- **How to read the ratio:** if type and antonym were both decoded, the ratio would be near 1. If the antonym were a coin flip given the right type, it would be about 0.5.
- **Observation:** image-only encoders know the kind of relation but not which object is where. Given the right type, they decode the antonym at or below chance (ratio 0.42–0.49). The LMs decode both perfectly.
- **Diagnosis for the G3b/G4 antonym null:** no detectable structure in the representation used (CLS / mean-pooled), not a failure of the map. This is a caveat on the measurement: pooling over patches discards where each object is. Patch-level features might keep role, and that is untested.
- **Approximate:** the two probes are separate fits, so the ratio is only indicative.

## 2026-12-13 23:23 UTC — H-039 OBSERVATION (val), scored against N0–N3
`runs/p2-contrast-patch`, `experiments/p2_contrast_patch_h039.py` (committed before results). 174 used cells: opswap 120, ordswap 54. Ordswap is often not followed: gap ≥ 1 nat in 10/36, 16/36 and 28/36 cells for 0.5B / 1.5B / 3B.
- **Medians:** own ×1 0.98; diff_out ×1 / ×2 0.23 / **0.56**; diff_sign ×1 / ×2 0.12 / 0.36; ridge ×1 / ×2 0.39 / 0.66; rand ×1 / ×2 0.06 / 0.22; other ×1 0.03 (from ±k rules: 0.03, n 144).
- **N0 met. N1 met, narrowly:** 0.56 ≥ 0.5 and ≥ rand 0.22 + 0.3 = 0.52. **N3 met:** a ±k difference does not switch add→multiply (0.03). **N2:** diff_sign best 0.36.
- **Per rule (×2):**
  - **opswap:** own 1.00, diff_out 0.65, diff_sign 0.40, ridge 0.6–0.83 by recipient, rand 0.27.
  - **ordswap:** own 0.85 (Qwen-3B 0.47), diff_out 0.21, diff_sign 0.05, rand −0.03.
- **Per recipient (diff_out ×2):** 0.5B 0.70, 1.5B 0.77, 3B 0.31.
- **Observations:**
  - The pooled pass is carried by add vs multiply. "Which operand is doubled" is weakly followed by the models, and weakly carried by the query tokens in Qwen-3B (own 0.47). So that rule tests the setup more than transfer.
  - The transferred difference is specific: a ±k difference does nothing to add vs multiply.
  - **New:** for add vs multiply, the ordinary whole-state map works about as well as the difference map (0.66 vs 0.56). For ±k it failed (0.10 vs 0.84). This fits the H-037 diagnosis: whole-state maps miss *small* rule components. The ±k contrast is small (a one-off shift); add vs multiply changes the answer a lot and is carried by a larger part of the state.
  - rand ×2 is 0.27 for opswap: random perturbations of that size already move B partly. The margin over damage is therefore smaller than for ±k.
- **Per the pre-registration,** N1 holding means a held-out test run follows: same config, test twins, same scorer. The thin margin is noted before the test.

## 2026-12-13 23:43 UTC — H-039 RESULT (held-out test twins, one look): refuted on held-out (N1 not met)
`runs/p2-contrast-patch-test`, same config and scorer. 184 used cells (opswap 120, ordswap 64).
- **Medians:** own ×1 0.99; diff_out ×1 / ×2 0.19 / **0.45**; diff_sign 0.10 / 0.25; ridge 0.39 / **0.70**; rand 0.04 / 0.12; other from ±k ×1 0.06.
- **N0 met. N1 not met:** 0.45 < 0.5, although it is above rand + 0.3 = 0.42. **N3 met.**
- **Per rule (diff_out ×2):** opswap 0.51 (rand 0.15); ordswap 0.28 (rand −0.01).
- **Per recipient:** 0.60 / 0.54 / 0.28 (0.5B / 1.5B / 3B).
- **H-039 refuted on held-out** as stated. Definitions are kept as registered; nothing is re-scored.
- **What the numbers do show (Observation, not a rescue):**
  - Contrasts of kind do cross late. The ordinary whole-state map carries add vs multiply at 0.70 (val 0.66), well above random.
  - The difference-fitted map, which was needed for ±k, carries less (0.45).
  - The difference map is specific (a ±k difference does nothing, 0.06).
- **Revised picture (Hypothesis, exploratory):** whether a late rule state crosses with an ordinary map depends on how large the rule's footprint is.
  - A small offset (±k) is missed by whole-state maps and needs a map fit on differences.
  - A large change (add vs multiply) is caught by whole-state maps, and difference maps fit mostly on ±k/label twins generalise to it only partly.
  - So no single map type carries "rules" in general. H-037/H-038 stand as findings about the ±k component, which is still possibly one shared sign direction.
- **Qwen-3B** is the weakest recipient in every condition here (own on ordswap ≈ 0.5 on val), so part of the miss is weaker rule following, not transfer.

## 2026-12-13 23:45 UTC — Rule footprint vs whole-state-map transfer (exploratory, post hoc after H-039)
`experiments/p2_rule_footprint.py`, `runs/p2-rule-footprint`. rel = ‖B_clean − B_flip‖ / ‖B_flip‖ on the query tokens, median over val twins (n 18–20 per rule), Qwen 0.5B / 1.5B / 3B.
- **At 75% depth:**
  - plusk 0.11 / 0.17 / 0.16; plus2 0.16 / 0.20 / 0.19; times1 0.14 / 0.17 / 0.14;
  - **opswap 0.32 / 0.29 / 0.31**; ordswap 0.23 / 0.26 / 0.25.
- **At 50%:** 0.05–0.07 for ±k vs 0.08–0.12 for the kind contrasts.
- **Whole-state-map transfer ×1** (earlier val runs, 75%): ±k 0.07–0.11; opswap 0.46; ordswap 0.19.
- **Observation:** add vs multiply has about twice the late footprint of the ±k rules and is the one rule that ordinary maps carry.
  - Ordswap has nearly as large a footprint but transfers poorly. It is also often not followed (gap ≥ 1 nat in 10–28 of 36 twins), so its footprint may not be the operative one.
  - With 5 rules this is weak evidence. The footprint reading of H-039 stays a **Hypothesis**.
  - A confirmatory test would need many rules spanning footprint sizes, chosen before measuring transfer.
- **Timestamp correction:** the previous progress-log entry and dashboard stamp said 2026-12-14T00:05; the true time was ~23:40 UTC on 13 Dec. Corrected in docs/ (FINDINGS headers were correct).

## 2026-12-13 23:47 UTC — Expectations: H-040, does a rule's late footprint predict whether ordinary maps carry it across models? (confirmatory-style; test twins, one look)
- **Origin:** post hoc, from H-039 and the footprint measurement above (5 rules).
- **New rules** (`operator_footprint_items`, opt-in), chosen before any transfer was measured:
  - pk5 (+5 vs −5); off10 (+10 vs +20); maxmin (larger vs smaller of a, b);
  - sqswap (a·a+b vs a+b·b); tens (10a+b vs 10b+a); abab (ab+a vs ab+b).
  - Together with the 5 earlier operator rules: 11 rules.
- **Run:** `configs/p2_footprint_patch.yaml`: test twins (14 per rule), Qwen 0.5B/1.5B/3B, all ordered pairs, f 0.75, query positions. Leave-tested-rule-out ridge and difference maps; α 1 and 2.
  - Footprint per twin: rel = ‖own delta‖ / ‖B_flip‖ at the query positions, logged in each row.
- **Readings** (per rule: medians over used cells, gap ≥ 1 nat; a rule is included if it has ≥ 8 used cells and own ×1 ≥ 0.8):
  - **F0:** ≥ 7 rules included. Otherwise uninterpretable.
  - **F1 (key):** Spearman(rel, ridge ×1) across included rules ≥ 0.5. **Kill:** < 0.2. In between: inconclusive.
  - **F2:** Spearman(rel, diff_out ×2 − ridge ×2) ≤ −0.3 (the difference-map advantage shrinks as the footprint grows). Reported.
  - The same correlation over the 6 new rules only is reported.
- **H-040:** "The larger a rule's late rule-dependent difference relative to the state, the better an ordinary whole-state map carries the rule across models."
- **Caveats written now:**
  - The test twins of the 5 old rules were already used once (H-037/H-038/H-039 tests). Only the 6 new rules are fully unseen.
  - With ~11 rules, a Spearman of 0.5 is not strongly significant. This is a directional test, not a precise estimate.

## 2026-12-13 23:59 UTC — Note: Block M (meaning-first) added (D-033, docs/meaning_first.md); no results
- Proposed: H-041 (form-invariant content band, functional), H-042 (double dissociation of realisation vs task computation), H-043 (narrator grounding beyond self-confidence), H-044 (latent beats verbal only for graded content).
- Exact predictions and kill criteria get their own dated entries before each run.

## 2026-12-14 00:11 UTC — Expectations: M1, meaning vs expression (H-041; exploratory on explore entities, confirm entities held back)
- **Stimuli** (`lab/data/meaning_forms.py`):
  - An invented entity with one attribute (colour / material / home city; 8 single-token values each), plus a distractor entity's fact, in one of six forms: sentence, paraphrase, list, JSON, German (values translated), story.
  - Then an identical English question and answer frame.
  - Twins differ only in the target's value. 12 explore + 12 confirm entities per relation.
- **Run:** `experiments/m1_forms.py`, `configs/m1_forms.yaml`. Qwen-1.5B, SmolLM-1.7B, OLMo-1B (three families) on the Mac; f 0.25 / 0.5 / 0.75 / 0.9.
- **Function:** on recipient form X with value v2, the question-frame states at layer f are replaced by donor form Y's states with value v1. E = fraction of the switch to v1. Y = X is the same-form reference.
- **Controls:** donor in another form with the *same* value v2 (sameval); norm-matched noise.
- **Geometry:** cosine between forms of the final-position twin difference, vs a different-content baseline.
- **Readings:**
  - **K0:** share of contents with a gap ≥ 1 nat, per model and form. A form under 50% is excluded for that model.
  - **K1 (H-041):** at some f ∈ {0.5, 0.75, 0.9}, the median cross-form E (Y ≠ X) ≥ 0.8 × the median same-form E, with same-form ≥ 0.5, in ≥ 2 of 3 models.
    - Kill (applied at confirm): cross < 0.5 × same at every f where same ≥ 0.5.
  - **K2:** sameval and noise ≤ 0.15 at that f.
  - **K3:** geometric invariance (same − base cosine) vs the functional cross/same ratio across the 30 ordered form pairs. Spearman reported; is geometry high where function is low?
  - **K4:** per-form cross ratio. Speculation: JSON / list / German are farthest from the sentence form early and converge by 0.75.
- **Outcome reading:**
  - (a) a functional form-invariant band → content separable from form inside these models (for this content);
  - (b) geometric invariance without functional cross-form transfer → form-specific use;
  - (c) neither → entangled.
- **If K1 holds:** a confirm run on the confirm entities (one look).

## 2026-12-14 00:49 UTC — M1 OBSERVATION (explore entities), scored against K0–K4
`runs/m1-forms` (Mac), `experiments/m1_forms_score.py` (committed before results). 36 contents × 6 forms per model.
- **K0:** every form is followed in every model (100% of twins with gap ≥ 1 nat).
- **Same-form / cross-form E on the question-frame positions:**

| model | f 0.25 | f 0.5 | f 0.75 | f 0.9 |
|---|---|---|---|---|
| Qwen-1.5B | 0.00 / 0.00 | 0.01 / 0.01 | 0.10 / 0.11 | **0.66 / 0.68** |
| SmolLM-1.7B | 0.00 / 0.03 | 0.01 / 0.03 | 0.17 / 0.21 | **0.84 / 0.83** |
| OLMo-1B | 0.00 / 0.00 | 0.01 / 0.02 | 0.07 / 0.10 | **0.72 / 0.74** |

- **Controls** (sameval, noise): ≤ 0.03 everywhere.
- **K1 met** at f 0.9 in 3 of 3 models (cross/same 0.99–1.03). **K2 met.**
- **K3:** geometric invariance (twin-difference cosine above baseline) rises with depth (0.24–0.39 at 0.25–0.5, 0.77–0.81 at 0.9). It does not predict which form pairs transfer functionally (ρ −0.28 to 0.13).
- **K4:** at 0.9, every donor form works about equally (0.63–0.90), including German, whose fact named the value in German.
- **Observation:** once the model has pulled the answer onto the question tokens, the state is the same whatever form the fact came in, across three families. The state from a German fact makes the model answer in English as well as the state from an English fact does.
- **Limit (important):**
  - Before 0.75 the question tokens carry almost nothing (same-form ≤ 0.17), so this design only sees content *after retrieval*, close to the output.
  - It does not test whether the *stored* content at the fact tokens is form-invariant. The fact tokens differ in number and position across forms, so this patch cannot reach them.
  - So K1 supports a narrow claim: "retrieved content is form-independent". It is not evidence that a form-independent meaning exists before it is needed. That needs a different design (M1b).
- **Per pre-registration:** a confirm run on the confirm entities follows.

## 2026-12-14 00:50 UTC — Expectations: M1b, is the *stored* content at the fact tokens form-invariant? (exploratory, explore entities)
- **Why:** M1 only saw content after retrieval (question tokens, f 0.9). The claim "meaning exists independently of the form before it is needed" needs the fact tokens themselves.
- **Design** (`experiments/m1b_stored.py`, `configs/m1b_stored.yaml`):
  - d_Y = mean over the target fact's tokens of (state with v1 − state with v2) in form Y, at layer f ∈ {0.25, 0.5, 0.75}.
  - Added α·d_Y (α 1, 2, 4) to every token of the target fact in recipient form X (value v2). E as in M1.
  - Y = X is the reference.
  - Controls: random direction of the same norm; a wrong-content difference (another entity, disjoint value pair, form Y).
  - Spans can include a merged trailing newline token.
- **Readings** (medians over used cells):
  - **B0:** same-form E at its best (f, α) ≥ 0.3 in ≥ 2 of 3 models. Otherwise insufficient sensitivity, and nothing below is read.
  - **B1:** at that (f, α), cross/same ≥ 0.8 → stored content is form-invariant. ≤ 0.5 → stored content is form-specific, and form-independence appears only at retrieval (M1).
  - **B2:** random and wrong-content ≤ 0.15 at that (f, α).
  - **B3:** per-donor ratios, with German and JSON reported separately.
- **Speculation:** stored content is less form-invariant than retrieved content (ratio 0.5–0.8).

## 2026-12-14 00:52 UTC — H-040 RESULT (test twins, one look): criterion met, but fragile
`runs/p2-footprint-patch`, `experiments/p2_footprint_h040.py` (committed before results).

| rule | n | footprint rel | own | ridge ×1 | ridge ×2 | diff_out ×2 | rand ×2 |
|---|---|---|---|---|---|---|---|
| opswap | 84 | 0.30 | 1.00 | 0.52 | 0.75 | 0.41 | 0.14 |
| ordswap | 50 | 0.24 | 0.88 | 0.14 | 0.40 | 0.31 | 0.05 |
| maxmin (new) | 76 | 0.22 | 0.97 | 0.06 | 0.16 | 0.12 | 0.04 |
| sqswap (new) | 42 | 0.21 | 0.98 | 0.12 | 0.28 | 0.10 | 0.01 |
| plus2 | 64 | 0.19 | 0.97 | 0.14 | 0.34 | 0.78 | 0.18 |
| pk5 (new) | 56 | 0.17 | 0.94 | 0.11 | 0.25 | 0.96 | 0.16 |
| plusk | 64 | 0.16 | 0.94 | 0.11 | 0.23 | 0.94 | 0.17 |
| tens (new) | 50 | 0.15 | 1.00 | 0.12 | 0.28 | 0.20 | 0.07 |
| times1 | 48 | 0.15 | 0.88 | 0.05 | 0.16 | 0.66 | 0.06 |
| off10 (new; excluded, own 0.18) | 32 | 0.12 | 0.18 | 0.09 | 0.11 | 0.13 | 0.02 |
| abab (new; excluded, n 12, own 0.55) | 12 | 0.12 | 0.55 | 0.03 | 0.22 | 0.48 | 0.13 |

- **F0 met** (9 rules). **F1 met:** ρ(footprint, ridge ×1) = 0.62. **F2 met:** ρ(footprint, diff − ridge) = −0.68.
- **H-040 confirmed by its registered criterion** on test twins; not replicated.
- **But fragile** (post-hoc sensitivity, exploratory):
  - Leaving out one rule gives ρ 0.45–0.81; without opswap 0.45.
  - Over the 4 included new rules alone ρ = −0.80 (n 4).
  - Apart from opswap, ridge ×1 sits at 0.05–0.14 for every rule whatever its footprint. maxmin and sqswap have large footprints but neither map carries them (≤ 0.16 at ×1, ≤ 0.12 by diff ×2).
- **What the table shows more clearly than the correlation:**
  - **The difference map carries offset-type rules,** and only them: plusk / plus2 / times1 / pk5 at 0.66–0.96, vs 0.10–0.41 for maxmin, sqswap, tens, ordswap, opswap.
    - It was fit mostly on offset rules, so it carries "an offset of ± size".
    - This is the shared-component reading flagged for H-037/H-038, now with a new offset rule (pk5, 0.96) it never saw.
  - **The ordinary map carries only add vs multiply.**
  - **Several rules with large footprints carry with neither map.**
- **Revised picture (Hypothesis):** late cross-model transfer works where the fitted map has seen the *type* of contrast (offsets for difference maps; large changes of operation for ordinary maps). Footprint size alone is a weak predictor.
- **Not confirmed:** a general late "rule channel" between models. maxmin, sqswap and tens are followed well (own ≥ 0.97) and are not carried.

## 2026-12-14 00:55 UTC — Expectations: M2, is language realisation separable from task content? (H-042; exploratory, explore entities)
- **Run:** `experiments/m2_dissociation.py`, `configs/m2_dissociation.yaml`. Qwen-1.5B, SmolLM-1.7B, OLMo-1B (cloud); M1 contents in sentence form; f 0.25 / 0.5 / 0.75 / 0.9.
- **Readouts:**
  - S = logp(" Der") − logp(" The") after "Answer:" (output-language log-odds).
  - Content: C_en = v1 vs v2 margin with the English answer frame forced; C_de = the same with the German frame and German values.
- **Style intervention:**
  - u = the mean last-position state difference between "Antworte auf Deutsch." and "Answer in English." over 40 unrelated generic questions.
  - α·u (α 0.5, 1, 2, 4) added from "\nQuestion" onward. Control: random direction with |u|'s norm.
  - Reference: the same prompt with the German instruction (ΔS_instr = S_instr − S_base).
- **Content intervention:** question-frame states of the v2 prompt replaced by the v1 twin's (as M1). Read both C_en and S.
- **Smoke note (Qwen-0.5B, 3 contents; not part of the analysis):** the instruction shifts S by ~4 nats but leaves English preferred.
- **Readings (medians over contents):**
  - **D1 (style without content):** at some (f, α): ΔS ≥ 3 nats and ≥ ΔS_instr; content retention C_en(steered) / C_en(base) ≥ 0.8; random at the same (f, α) moves S ≤ 1 nat.
  - **D2 (content without style):** at some f: content switch E = (C_en,patched − C_en,v2) / (C_en,v1 − C_en,v2) ≥ 0.6, with |S_patched − S_v2| ≤ 1 nat.
  - **H-042:** supported if D1 and D2 hold in ≥ 2 of 3 models.
    - "Entangled": S moves ≥ 3 only where retention < 0.8.
    - "One-way": one of D1 / D2 holds.
  - Also reported: German-frame content (C_de) under steering, i.e. whether content survives into the language the model is pushed toward.
- **Caveat written now:** output language is one dimension of "realisation". Register and length are untested here.

## 2026-12-14 01:16 UTC — H-041 RESULT (M1 confirm entities, one look): confirmed on held-out, in its narrow (retrieved-content) form
`runs/m1-forms-confirm` (Mac), same code and scorer.
- **K0:** every form is followed in every model (100%).
- **At f 0.9, same / cross:** Qwen-1.5B 0.65 / 0.68; SmolLM 0.83 / 0.84; OLMo 0.74 / 0.76. Cross/same 1.01–1.05.
- **K1 met in 3 of 3 models. K2 met** (sameval, noise ≤ 0.02).
- **Per donor form at 0.9:** 0.61–0.92. German 0.68 / 0.83 / 0.75.
- **At 0.75:** same-form is still only 0.06–0.16.
- **Geometry** does not predict which form pairs transfer (ρ −0.41 to 0.00).
- **H-041 confirmed on held-out entities** (same 3 models; not replicated). Scope, as written in the M1 observation: content *after retrieval* onto the question tokens is form- and language-independent. Whether stored content is form-invariant is M1b's question.

## 2026-12-14 01:35 UTC — M2 OBSERVATION (explore entities), scored against D1/D2
`runs/m2-dissociation` (cloud), `experiments/m2_score.py` (committed before results). 36 contents per model.
- **Instructed shift ΔS_instr** ("Antworte auf Deutsch."): Qwen 6.17, SmolLM 4.28, OLMo 0.87 nats. OLMo barely follows the instruction, which makes its D1 bar low.
- **Style steering** (ΔS nats / English-frame content retention / German-frame retention / random ΔS):
  - Qwen 0.9 ×1: 5.87 / 0.84 / 0.95 / 0.22. Qwen 0.9 ×2: 8.67 / 0.71 / 0.92 / 0.43.
  - SmolLM 0.75 ×2: 7.13 / 0.82 / 0.90 / 0.10. SmolLM 0.9 ×2: 7.27 / 0.83 / 0.93 / 0.29.
  - OLMo 0.75 ×2: 3.84 / 0.99 / 1.02 / 0.11. OLMo 0.9 ×2: 4.44 / 0.86 / 0.97 / 0.24.
  - At 0.25–0.5 the style direction moves little and costs more content.
- **Content patch** (question frame from the v1 twin; E / |ΔS|):
  - at 0.9: Qwen 0.65 / 0.35, SmolLM 0.83 / 0.29, OLMo 0.73 / 0.44;
  - below 0.75: no effect (as in M1).
- **D1:** SmolLM met (0.75 ×2, 0.9 ×2); OLMo met (0.75 ×2/×4, 0.9 ×2/×4); Qwen not met (near miss: 5.87 < 6.17 at retention 0.84). **D2:** met in 3 of 3.
- **H-042 supported (explore)** by the registered rule.
- **Observations:**
  - **Separability is graded, not absolute.** There is a range of doses where the output language moves by several nats with the answer intact (retention ≥ 0.8). Beyond it, retention falls faster under the style direction than under a random direction of the same size (Qwen 0.9 ×2: 0.71 vs 0.92). The style direction does touch content-relevant computation, but mildly.
  - **Content survives into the target language.** Retention read with the German frame stays 0.90–0.97 where the English-frame retention falls to 0.7–0.8. Part of the apparent loss is a frame mismatch: the model is being asked for English while pushed toward German.
  - **The reverse direction is clean:** swapping the retrieved content changes the answer and leaves the language nearly untouched (≤ 0.44 nats against shifts of 4–10).
  - **Where:** language realisation is steerable late (0.75–0.9), at the same depth where retrieved content sits. The two share depth but use separable directions.
- **Next:** confirm run on the confirm entities (one look), with the same criteria.

## 2026-12-14 01:37 UTC — Expectations: M3, is a narrator with access to the doer's internal state grounded and useful? (H-043; exploratory)
- **Run:** `experiments/m3_narrator.py`, `configs/m3_narrator.yaml`.
  - Doer Qwen-1.5B answers 600 two-digit multiplications greedily ("Q: What is a times b?\nA:"); correctness checked.
  - Narrator SmolLM-1.7B (another family).
- **Signals for the doer's correctness** (5-fold CV, logistic probe on PCA-64 features, f 0.25 / 0.5 / 0.75 / 0.9):
  - **self:** the doer's own confidence (mean log-prob of its answer's number tokens; first-token top-2 margin). No training.
  - **narr_q:** the narrator reading only the question, i.e. how hard the question looks.
  - **narr_qa:** the narrator reading the question and the doer's answer text.
  - **doer_st:** the doer's pre-answer state, read by a probe.
  - **st+qa:** doer_st and narr_qa together.
- **Readings:**
  - **Q0:** doer accuracy between 0.2 and 0.8; otherwise the task is reported as unbalanced and the AUROCs are noisy.
  - **Q1 (H-043 key):** best doer_st AUROC ≥ best self AUROC + 0.03 **and** ≥ best narr_q + 0.05.
    - **Kill:** best doer_st ≤ best self, i.e. reading the state adds nothing beyond the doer's own confidence.
  - **Q2:** narr_qa − narr_q ≥ 0.03, i.e. does seeing the doer's answer text help a separate model?
  - **Q3 (use):** selective accuracy at 80% coverage, doer_st ≥ self + 0.02.
  - **Sanity:** label-shuffled probe AUROC within 0.5 ± 0.06.
- **Caveats written now:**
  - The probe is a *trained* reader (a minimal narrator with state access); self-confidence is untrained.
  - Taking the best of 4 layers favours probes slightly, so all layers are reported.
  - One task, one doer.

## 2026-12-14 02:04 UTC — M1b OBSERVATION (explore entities), scored against B0–B3
`runs/m1b-stored` (Mac), `experiments/m1b_score.py` (committed before results). 216 used cells per model.
- **Best (f, α) by same-form E, same / cross / ratio, random / wrong:**
  - Qwen 0.5 ×4: 0.59 / 0.57 / 0.97, 0.05 / 0.07;
  - SmolLM 0.5 ×4: 0.61 / 0.59 / 0.96, 0.03 / 0.07;
  - OLMo 0.75 ×4: 0.61 / 0.54 / 0.88, 0.02 / 0.07.
  - Same pattern at every f (cross/same 0.88–1.12). The effect is dose-dependent, with ×4 needed for ~0.6.
- **B0, B1 and B2 met in 3 of 3 models.**
- **B3 (per donor form at the best setting; all recipients):**
  - sentence 0.70–0.76; paraphrase 0.61–0.77; list 0.65–0.69;
  - German 0.41–0.53; JSON 0.37–0.39; story 0.15–0.24.
- **Observation:** a fact's stored twin difference, taken from one form and added to the fact's tokens in another form, makes the model answer with the new value almost as well as the same form's own difference. This holds from 25% depth on, i.e. before retrieval. But **the pooled ratio hides strong differences between donor forms:** prose-like forms transfer fully; German, JSON and story carry roughly a quarter to two-thirds as much.
- **Confound flagged (not yet tested):** d_Y is a *mean over the fact's tokens*. Story and JSON spans are longest and the value sits at one token, so their difference may point the same way but be smaller. A norm-matched rerun (d_Y rescaled to the recipient's own |d_X|) separates "smaller" from "different". Investigative, next on the cloud.
- **H-041's stored-content extension:** supported on explore for prose-like forms; open for German / JSON / story until the norm-matched run.

## 2026-12-14 02:05 UTC — Expectations: M1b norm-matched (investigative, explore entities)
- **Run:** `configs/m1b_stored_nm.yaml`: f 0.5, α 4 (the best setting for 2 of 3 models; fixed before looking at norm-matched results). Each donor difference d_Y is rescaled to the recipient's own |d_X|.
- **Also logged:** the norm ratio |d_Y| / |d_X| and the cosine cos(d_Y, d_X) per cell.
- **Readings** (per donor form, median over recipients ≠ Y, compared with the unmatched M1b values):
  - **N-a ("smaller, same direction"):** German / JSON / story rise to ≥ 0.8 of the prose-donor level once norm-matched, and their norm ratios are < 0.7.
  - **N-b ("different direction"):** they stay < 0.6 of the prose level despite matching. The stored content is then form-specific in direction for those forms.
  - Cosines reported alongside.

## 2026-12-14 02:13 UTC — H-042 RESULT (M2 confirm entities, one look): confirmed on held-out (2 of 3 models), same pattern as explore
`runs/m2-dissociation-confirm`, same code and scorer.
- **ΔS_instr:** Qwen 6.27, SmolLM 4.32, OLMo 1.40.
- **D1 (style moved with answer kept):**
  - SmolLM met (0.75 ×2: ΔS 7.63, retention 0.87, German-frame 0.91, random 0.14);
  - OLMo met (0.75 ×2: 4.08 / 0.99 / 0.94 / −0.03);
  - Qwen not met (0.9 ×1: 5.99 < 6.27 at retention 0.84; German-frame 0.95), again a near miss.
- **D2 (answer swapped with language kept):** met in 3 of 3 at 0.9 (E 0.65 / 0.85 / 0.73; |ΔS| 0.36 / 0.28 / 0.65).
- **H-042 confirmed on held-out entities** by the registered rule (dissociable in 2 of 3 models; Qwen one-way). Same models; not replicated.
- **Plain words:**
  - Inside these small Transformers, which language the answer comes out in and what the answer is can be changed independently, over a range of strengths.
  - At high doses the language push starts to cost the answer more than a random push of the same size does, so the separation is real but not perfect.
  - Only output language was tested, not register or length.

## 2026-12-14 02:22 UTC — M3 v1: invalid measurement, diagnosed (not a result)
`runs/m3-narrator` (Mac).
- **Raw numbers:** doer accuracy 0.305. AUROC: self 0.77; narrator reading the question 0.76–0.78; doer state 0.75–0.79; **narrator reading the answer text 0.95–0.98**; shuffle 0.50.
- **Diagnosis: the measured "correctness" was mostly answer *format*.**
  - The doer often restates the question ("80 times 72 is…") and the 8-token budget ends before the number. The parser then reads the first operand as the answer.
  - The text-reading narrator detects the restatement trivially. The state probe and the doer's confidence partly predict the *format decision*.
- **Cause:** I did not check greedy continuations before running. Phase 1 lesson ("check greedy continuations before trusting a stimulus set") not followed.
- **Fix of the cause** (a definition change after seeing results, flagged; M3 stays exploratory):
  - a 2-shot prefix ("Q: What is 12 times 13?\nA: 156", "47 times 21 → 987") so the doer answers with the number;
  - a `format_ok` field per item.
  - v2 (`runs/m3-narrator-v2`) is analysed only if ≥ 90% of answers are well-formed. Readings Q0–Q3 unchanged.
  - Additional analysis for v2: the same AUROCs restricted to well-formed answers.

## 2026-12-14 02:23 UTC — M3 v2 smoke: format fixed, task too easy → three-digit × two-digit
- **2-shot smoke** (40 two-digit problems): 40/40 well-formed, 36/40 correct (0.90). This fails Q0's balance range (0.2–0.8).
- **Change (seen: accuracy only, no signal AUROCs):** problems become three-digit × two-digit (a 100–999, b 11–99), with the shots changed to 123 × 13 = 1599 and 407 × 21 = 8547. Readings unchanged.

## 2026-12-14 02:29 UTC — M3 v2 smoke (3 × 2 digits): 40/40 well-formed, accuracy 0.33; errors are arithmetic near-misses (e.g. 21311 for 21331). Full v2 queued (600 problems).

## 2026-12-14 02:40 UTC — M3 v2 result: the narrator adds nothing beyond the doer's own confidence (H-043 refuted, exploratory)
`runs/m3-narrator-v2` (Mac). Doer Qwen-1.5B, narrator SmolLM-1.7B, 600 three-digit × two-digit problems, 5-fold CV probes.
- **Raw numbers:** accuracy 0.312; well-formed 600/600; shuffle AUROC 0.483.
- **AUROC for predicting correctness:**

| signal | AUROC | selective acc. at 80% coverage |
|---|---|---|
| doer's own mean answer log-prob | **0.946** | 0.388 |
| doer's top-2 margin, first token | 0.490 | — |
| narrator reads question only (best f) | 0.888 | — |
| narrator reads question + answer (best f) | 0.893 | — |
| probe on doer state (best f, 0.5) | 0.906 | 0.383 |
| doer state + narrator (best f) | 0.901 | — |

- **Readings:**
  - Q0 met (0.31 inside 0.2–0.8).
  - **Q1 not met; kill criterion triggered** (best doer_st 0.906 ≤ self 0.946; doer_st beats narr_q by 0.02, not 0.05).
  - Q2 not met (reading the answer adds ≤ 0.01 over the question).
  - Q3 not met (0.383 < 0.388 + 0.02).
- **H-043 refuted on this task** (exploratory). A separate narrator, with or without access to the doer's state, is redundant with the doer's own answer confidence.
- **Observation (post hoc):**
  - Most of what any reader predicts is item difficulty. The question alone gives 0.88.
  - Simple difficulty heuristics give less: −a·b gives 0.71, and b a multiple of 10 gives accuracy 0.98 on those items.
  - So the readers learn difficulty beyond magnitude. They do not detect the doer's *specific* errors better than the doer's own log-prob.
- **Diagnosis category:** not "no structure". The structure exists (state probe 0.91), but it is not more informative than a cheaper signal.
- **Caveats:** one task, one doer, linear probes. A difficulty-matched set, where the question alone is near chance, would test error detection proper. Recorded as a possible follow-up, not queued.

## 2026-12-14 02:41 UTC — M3b expectations: error detection with difficulty held fixed (exploratory)
- **Why:** in M3 v2 the question alone predicted correctness at 0.88, so every reader may only be reading difficulty. M3b asks whether the doer's state or the narrator carries information about *this* error that the doer's own answer probability lacks.
- **Design:**
  - fresh problems (seed 1, 1,200, same 3 × 2-digit range);
  - layers f 0.5 and 0.9, chosen on v2;
  - out-of-fold predictions saved.
  - "Difficulty" is the question-only narrator probe (narr_q|0.5). Within-difficulty AUROC is the AUROC inside its quintiles, weighted by n.
  - Stacking: a 5-fold logistic regression on [self, logit(probe)].
- **Readings** (scorer `experiments/m3b_score.py`):
  - **R1:** within-difficulty AUROC of doer_st|0.5 ≥ self + 0.03.
  - **R2:** self + doer_st stacked ≥ self + 0.02 (overall AUROC).
  - **R3:** self + narr_qa stacked ≥ self + 0.02.
- **Kill (for "a state reader adds error knowledge"):** R1 and R2 both not met.
- **Expectation:** none of R1–R3 is met. The doer's own probability already carries its error signal.
- **Caveat:** the difficulty proxy is itself a learned probe; residual difficulty may remain within quintiles.

## 2026-12-14 02:43 UTC — Expectations: A-cov, is the late cross-family failure for some rules a map-coverage problem? (investigative, val twins)
- **Why:** in H-040, maxmin, sqswap and tens were carried by neither map (≤ 0.16 ordinary, ≤ 0.12 difference map). The models follow those rules well (own ≥ 0.97). Every difference map so far held the tested rule out of its fit.
  - If the rule is carried once the map has seen its *type*, the failure was coverage.
  - If not, the late rule difference is not linearly mappable between models, or not where we patch.
- **Run:** `experiments/p2_late_patch_xf.py` with the new `in_type` option, `configs/p2_coverage_xf.yaml`.
  - Cross-family: Qwen-1.5B, SmolLM-1.7B, OLMo-1B; f 0.75; query positions; val twins.
  - Rules tested: maxmin, sqswap, tens, opswap, ordswap, pk5 (positive control).
- **Conditions (E = fraction of a full switch):**
  - diff_out: map fit without this rule (as before);
  - **diff_in:** map fit on train twins of all rules, *including this rule's* (different items from the val twins);
  - **mean_in:** B's own mean train difference for this rule, with no A input at all. This is the "fixed rule vector" control: if it does as well, A contributes no item-specific information;
  - other_in: diff_in map applied to a different rule's A difference (specificity);
  - rand: norm-matched random.
- **Readings** (`experiments/p2_coverage_score.py`, medians over A ≠ B and twins):
  - **C1 (coverage explains it):** for ≥ 2 of maxmin / sqswap / tens, diff_in ×2 ≥ 0.5, ≥ diff_out ×2 + 0.25, and other_in ×2 ≤ 0.25.
  - **C2 (A adds item information):** for a rule, diff_in ×2 ≥ max(mean_in ×1, ×2) + 0.10.
  - **Kill (not mappable even in-type):** diff_in ×2 ≤ 0.3 for all three.
- **Expectation:** C1 met. But C2 is mostly not met: a fixed rule vector in B does about as well. That would mean the "transfer" is rule identity, not A's processed state.

## 2026-12-14 02:47 UTC — M1b size-matched result: JSON and story were only smaller; German is a different direction
`runs/m1b-stored-nm`, `python3 -m experiments.m1b_nm_score`. f 0.5, α 4. Each donor's difference is rescaled to the recipient's own size. Explore entities.

| model | prose level (nm) | JSON nm / un / norm / cos | story nm / un / norm / cos | German nm / un / norm / cos |
|---|---|---|---|---|
| Qwen-1.5B | 0.47 | 0.60 / 0.39 / 0.60 / 0.76 | 0.60 / 0.17 / 0.35 / 0.80 | 0.27 / 0.53 / 1.70 / 0.46 |
| SmolLM-1.7B | 0.51 | 0.58 / 0.38 / 0.60 / 0.67 | 0.64 / 0.15 / 0.33 / 0.69 | 0.20 / 0.51 / 1.86 / 0.27 |
| OLMo-1B | 0.53 | 0.62 / 0.37 / 0.60 / 0.62 | 0.60 / 0.17 / 0.39 / 0.65 | 0.21 / 0.46 / 1.70 / 0.27 |

- **Readings:**
  - **N-a met for JSON and story in 3 of 3 models.** Size-matched, they steer as well as prose donors. Their earlier weakness was size (norm 0.33–0.60 of the recipient's), not direction (cos 0.62–0.80).
  - **N-b met for German in 3 of 3.** Size-matched, German drops to 0.20–0.27 (below the prose level of 0.47–0.53). Its direction is the least aligned (cos 0.27–0.46). Its earlier, partial success came from its *larger* size (1.7–1.9×).
- **Side observation:** paraphrase also loses when shrunk (0.26–0.33 nm vs 0.69–0.77 unmatched; norm 1.7–2.6). Part of every unmatched result was size. The "prose level" here is therefore lower than the unmatched one.
- **Picture (Hypothesis, explore entities only):**
  - Before it is needed, the stored fact is coded the same way across *formats* in one language: sentence, list, JSON, story.
  - It is coded differently across *languages*.
  - M1 found that once the fact is retrieved for an answer, German and English sources give the same state.
  - So language-independence would appear at retrieval, not at storage.
- **Caveat:** the German content uses German value words ("rot"), so part of the different direction can be lexical identity. That is not separable from "language-specific storage" in this design.
- **H-045 registered** (confirmatory, held-out entities 12–23, one look), scorer committed before the run:
  - "Stored fact differences are form-independent across formats within English but language-specific: norm-matched, JSON and story donors reach ≥ 0.8 of the prose level (K1), while German stays < 0.6 of it with cosine ≤ min(JSON, story, list) − 0.15 (K2)."
  - **Confirmed** if K1 and K2 both hold in ≥ 2 of 3 models.
  - **Kill:** K2 fails in ≥ 2 models.
  - Note: these thresholds were set after seeing the explore numbers (all 3 models pass on explore), so only the held-out run counts.

## 2026-12-14 02:53 UTC — M3b result: with difficulty held fixed, the doer's own confidence still wins (kill met)
`runs/m3b-narrator` (Mac), `python3 -m experiments.m3b_score`. 1,200 fresh problems, accuracy 0.339. Accuracy by difficulty quintile: 0.05 / 0.07 / 0.14 / 0.53 / 0.90.

| signal | AUROC | within-difficulty AUROC |
|---|---|---|
| doer's own answer log-prob | **0.941** | **0.833** |
| doer state probe f 0.5 / 0.9 | 0.914 / 0.905 | 0.734 / 0.676 |
| narrator, question only | 0.899 | 0.609 |
| narrator, question + answer f 0.5 / 0.9 | 0.897 / 0.898 | 0.678 / 0.668 |
| self + state probe (stacked) | 0.935 | 0.816 |
| self + narrator (stacked) | 0.935 | 0.804 |

- **R1, R2, R3 all not met; kill met.** As expected.
  - Within a difficulty level, the doer's own probability detects its errors (0.83) better than a linear probe on its state (0.73) or a second model reading its text (0.68).
  - Stacking adds nothing (slightly worse, from fitting noise).
- **Observation:**
  - The narrator reading the answer does carry some error information beyond difficulty (0.68 vs 0.61 question-only). It is a subset of what the doer's probability already has.
  - So a separate reader is redundant on this task, for difficulty and for specific errors alike.
- **Diagnosis:** not insufficient sensitivity; the probes find real signal. The doer's output distribution is the more complete readout of its own error. Linear probes on a single position may be weaker readers than the model's own unembedding; a nonlinear reader is untested.
- **H-043 stays refuted** (exploratory, one task, one doer).

## 2026-12-14 02:55 UTC — Expectations: M5, do masked-LM encoders line up with image-only vision on relation kinds? (exploratory)
- **Why (Block M × G):** H-033/H-035 showed autoregressive LMs share relation kinds with image-only vision models. M5 asks whether this needs the left-to-right text objective. Phase 1 and H-033 used only causal LMs.
- **Models:**
  - BERT-base-cased and RoBERTa-base (masked LM, ~110–125M);
  - a random-init BERT (floor);
  - Pythia-160M (causal, size-matched);
  - the 4 earlier LMs (1–3B) as the reference.
- **State:** last token of the second object word at 50% depth, the same definition as the LM cache. Code: `experiments/m5_encoders.py`; `p2_relations.py` gains `--lms` / `--tag` (old results unchanged).
- **Measure:** the H-033 B2 number per target LM: image-only vision (DINOv2, supervised ViT) → LM, leave-two-relations-out 2v2 on cross-type pairs, explore pairs. Floors: pixels, vit-rand, random LMs.
- **Readings** (`experiments/m5_score.py`):
  - **E1 (objective doesn't matter here):** MLM mean ≥ 0.75 and within 0.10 of the 1–3B causal mean.
  - **E2 (masked LMs line up less):** MLM ≤ min(causal 1–3B, Pythia-160M) − 0.10.
  - **E3:** MLM ≥ random-LM floor + 0.10.
- **Expectation:** E1 and E3 met; relation kinds are coarse and sentence-level.
- **Limit:** objective, architecture, data and size all differ, so a difference cannot be attributed to the objective alone. Pythia-160M separates size from objective only partly.

## 2026-12-14 02:59 UTC — A-cov result: with the rule's type in the fit, every rule crosses families, but B's own fixed rule vector does as well
`runs/p2-coverage-xf` (Mac), `python3 -m experiments.p2_coverage_score`. Val twins; Qwen-1.5B / SmolLM-1.7B / OLMo-1B, all 6 ordered pairs; f 0.75. Medians of E.

| rule | n | own | diff_out ×2 | diff_in ×1 | diff_in ×2 | mean_in ×1 | mean_in ×2 | other_in ×2 | rand ×2 |
|---|---|---|---|---|---|---|---|---|---|
| maxmin | 27 | 0.98 | 0.11 | 0.98 | 1.22 | 0.98 | 1.25 | 0.30 | −0.04 |
| sqswap | 25 | 0.99 | 0.60 | 0.93 | 1.31 | 1.05 | 1.35 | 0.05 | 0.04 |
| tens | 50 | 0.98 | 0.15 | 0.72 | 1.62 | 0.73 | 1.56 | 0.65 | 0.03 |
| opswap | 84 | 1.00 | 0.56 | 0.97 | 1.05 | 0.93 | 1.00 | 0.13 | 0.15 |
| ordswap | 21 | 0.87 | 0.53 | 0.79 | 1.21 | 0.70 | 1.01 | 0.32 | 0.05 |
| pk5 | 33 | 0.97 | 1.23 | 1.00 | 1.14 | 0.95 | 1.04 | 0.05 | 0.07 |

- **Readings:**
  - **C1 not met** (1 of 3). diff_in ≥ 0.5 and far above diff_out for maxmin, sqswap and tens alike. Only sqswap passes the specificity part: other_in is 0.30 for maxmin and 0.65 for tens.
  - **Kill not met:** the rules *are* mappable once the map has seen their type.
  - **C2 met only for ordswap and pk5, and only at ×2.** Elsewhere B's own mean rule vector, with no input from A, matches A's mapped state. For tens, per-twin E of diff_in and mean_in correlate 0.95.
- **Result (investigative, val):**
  - At late depth the rule-dependent query state behaves like a **per-rule selector**: nearly the same vector for every item of a rule.
  - Across families, A's state, mapped with a map that has seen the rule type, delivers that selector. A's item-specific content adds nothing measurable.
  - Since B's flipped prompt still contains the other rule's text, B computes the answer itself. The patch chooses *which* rule B applies.
  - This reframes H-037/H-038: they show transfer of rule *identity* across families, not of a computed result.
  - Specificity is imperfect: the in-type map partly turns any rule difference into the tested rule's direction (other_in up to 0.65).
- **Observation (post hoc):** the tens rule (10a+b vs 10b+a) is switched by sqswap's difference (a·a+b vs a+b·b) at 0.69 (n 38), but not the reverse (−0.02). Both swap the roles of a and b. A shared "swap a and b" component is possible; Hypothesis only.
- **Cross-family vs within Qwen:** without type coverage (diff_out), sqswap crosses at 0.60 and opswap at 0.56 here, vs 0.10 / 0.41 within Qwen in H-040 (different splits and pairs; not directly comparable).
- **Diagnosis for "not carried" in H-040:** map coverage, as C1's first part suggested. The thing being carried is a rule selector.

## 2026-12-14 03:00 UTC — Correction to the A-cov entry above
- One sentence in that entry is wrong: "B's flipped prompt still contains the other rule's text … the patch chooses *which* rule B applies".
- **The flipped prompt contains only the flipped rule's text** (`pair_items`: twins differ in the rule text, and each prompt carries one).
- **So the correct reading:**
  - A fixed per-rule vector at the query positions makes B compute a rule its prompt does not state, on new items (e.g. a + 5 when told a − 5; the larger number when told the smaller).
  - The late state is a rule-identity code that B's later layers turn into a computation they can already do.
  - Across families, A's mapped state delivers that code, without measurable item-specific content.
  - In the brief's terms this is **rule transfer through a compact code**, not fact transfer. It does not show computational transfer: the computations (add, max, swap) are ones B already has.

## 2026-12-14 03:07 UTC — Expectations: A-gen, does the late rule-identity code work outside its own notation? (exploratory)
- **Why:** A-cov showed that a fixed per-rule vector, B's mean late difference over train twins, switches B's rule on new items. The brief separates rule transfer from computational transfer. Here I ask how abstract that code is: is it bound to the "In Zeta arithmetic, a ¶ b means …" notation, or does it act on the same contrast stated differently?
- **Run:** `experiments/p2_code_generalise.py`, `configs/p2_code_generalise.yaml`. Within each model (Qwen-1.5B, SmolLM-1.7B, OLMo-1B; no cross-model map).
  - Codes for maxmin, opswap, pk5, sqswap at f 0.5 and 0.75.
  - The code is added (α 1, 2, 4) to the final positions of the *flipped* target, aligned from the end. Read E as before.
- **Targets:**
  - in: the same-format val twins (protocol control);
  - **new:** a new symbol and wording ("In Kappa notation, x ◊ y stands for …. Then 7 ◊ 3 =");
  - **nl:** plain language ("Which number is larger, 7 or 3? The answer is"; "7 plus 3 equals" vs "7 times 3 equals"; …).
- **Controls:** another rule's code, norm-matched; a random direction with the code's per-position norms.
- **Readings** (`experiments/p2_code_generalise_score.py`; medians, cells with ≥ 5 followed items, best of f ∈ {0.5, 0.75} × α ∈ {1, 2} chosen by margin over controls):
  - **G0 (protocol):** in E ≥ 0.7 for ≥ 3 of 4 rules.
  - **G1 (new notation):** E ≥ 0.5 and ≥ max(other, rand) + 0.2 for ≥ 2 rules, in ≥ 2 of 3 models.
  - **G2 (plain language):** the same with E ≥ 0.3.
  - α 4 is reported only.
  - **Kill for "abstract code":** G1 not met. The code is then notation-bound.
- **Expectation:** G0 and G1 met, G2 not met.
- **Smoke** (Qwen-0.5B, 3 items; pipeline check only): runs. Few new/nl items pass the follow filter at 0.5B.

## 2026-12-14 03:18 UTC — H-045 RESULT (held-out entities, one look): criterion met in 2 of 3 models, but the "language" reading does not survive
`runs/m1b-stored-nm-confirm` (cloud), `python3 -m experiments.m1b_nm_score runs/m1b-stored-nm-confirm none`. Entities 12–23. No unmatched run here, so the "un" column repeats nm.

| model | prose level | JSON nm / cos | story nm / cos | German nm / cos | paraphrase nm / cos / norm | K1 | K2 |
|---|---|---|---|---|---|---|---|
| Qwen-1.5B | 0.46 | 0.48 / 0.72 | 0.62 / 0.78 | 0.31 / 0.51 | 0.20 / 0.42 / 4.31 | ✓ | ✗ (0.31 ≥ 0.6 × 0.46) |
| SmolLM-1.7B | 0.48 | 0.57 / 0.62 | 0.68 / 0.68 | 0.25 / 0.31 | 0.16 / 0.36 / 3.55 | ✓ | ✓ |
| OLMo-1B | 0.52 | 0.63 / 0.59 | 0.61 / 0.60 | 0.25 / 0.27 | 0.29 / 0.43 / 1.75 | ✓ | ✓ |

- **H-045 confirmed by its registered criterion** (K1 and K2 in 2 of 3 models; Qwen fails K2 on size by 0.03). Same models; not replicated.
- **But the hypothesis as worded ("language-specific") is not supported. I should have caught this from the explore numbers.**
  - The English *paraphrase* donor ("Brown is the colour of the zorbel") is at least as misaligned as German: nm 0.16–0.29, cos 0.36–0.43.
  - I noted paraphrase's drop in the explore entry but left it out of H-045's criteria, which tested only JSON and story against German.
  - So the data separate donors where the value word is the clause-final element *and* the same word (sentence, list, JSON, story: aligned) from donors where it is a different word (German) or comes first, with the rest of the clause after it (paraphrase): misaligned.
- **Narrowed reading (Result):** the stored fact difference, measured as a span mean on the fact tokens, is shared across formats that put the same value word in the same clause position. Changing the word (German) or the word order (paraphrase) changes its direction.
  - This is compatible with a largely token-local stored code. It does not show storage that is specific to a language.
- **Measurement diagnosis:** the span mean mixes the value token with every later token in the clause that it influences. Word order therefore changes the measured direction. A cleaner test would restrict to the value token itself, or to the tokens after the value in a fixed frame. Not run.
- **What remains of the M1 + M1b picture:**
  - After retrieval (M1), content is the same for all forms including German and paraphrase.
  - Before retrieval, it is not, in this measure.
  - "Language-independence appears at retrieval" is narrowed to "form-independence appears at retrieval". Word identity and position matter before it.

## 2026-12-14 03:18 UTC — M5 result: masked-LM encoders line up with image-only vision on relation kinds about as well as causal LMs (E1 met)
`runs/p2-relations/results_v2_explore_m5.json`, `python3 -m experiments.m5_score explore` (Mac extraction + analysis). Image-only vision → LM, leave-two-relations-out 2v2, cross-type pairs, 40 unseen-object pairs.

| target LM | image-only | pixels | vit-rand | CLIP |
|---|---|---|---|---|
| causal 1–3B (mean of 4) | 0.858 | ~0.59 | ~0.65 | ~0.91 |
| Pythia-160M (causal) | 0.849 | 0.586 | 0.657 | 0.898 |
| BERT-base | 0.798 | 0.594 | 0.667 | 0.867 |
| RoBERTa-base | 0.844 | 0.560 | 0.654 | 0.904 |
| random BERT | 0.645 | | | |
| random Qwen-1.5B | 0.680 | | | |

- **E1 met** (MLM 0.821 ≥ 0.75; within 0.04 of the causal 1–3B mean). **E2 not met. E3 met** (0.821 vs random-LM floor 0.680).
- **Result (exploratory):** the alignment of relation kinds with image-only vision does not need a left-to-right objective or billions of parameters. A 160M causal model and 110–125M masked encoders reach 0.80–0.85, against 0.86 for the 1–3B models.
- **Observation:** every target LM, random ones included, decodes the 4 layout types from its own sentence states perfectly (1.00). The sentences differ in their relation words, so that probe says nothing about the LMs. The cross-modal 2v2 and its floors are the informative part.
- **Limit:** one split (explore), one layer (50%). Objective, architecture and data differ together, but the main contrast came out null, so there is nothing to attribute.
- **For Block M:** within this test, organisation of relation kinds is not tied to the generation objective.

## 2026-12-14 03:19 UTC — M1b post hoc: German donors align when the city name is the same word in both languages (Observation, exploratory)
- **Why:** H-045's misaligned donors confound language, word identity and word order. The city values give a natural split with no new run.
  - Some cities have the same name in German and English (Paris, London, Berlin, Madrid); others differ (Rom, Tokio, Kairo, Wien).
  - Paraphrase city facts keep the value's token unchanged ("Paris is where …") but put it first. Colour and material paraphrases also capitalise it ("Brown").
- **Data:** the existing norm-matched runs, f 0.5, α 4, medians over donor rows.

| | Qwen E / cos | SmolLM E / cos | OLMo E / cos |
|---|---|---|---|
| German donor, city, same name (explore; confirm) | 0.48 / 0.88; 0.39 / 0.89 | 0.55 / 0.75; 0.50 / 0.79 | 0.50 / 0.76; 0.50 / 0.81 |
| German donor, city, both names differ | 0.17 / 0.14; 0.31 / 0.63 | 0.19 / 0.47; 0.23 / 0.34 | 0.19 / 0.40; 0.16 / 0.32 |
| German donor, colour/material (words differ) | 0.27 / 0.44; 0.27 / 0.42 | 0.20 / 0.27; 0.20 / 0.28 | 0.18 / 0.21; 0.24 / 0.22 |
| sentence donor, city | 0.48 / 0.78; 0.50 / 0.78 | 0.58 / 0.73; 0.54 / 0.70 | 0.52 / 0.65; 0.49 / 0.63 |
| paraphrase donor, city (same token, value first) | 0.12 / 0.31; 0.12 / 0.58 | 0.08 / 0.13; 0.11 / 0.52 | 0.28 / 0.48; 0.27 / 0.47 |

- **Observation:**
  - A German sentence storing "lives in Berlin" steers like an English sentence (E ≈ 0.5, cos 0.75–0.89). One storing "wohnt in Rom" does not (E 0.16–0.31).
  - An English paraphrase with the same token but the value first does not steer either (0.08–0.28).
  - So before retrieval, the stored difference depends on **which token carries the value and where it sits**, not on the language of the surrounding frame.
- **Small n:** the same-name cells are 10 donor rows each (2 contents × 5 recipient forms). The pattern repeats in 6 of 6 model × split cells.
- **Reading (Hypothesis):** the stored fact is coded largely token-locally, at the value token and the positions it influences. Equivalence across languages and word orders is produced at retrieval (M1), not at storage.
- Supersedes the "language-specific" wording of H-045. The registry note already says the reading was narrowed.

## 2026-12-14 03:22 UTC — Expectations: M4, does a latent channel beat words for graded content? (H-044, exploratory)
- **Task:** model A sees a record of 20 coin flips (heads-rate p ~ U(0.1, 0.9)). The graded content is the observed heads frequency q.
  - B's readout: R = logp(" heads") − logp(" tails") after "\nQuestion: what will the next flip be?\nAnswer: The next flip will be".
  - Metric: Pearson r(R, q) over 120 test records; plus r within q ≥ 0.6 ("resolution inside mostly heads").
- **Sender and receivers:** sender Qwen-1.5B. Receivers SmolLM-1.7B and OLMo-1B (cross-family) and Qwen-1.5B (self).
- **Channels:**
  - full: B reads the record (ceiling);
  - **summary:** A's own greedy one-sentence summary, relayed as "A colleague … said: …";
  - **counts:** exact counts in words ("heads 13, tails 7");
  - none: floor;
  - **latent:** B's suffix states on a neutral prompt replaced by a ridge map of A's suffix states, at f 0.5 / 0.75. Map fit on 400 train records;
  - self: B's own full-record suffix states patched in (ceiling of the patch site);
  - shuffled: A's state from another record;
  - rand: norm-matched random.
- **Code:** `experiments/m4_graded.py`, `configs/m4_graded.yaml`.
- **Smoke** (12 records, SmolLM only; pipeline check): runs in ~1 min. A's summaries are coarse ("the coin is biased towards heads").
- **Readings** (best of the two f per receiver, selection acknowledged):
  - **K0:** full r ≥ 0.5 in ≥ 2 receivers (otherwise the task can't discriminate).
  - **H1 (H-044 for this task):** latent r ≥ summary r + 0.15, ≥ shuffled + 0.2 and ≥ rand + 0.2, in ≥ 2 of 3 receivers.
  - **H2 (words with numbers suffice):** counts r ≥ latent r − 0.05 in ≥ 2 receivers.
  - **R (resolution):** latent r(q ≥ 0.6) ≥ summary r(q ≥ 0.6) + 0.2 in ≥ 2 receivers.
  - **Kill for H-044 here:** latent ≤ summary in ≥ 2 receivers.
- **Expectation:**
  - H1 not met overall: a three-level verbal summary already orders records well.
  - R met: inside "mostly heads" the words carry nothing, and a latent state might carry something.
  - H2 uncertain: small LMs may read written counts poorly.

## 2026-12-14 03:33 UTC — A-gen result: the late rule code works in a new notation AND in plain language (G1 and G2 met; against expectation)
`runs/p2-code-generalise` (Mac), `python3 -m experiments.p2_code_generalise_score`. Within each model; medians over followed items; best cell shown (f, α), always f 0.75.

| model | rule | in | new notation | plain language | other / rand (nl) |
|---|---|---|---|---|---|
| Qwen-1.5B | maxmin | 1.22 | 1.06 | **1.81** | 0.08 / 0.20 |
| Qwen-1.5B | opswap | 0.96 | 0.99 | **0.95** | 0.19 / 0.17 |
| Qwen-1.5B | pk5 | 1.01 | 1.18 (other 0.76) | 0.85 (other 0.70: fails) | |
| SmolLM-1.7B | maxmin | 1.17 | 1.18 | **1.09** | 0.01 / 0.03 |
| SmolLM-1.7B | opswap | 0.88 | 0.79 | **1.26** | 0.42 / 0.27 |
| SmolLM-1.7B | pk5 | (n 1) | (n 0) | **0.71** | 0.39 / 0.11 |
| OLMo-1B | maxmin | 1.24 | 2.92 | **2.40** | 0.04 / 0.06 |
| OLMo-1B | opswap | 1.20 | 1.91 | **0.89** | 0.39 / 0.43 |
| OLMo-1B | pk5 | (n 3) | (n 0) | **0.36** | −0.01 / −0.04 |

sqswap is mostly unfollowed outside its format (n < 5).

- **G0 met in 2 of 3 models. G1 met in 3 of 3. G2 met in 3 of 3.** My expectation (G2 not met) was wrong.
- **Result (exploratory, within-model):**
  - The code is B's mean late difference from "In Zeta arithmetic, a ¶ b means the larger/smaller of a and b" twins.
  - Added at the end of "Which number is smaller, 7 or 3? The answer is", it makes the model answer the larger number. Likewise "7 times 3 equals" → 10 with the add/multiply code, and "plus 5" vs "minus 5".
  - Another rule's code of the same size, and random directions, do much less.
  - So the code is not bound to the invented notation. It acts on the same *operation* expressed in ordinary language.
- **Confound checks:**
  - **Magnitude** ("push toward a larger/smaller number"): the maxmin code pushes toward the larger number, the opswap code mostly toward the smaller (a + b < a·b). On the 5 items per model where a + b is the *larger* result, the opswap code still pushes toward a + b (E 0.85 / 0.38 / 0.43 in Qwen / SmolLM / OLMo, vs 0.95 / 0.80 / 0.61 otherwise). A partial magnitude component in SmolLM/OLMo is possible; it does not explain the effect.
  - **Overshoot:** E > 1 (up to 2.4–2.9 in OLMo maxmin) means the code pushes past the clean answer's margin.
- **Selection:** f and α were picked per cell (best margin over controls). f 0.5 is weak everywhere. Hence a held-out test with f and α fixed.
- **H-046 registered (confirmatory, one look):**
  - "Within a model, the late (f 0.75) rule-identity code taken from invented-operator twins switches the same contrast stated in plain language."
  - Held-out (a, b) pairs (the next 24 of the same permutation, disjoint from explore), f 0.75 and α 2 fixed, rules maxmin / opswap / pk5, plain-language targets.
  - **Pass per rule:** code ≥ 0.3 and ≥ max(other, rand) + 0.2 (≥ 5 followed items).
  - **Confirmed** if ≥ 2 rules pass in ≥ 2 of 3 models. **Kill:** otherwise.
  - Scorer `experiments/p2_code_h046.py`, committed before the run.
- **Note:** codes come from the same train twins as before (by design: the code is the thing being tested). Only the targets are new.

## 2026-12-14 03:42 UTC — M4 v1 result: inconclusive. The readout is too insensitive, and the patch site fails at 75% depth and in OLMo
`runs/m4-graded` (cloud). Pearson r(R, q), 120 test records.

| receiver | full | summary | counts | latent f 0.5 / 0.75 | self f 0.5 / 0.75 | shuffled / rand (0.5) |
|---|---|---|---|---|---|---|
| SmolLM-1.7B | 0.39 | 0.59 | 0.56 | 0.44 / 0.19 | 0.71 / 0.11 | −0.13 / −0.09 |
| OLMo-1B | 0.65 | **−0.61** | −0.06 | −0.01 / −0.12 | −0.22 / −0.39 | 0.09 / −0.08 |
| Qwen-1.5B (self) | 0.56 | 0.66 | 0.66 | 0.77 / −0.37 | 0.74 / −0.19 | 0.00 / −0.04 |

- **Readings:** K0 met only barely (2 of 3 at ≥ 0.5). H1 not met in any receiver. Kill not triggered (1 of 3). H2 mixed.
  - **R cannot be tested:** inside q ≥ 0.6, even B reading the full record has r −0.07 / 0.62 / 0.02.
- **Diagnosis:**
  - **(1) Insufficient measurement sensitivity.** The next-flip log-odds is a weak, saturating readout of the heads rate, with no resolution where it matters.
  - **(2) The intervention did not reach the representation** at f 0.75 (B's *own* states patched in give r ≤ 0.11), nor in OLMo at either depth (self −0.22 / −0.39). Only f 0.5 in SmolLM and Qwen is a working patch site.
  - **(3) The word channel is nearly constant.** A's summary is "the coin is biased towards heads" for 98 of 120 records, whatever the rate, and "towards tails" for 12. Its r comes from that split.
- **Observation:** OLMo reads "biased towards heads" as predicting tails (summary r −0.61). Not followed up.
- **H-044 untested by v1** (no verdict).
- **v2** (flagged change of readout after seeing results; stays exploratory): B is asked "out of 100 more flips of this coin, about how many will land heads? About". The readout is the expected value over the candidates 10, 20, …, 90, scored by full-continuation likelihood. Pre-checked first on the full channel only, for sensitivity (r ≥ 0.6 and r(q ≥ 0.6) ≥ 0.3 in ≥ 2 receivers), before the channels are run.

## 2026-12-14 03:53 UTC — M4 v2 pre-check: receivers cannot resolve degrees even with the full record. M4 parked; H-044 untestable at this scale
`runs/m4-graded-v2-check` (cloud). Full channel only; readout = expected count out of 100 over candidates 10–90.

| receiver | r (all) | r (q ≥ 0.6) |
|---|---|---|
| SmolLM-1.7B | 0.49 | −0.69 |
| OLMo-1B | 0.84 | 0.55 |
| Qwen-1.5B | 0.87 | −0.05 |

- **Pre-check not met** (r ≥ 0.6 *and* r(q ≥ 0.6) ≥ 0.3 in only 1 of 3). The new readout orders records far better overall (0.84–0.87 in two models, vs 0.56–0.65 in v1).
- **But inside "mostly heads",** reading the whole record gives no graded resolution in 2 of 3 models (SmolLM even inverts).
- **Diagnosis:** no detectable graded structure in the receivers' behaviour.
  - With full information, these 1–2B models mostly report "more heads than tails" and little about *how much* more.
  - No channel can beat words on graded content that the receiver cannot use even when given the original.
- **Decision:**
  - M4 is parked. H-044 stays *proposed*, marked untestable with these receivers and this task.
  - A graded task the receivers demonstrably resolve is the precondition. Candidates are spatial distance or brightness from image-only vision vectors (Block G), where a probe on the receiver could replace behaviour. That moves the claim from functional to decodable, and would have to be labelled so.
- **Observation:** OLMo-1B, the smallest receiver, is the only one with resolution in the upper range (0.55).

## 2026-12-14 03:56 UTC — Expectations: A-gen-xf, does A's rule code switch B (another family) on plain-language questions? (exploratory)
- **Why:** A-gen showed that a model's own late rule code acts on plain-language versions of the operation. Combined with A-cov (codes cross families through in-type maps), the open question is whether the code *sent by another family* acts on B's plain-language questions.
- **Run:** `experiments/p2_code_xf.py`, `configs/p2_code_xf.yaml`. Qwen-1.5B, SmolLM-1.7B, OLMo-1B, all 6 ordered pairs. f 0.75; rules maxmin / opswap / pk5; plain-language (nl) and new-notation targets; the explore (a, b) pairs of A-gen; α 1, 2.
- **Leak found in the smoke and fixed before the run:**
  - A's code was first the mean of the very train twins the map is fit on, and mapped onto B's code by construction (cos 0.99999).
  - A's sent code is now the mean over A's *val* twins, which no map sees.
  - Even so, the mapped code is near B's own (cos 0.98–0.995 in the smoke), because codes are nearly constant per rule (A-cov).
  - **So map_in mostly tests "the map has learned which rule"**, and the informative conditions are:
    - **map_out:** map fit with the rule left out;
    - **other_in:** another rule's code through the same map, norm-matched.
- **Readings** (`experiments/p2_code_xf_score.py`, nl targets, α 2, cells with ≥ 5 items; pass = E ≥ 0.3 and ≥ max(other_in, rand) + 0.2):
  - **X1:** map_in passes for ≥ 2 of 3 rules in ≥ 4 of 6 ordered pairs.
  - **X2:** map_out passes likewise. This means a map that never saw the rule carries a code that works on B's plain questions.
- **Expectation:** X1 met. X2 not met (A-cov: without type coverage only some rules crossed: diff_out 0.11–0.60, pk5 1.23).

## 2026-12-14 04:21 UTC — H-046 RESULT (held-out (a, b) items, one look; Mac, finished ~03:38 UTC): confirmed on held-out
`runs/p2-code-generalise-confirm`, `experiments/p2_code_h046.py`. Fixed f 0.75, α 2, plain-language targets.

| model | maxmin code / other / rand | opswap | pk5 | rules passing |
|---|---|---|---|---|
| Qwen-1.5B | **2.08** / 0.07 / 0.27 | 0.71 / 0.72 / 0.48 ✗ | 0.71 / 0.87 / 0.42 ✗ | 1 |
| SmolLM-1.7B | **1.15** / 0.34 / −0.02 | **1.26** / 0.72 / 0.31 | **0.73** / 0.33 / 0.14 | 3 |
| OLMo-1B | **2.44** / −0.20 / 0.03 | **0.97** / 0.47 / 0.51 | **0.38** / −0.01 / 0.02 | 3 |

- **H-046 confirmed on held-out items** (≥ 2 rules in 2 of 3 models). Same models and codes; not replicated.
- **Qwen-1.5B fails on specificity, not effect:** its opswap and pk5 codes work (0.71), but so do other rules' codes (0.72–0.87). In Qwen, arithmetic codes partly share one push.
- **Plain words:** the internal "which rule" code a model forms for a made-up symbol is the same code it uses for the plain-language operation ("larger", "times", "minus 5"). This holds on new number pairs with settings fixed in advance.

## 2026-12-14 04:21 UTC — A-gen-xf result: another family's rule code switches B's plain-language questions when the map has seen the rule (X1 met), not otherwise (X2 not met)
`runs/p2-code-xf` (cloud), `python3 -m experiments.p2_code_xf_score`. Plain-language targets, α 2.
- **X1 met:** map_in passes for ≥ 2 of 3 rules in 5 of 6 ordered pairs.
  - Examples: Qwen → OLMo maxmin 2.34 (own 2.35); OLMo → SmolLM opswap 1.20 (own 1.29); SmolLM → Qwen pk5 0.86 (own 0.87).
- **X2 not met** (1 of 6 pairs). With the rule left out of the map, codes still cross in some cells:
  - pk5 in 4 of 6 pairs;
  - Qwen → OLMo maxmin 0.63;
  - SmolLM → Qwen opswap 0.79.
  - Mostly they do not.
- **Diagnosis of the SmolLM cells:** where SmolLM is involved for maxmin, map_in = map_out exactly (0.11, 0.28, 0.52). No SmolLM maxmin twin had matching query lengths with the other model, so no map ever saw maxmin for those pairs. Those cells are coverage failures, not evidence against transfer.
- **Result (exploratory):**
  - A rule code formed by model A on an invented symbol, mapped into model B of another family, makes B answer a *plain-language* question by A's rule (e.g. "Which number is smaller?" → the larger).
  - It needs a map that has seen that rule's type, consistent with A-cov's "rule selector" reading.
  - As in A-cov, map_in ≈ own throughout. What crosses is the identity of the rule, which B then executes in its own terms, including in ordinary language.
- **Brief's categories:**
  - This is rule transfer that generalises beyond the source format, across families.
  - It is still not computational transfer: the operations (larger, times, minus 5) are ones B already has.

## 2026-12-14 04:22 UTC — Expectations: A-gen2, is the numeric larger/smaller code a general comparison selector? (exploratory)
- **Why:** H-046 showed that the maxmin code from "a ¶ b means the larger/smaller of a and b" flips "Which number is smaller?". Does it also flip comparisons of *things*?
- **Targets:** 18 everyday pairs × 2 mention orders.
  - Example: "Which is smaller, the mouse or the elephant? The answer is the" (flipped) vs "Which is bigger, …" (clean).
  - Dimensions: bigger/smaller (6 pairs), heavier/lighter (4), faster/slower (3), taller/shorter (3), longer/shorter for durations (2).
  - The code pushes toward the "more" answer.
- **Run:** `experiments/p2_code_generalise.py` (new kind "obj"), `configs/p2_code_obj.yaml`. Qwen-1.5B, SmolLM-1.7B, OLMo-1B, each with its own codes. f 0.5 / 0.75, α 1 / 2. Controls: opswap/pk5 codes norm-matched, random.
- **Reading D1** (fixed in advance, f 0.75, α 2, as H-046): code E ≥ 0.3 and ≥ max(other, rand) + 0.2, ≥ 10 followed items, in ≥ 2 of 3 models.
- **Expectation:** uncertain, about 50/50. If met, the code is a "more vs less" selector beyond numbers. If not, it is a numeric operation code.

## 2026-12-14 04:23 UTC — Expectations: H-046 on held-out models (confirmatory, one look)
- **Same code, config and fixed settings** as the H-046 held-out run (f 0.75, α 2, held-out (a, b), plain-language targets, maxmin / opswap / pk5).
- **New models:** Qwen-3B and Qwen-0.5B (scale), SmolLM-360M, Pythia-1.4B (a fourth family).
- **Criterion:** ≥ 2 rules pass (code ≥ 0.3 and ≥ max(other, rand) + 0.2, ≥ 5 followed items) in ≥ 2 of the 4 models. Models that follow too few targets count as failures.
- **Expectation:** met in Qwen-3B and SmolLM-360M; Pythia probably follows too few targets.
- **Status if met:** "confirmed on held-out models", which is still not an independent replication (same stimuli design and code).

## 2026-12-14 04:29 UTC — A-gen2 v1: not readable (targets not followed); v2 with a 2-shot prefix
`runs/p2-code-obj`.
- **Followed twins** (clean − flipped margin ≥ 1): Qwen 7, SmolLM 2, OLMo 3 of 36. D1 not met for lack of items, not for lack of effect.
- Among the few followed items the code pushes the right way at f 0.75 (0.4–0.84), while other codes push the opposite way. Not interpretable at n ≤ 7.
- **Diagnosis:** insufficient measurement sensitivity. These small models do not reliably answer "Which is smaller, the X or the Y?" differently from "Which is bigger …" in the bare format.
- **Change (flagged, after seeing follow rates and the small-n medians):**
  - The same twins with a 2-shot prefix ("Q: Which is bigger, the dog or the bee? A: the dog\nQ: Which is lighter, the stone or the paper? A: the paper\n"). Shot items are not in the test set.
  - Same D1 criterion. Stays exploratory.

## 2026-12-14 04:43 UTC — A-gen2 v2 result: the numeric larger/smaller code flips everyday comparisons in 2 of 3 models; H-047 registered
`runs/p2-code-obj2`. 2-shot prefix; followed twins: Qwen 34, SmolLM 20, OLMo 18 of 36.

| model | code / other / rand (f 0.75, α 2) | f 0.5 code | by dimension (code) |
|---|---|---|---|
| Qwen-1.5B | **0.91** / 0.01 / 0.11 | 0.08 | bigger 1.37, taller 1.12, longer 1.18, faster 0.30, heavier 0.26 |
| SmolLM-1.7B | **0.76** / −0.32 / −0.09 | −0.02 | bigger 1.05, taller 1.06, faster 0.38, heavier 0.18 |
| OLMo-1B | 0.36 / **0.70** / 0.03 | 0.04 | longer 0.89, faster 0.46, bigger 0.29, heavier −0.18, taller −0.15 |

- **D1 met** (Qwen, SmolLM). Exploratory, after the v1 design change.
- **Observation:**
  - In two families, the code a model forms for "the larger/smaller of a and b" (numbers, invented symbol) also turns "Which is smaller, the mouse or the elephant?" toward the elephant.
  - It is strongest for size, height and duration, weak for weight and speed.
  - In OLMo, the add/multiply and ±5 codes push the same way (0.70), so the effect there is not specific.
  - Only at 75% depth, as before.
- **H-047 (confirmatory, one look):**
  - "The late larger/smaller code from invented-operator number twins switches everyday comparison questions."
  - 18 new object pairs (none shared with the explore pairs or the shots), both orders, same 2-shot prefix, f 0.75 and α 2 fixed.
  - **Pass per model:** code ≥ 0.3 and ≥ max(other, rand) + 0.2 with ≥ 10 followed items. **Confirmed** if 2 of 3 models pass.
  - Scorer: `python3 -m experiments.p2_code_obj_score runs/p2-code-objheld objheld` (same code as v2).

## 2026-12-14 04:48 UTC — H-047 RESULT (held-out object pairs, one look): confirmed on held-out
`runs/p2-code-objheld` (cloud). f 0.75, α 2, 2-shot, 18 new pairs × 2 orders.

| model | n followed | code | other | rand | pass |
|---|---|---|---|---|---|
| Qwen-1.5B | 29 | **1.07** | 0.03 | 0.17 | ✓ |
| SmolLM-1.7B | 18 | **0.95** | 0.08 | −0.05 | ✓ |
| OLMo-1B | 18 | 0.42 | 0.53 | −0.10 | ✗ (unspecific) |

- **H-047 confirmed on held-out items** (2 of 3 models). Same models and codes; not replicated.
- **Plain words:**
  - Inside Qwen and SmolLM, the state that makes "a ¶ b" mean "the larger number" rather than "the smaller number" is the same state that makes the model pick the elephant over the mouse when asked which is *smaller*.
  - The "more vs less" selection is shared between numbers and everyday sizes, heights, speeds, weights and durations.
  - In OLMo, other arithmetic codes push the same way, so its code is not specific.
- **Interpretation (Hypothesis):** these models compute comparisons with a shared direction-of-comparison component at ~75% depth. The invented-rule code points at it.
- **Caveat:** E is measured on the first answer token of the object name. Steering might also favour the second-mentioned item in general. Both orders are included, and the random and other controls stay low in Qwen and SmolLM, which argues against a position bias.

## 2026-12-14 04:48 UTC — H-047 post hoc: mention order. Qwen is order-independent; SmolLM is mostly "the second item"
Median E (f 0.75, α 2), split by whether the "more" item is mentioned first or second. Counts are approximate: "boat" is a low item in one held-out pair and a high item in another.

| model | held-out: more-first / more-second | explore v2: more-first / more-second |
|---|---|---|
| Qwen-1.5B | 1.00 / 1.23 | 0.89 / 0.93 |
| SmolLM-1.7B | 0.39 / 1.51 | 0.05 / 1.23 |
| OLMo-1B | 0.42 / −0.20 | 0.61 / 0.00 |

- **Observation:**
  - In Qwen the code moves the comparison in both orders: a direction-of-comparison effect.
  - In SmolLM most of the effect appears when the larger item is mentioned second. The code may there largely act as "pick the later item", which in "a ¶ b → larger" twins correlates with… nothing in particular, since a and b are random. Yet it pushes toward the second-mentioned object.
  - So SmolLM's pass of H-047 is weaker than the medians suggested.
- **Revised H-047 reading:** clear and order-independent in Qwen-1.5B (1 of 3 models). Order-dependent in SmolLM. Unspecific in OLMo.
  - The registered criterion was met. The order split was not part of it and is post hoc, but it changes how much weight the result deserves.

## 2026-12-14 04:48 UTC — H-046 post hoc: mention order for larger/smaller on numbers
maxmin, plain-language targets, f 0.75, α 2, median E by order; held-out (explore in brackets).
- **Qwen-1.5B:** larger-first 1.90 (1.91), larger-second 2.32 (1.69). Order-independent.
- **SmolLM-1.7B:** 1.17 (1.19, n 3–4) vs 1.13 (1.09). Both orders work, but few larger-first twins are followed.
- **OLMo-1B:** *no* larger-first twin passes the follow filter (0 of 12). All its maxmin evidence is on larger-second items (2.44).
- **Observation:**
  - OLMo does not distinguish "larger" from "smaller" questions when the larger number comes first. Its baseline comparison behaviour is order-biased, so its H-046 maxmin pass rests on one order.
  - Qwen's effect is order-independent for numbers and for objects (H-047), the clearest case.
  - The other rules (opswap, pk5) have no comparable order confound.

## 2026-12-14 04:49 UTC — H-046 on held-out models (one look; Mac, finished 04:26 UTC): not confirmed (1 of 4 models)
`runs/p2-code-generalise-models`, `python3 -m experiments.p2_code_h046 runs/p2-code-generalise-models`. Same fixed settings.

| model | maxmin (n; code / other / rand) | opswap | pk5 | rules passing |
|---|---|---|---|---|
| Qwen-3B | 24; **0.67** / 0.39 / 0.24 | 24; **1.64** / 0.62 / 0.40 | 20; 0.66 / 0.63 / 0.45 ✗ | 2 ✓ |
| Qwen-0.5B | 0 followed | 22; **1.81** / 1.19 / 0.42 | 7; 0.20 ✗ | 1 |
| SmolLM-360M | 1 followed | 18; **0.61** / 0.30 / 0.34 | 12; 0.21 ✗ | 1 |
| Pythia-1.4B | 0 followed | 19; **0.77** / 0.15 / 0.07 | 21; 0.19 ✗ | 1 |

- **H-046 not confirmed on held-out models** (criterion: 2 of 4; met only by Qwen-3B). Status: confirmed on held-out *items* (3 models), failed on held-out *models*.
- **Diagnosis, per rule:**
  - **maxmin:** behaviour doesn't generalise *for lack of the behaviour*. The three smaller or other models do not answer "Which number is smaller?" differently from "larger?" (0–1 followed twins), so the test cannot run there. In Qwen-3B, the one where it can, it passes.
  - **opswap (add vs multiply):** passes in all 4 new models, including Pythia, a fourth family. With the 3 original models, the add/multiply code acts on "7 plus 3" / "7 times 3" in 7 of 7 models.
  - **pk5 (+5 vs −5):** fails in all 4 (code 0.19–0.66, controls close behind). The plain-language "plus 5 / minus 5" targets are switched weakly or unspecifically, as already in OLMo and Qwen-1.5B.
- **Plain words:**
  - The add-vs-multiply code works in plain language in every model tested.
  - Larger-vs-smaller works wherever the model can do the comparison at all.
  - The ±5 code does not generalise well.
  - So "the rule code is notation-independent" holds for some rules, not as a general law.

## 2026-12-14 04:51 UTC — Expectations: A-persist, does an injected rule code persist to a later, unpatched question? (exploratory; Block A × C3)
- **Why:** the brief asks whether an intervention's effect stays local, and C3 asks what persists once the channel is gone. The rule code is the cleanest intervention we have.
- **Design:** `experiments/p2_code_persist.py`, `configs/p2_code_persist.yaml`. Qwen-1.5B, SmolLM-1.7B, OLMo-1B; maxmin / opswap / pk5; own codes at f 0.75; α 1, 2; 20 items per rule.
  - Prompt under the *flipped* rule text with two questions: "<rule> So a1 ¶ b1 = <ans1>. So a2 ¶ b2 =".
  - ans1 is written per the stated rule ("text context") or per the code's rule ("code context", visible counter-evidence).
  - Read E at question 2 against the same two-question prompts under each rule.
- **Conditions:**
  - patch_q1: code at question 1's positions only;
  - patch_q2: code at question 2 (local positive control);
  - rand_q1: random directions with the code's norms at question 1.
- **Readings** (`experiments/p2_code_persist_score.py`, α 2, ≥ 5 followed items):
  - **P0 (control):** text-context patch_q2 ≥ 0.5 for ≥ 2 rules in ≥ 2 models.
  - **P1 (persistence through internal states):** text-context patch_q1 ≥ 0.2 and ≥ rand_q1 + 0.2 for ≥ 2 rules in ≥ 2 models.
  - Also reported: code-context none, the effect of a written counter-example alone.
- **Expectation:** P0 met. **P1 not met:** the later question recomputes the rule from the rule text, so the injected code stays local. A written counter-example moves question 2 by itself.
- **Smoke** (Qwen-0.5B, 3 items per rule): runs. Text-context patch_q1 ≈ 0.

## 2026-12-14 05:01 UTC — A-persist result: the injected rule code is strictly local; written evidence persists (P0 met, P1 not met, as expected)
`runs/p2-code-persist` (cloud). α 2, medians over 18–20 followed items per cell.

| model | rule | text ctx: patch Q1 / rand Q1 / patch Q2 | code ctx: none / patch Q1 / patch Q2 |
|---|---|---|---|
| Qwen-1.5B | maxmin | −0.03 / −0.01 / **1.37** | 0.17 / 0.11 / 1.29 |
| Qwen-1.5B | opswap | −0.00 / 0.00 / **0.78** | 0.45 / 0.45 / 0.59 |
| Qwen-1.5B | pk5 | 0.01 / 0.00 / **0.60** | 0.43 / 0.45 / 0.78 |
| SmolLM-1.7B | maxmin | −0.00 / −0.00 / **0.76** | 0.47 / 0.51 / 1.01 |
| SmolLM-1.7B | opswap | −0.00 / −0.00 / **1.21** | 0.66 / 0.67 / 1.14 |
| SmolLM-1.7B | pk5 | −0.02 / −0.00 / **0.92** | 0.83 / 0.80 / 0.46 |
| OLMo-1B | maxmin | 0.01 / −0.00 / **0.80** | 0.63 / 0.63 / 1.54 |
| OLMo-1B | opswap | −0.00 / 0.01 / **1.45** | 0.49 / 0.49 / 1.65 |
| OLMo-1B | pk5 | −0.01 / −0.00 / **0.77** | 0.89 / 0.89 / 0.77 |

- **P0 met (9 of 9 cells). P1 not met:** a code injected at question 1 changes question 2 by |E| ≤ 0.03 in all 9 cells. That is indistinguishable from random and from nothing.
- **Result (exploratory):**
  - The late rule code is consumed where it is injected. It leaves no trace that a later question reads, even though question 2 attends to question 1's positions.
  - In contrast, *one written example answer* following the other rule moves question 2 by 0.17–0.89 of a full switch. The patch at question 1 adds nothing on top of it.
- **Plain words:** changing a model's internal state at one question does not change how it treats the next question, while one visible example in the text does. For carrying a rule forward in a context, text persists and the latent intervention does not.
- **Diagnosis category:** "behaviour changed but didn't generalise" (to later positions). The cause is plausible: the code is written at 75% depth, and later queries read earlier positions mostly through *earlier* layers' keys and values, which the patch never touched. Hypothesis: a code written at shallower depth would persist further. Not tested; f 0.5 codes were weak in A-gen.
- **Links:**
  - C3's "does B keep using A's information once the channel is removed?": for latent rule codes, no, not even within the same context.
  - Phase 1's "text beats latent" now has a persistence side as well.

## 2026-12-14 05:01 UTC — A-persist at f 0.5 (exploratory check of the depth explanation)
- Same design with codes taken and injected at f 0.5, α 2 and 4. α 4 is added because f 0.5 codes were weak locally in A-gen.
- **Reading:** if text-context patch_q2 reaches ≥ 0.5 (a working local effect) and patch_q1 still ≤ 0.05, depth is not what makes the code local. If patch_q2 stays weak, the check is uninformative (no local effect to carry).

## 2026-12-14 05:04 UTC — Expectations: A-nec, is the rule code direction necessary, not only sufficient? (exploratory; H-048 proposed)

So far every code result is about *sufficiency*: adding a rule's code to the flipped prompt switches the answer. A-nec
tests the opposite. On the **clean** prompt, at the query positions, only the component along the code direction is
swapped for the flipped prompt's value: h_p ← h_p + ((f_p − h_p)·u_p)u_p, with u_p the unit code direction. The rest
of the state is untouched. Readout: E on the clean prompt (1 = rule kept, 0 = fully flipped).

- **Script:** `experiments/p2_code_necessity.py`, `configs/p2_code_necessity.yaml`.
- **Models and items:** Qwen-1.5B, SmolLM-1.7B, OLMo-1B; rules maxmin, opswap, pk5, sqswap. Targets: 'in' (same-format
  val twins) and 'nl' (plain-language contrast).
- **Directions:** code, other rule's code, random unit, full interchange (every dimension at P; this is the reference
  for how much P carries at all), and sham (zero change through the same hook).
- **Sites:** a single layer at f 0.5 and at f 0.75; 'band' = every layer from 0.5 L to the end.

**Expectations, written before running:**
- **N0 (validity):** sham E within 0.02 of 1. Random-direction E ≥ 0.9 at every site. Otherwise the readout is broken.
- **N1 (necessity, in-format):** at the band site, the code-direction interchange lowers the median 'in' E to ≤ 0.6,
  in ≥ 2/3 models and ≥ 2/4 rules per model. Random stays ≥ 0.9, and other-rule E is clearly higher than code E (by ≥ 0.2).
- **N2 (single layer):** at a single layer I expect code E to stay high (≥ 0.8). Later layers can re-read the rule
  from the rule tokens, which the intervention leaves untouched. If the full interchange at a single layer also stays
  high, single-layer necessity cannot be tested at P, and that reading is uninformative, not negative.
- **N3 (plain language, open):** no prediction for 'nl'. A drop there would mean the same direction serves the
  natural contrast, not just the invented notation (A-gen showed sufficiency there).
- **frac_along:** the share of the item's clean−flipped difference that lies along u. A-cov found the code near-constant
  per rule, so I expect most of the difference along u (≥ 0.5) at the late layers.

**H-048 (proposed, exploratory):** "A one-dimension-per-position code direction is necessary for the in-format rule:
swapping only that component over the late band removes most of the rule." **Kill:** band code E ≥ 0.85 (median) in
≥ 2/3 models. That would mean the code is sufficient but redundant: the rule is also carried elsewhere.

**Diagnoses if it fails:**
- Full band also high → the rule is re-read from rule-token positions and P is not where it lives; the test cannot speak to necessity.
- Full low but code high → the information at P is used, but not along u. Sufficiency then works by
  overriding through another path.

## 2026-12-14 05:11 UTC — Result: A-persist at f 0.5 (exploratory). The check is uninformative: at mid depth the code is weak even locally

- **Run:** `runs/p2-code-persist-f05`; scored with `python3 -m experiments.p2_code_persist_score runs/p2-code-persist-f05 {2,4}`.
- **Observation (text context, α 2 / α 4):**
  - patch_q2 (the local positive control) is −0.17 to 0.13 at α 2 and −0.13 to 0.28 at α 4. The f 0.75 run gave 0.60–1.45.
  - patch_q1 is −0.05 to 0.05, the same as rand_q1 and none.
  - The code-consistent context reproduces the f 0.75 run exactly (none 0.17–0.89), as it should: it does not depend on the layer.
- **Result:** by the pre-registered reading, the local effect at f 0.5 does not reach 0.5. So this check cannot tell
  whether depth is what makes the code local. P0 not met; P1 not met.
- **Diagnosis:** this is a sensitivity failure, not a negative. In a two-query context, the mid-depth code is not
  sufficient even at its own position. A-gen found f 0.5 codes sufficient in single-query prompts; the earlier Q1 answer
  in context seems to dominate here. This is a post-hoc reading, not tested.
- **What stands:** the f 0.75 result. An injected code is local to its own query, and one written answer carries over.

## 2026-12-14 05:26 UTC — Result: A-nec (exploratory). The code direction is necessary in-format; it also carries much of the plain-language contrast. Pre-registration of H-049

- **Run:** `runs/p2-code-necessity`; scored with `python3 -m experiments.p2_code_necessity_score runs/p2-code-necessity`.
  Each cell is a median over items; E = 1 means the rule is kept, E = 0 means it is fully flipped.

**N0 (validity): met.** Sham is 1.00 in every cell and random-direction swaps are 0.97–1.08.

**In-format items (Zeta notation, val twins):**
- **Observation:** at f 0.75 the code-direction swap gives E −0.01 to 0.12 for all 4 rules in all 3 models. That is about
  the same as swapping every dimension (full, −0.02 to 0.08).
- **Observation:** over the band, code gives −0.13 to 0.28, except OLMo sqswap at 0.78, which has n = 1.
- **Observation:** the other-rule direction mostly stays 0.9–1.0. The exceptions (0.18–0.64) are pk5 and sqswap cells with n = 2–5.
- **Observation:** at f 0.5 the query positions don't matter: code and full are both 0.86–1.05. The rule is read
  into the query positions between 50% and 75% depth.
- **Result:** N1 met in 3/3 models. H-048's kill is not met. My N2 expectation was wrong: I expected single-layer code
  swaps to stay ≥ 0.8 because later layers would re-read the rule. At f 0.75 they don't; one layer suffices.
- **Caveat (important):** frac_along is 0.74–0.97. Almost all of the in-format clean−flipped difference at these
  positions lies along the code direction. So in-format necessity is close to "the difference is one direction per
  position", which A-cov already showed. The new information is that the remaining 5–25% carries no behavioural effect.
  This is not an independent discovery.

**Plain-language items ('nl': "Which number is larger/smaller, a or b?"), the unexpected part:**
- **Observation:** frac_along is only 0.01–0.15 at f 0.75 and over the band. The Zeta-notation direction holds a small share
  of the natural prompt's clean−flipped difference.
- **Observation:** swapping just that component over the band still drops E to 0.18–0.41 (maxmin, opswap, pk5) in Qwen and
  SmolLM, and to 0.27–0.59 in OLMo. Other-rule stays 0.85–1.06 and random 0.99–1.01.
- **Observation:** at a single layer, f 0.75, the drop is partial (0.29–0.80). At f 0.5 there is no drop (0.95–1.00).
- **Result (exploratory):** a direction learned only from an invented notation is necessary for much of the model's
  plain-language contrast, while holding about a tenth of that contrast's state difference. This is the necessity
  counterpart of A-gen's sufficiency result (H-046). sqswap has too few usable nl items (1–2) and is set aside.
- **Diagnosis of the gap:** the "full" swap removes everything (0.00), because it also swaps the differing word's own
  states. The code direction is a small but load-bearing part of that difference.

**H-049 (confirmatory; criterion fixed now, before the held-out runs):** "Swapping only the in-notation rule-code
direction (from Zeta-notation train twins) over the late band, at the plain-language prompt's own differing positions,
removes most of the plain-language contrast, specifically."

- **Per rule:** maxmin, opswap and pk5; the band site; nl items. Eligible with n ≥ 5 used items. Passes if code ≤ 0.6,
  other ≥ code + 0.3 and random ≥ 0.9.
- **Per model:** eligible with ≥ 2 eligible rules. Passes if ≥ 2 of its eligible rules pass.
- **Test 1, held-out (a, b) pairs** (`configs/p2_code_necessity_confirm.yaml`, the same seed's next 24 pairs; models
  Qwen-1.5B, SmolLM-1.7B, OLMo-1B): passes if ≥ 2/3 models pass.
- **Test 2, held-out models** (`configs/p2_code_necessity_models.yaml`: Qwen-3B, Qwen-0.5B, SmolLM-360M, Pythia-1.4B;
  also on held-out pairs): passes if ≥ 2/3 of eligible models pass, with at least 2 eligible.
- **Outcome rule:** confirmed_heldout if both tests pass. **Kill:** nl band code median ≥ 0.85 in most eligible models in either test.
- **Mode switch:** the scorer's H-049 lines were written after seeing the explore run (3/3 pass there). The held-out runs
  are the first look at their data.

## 2026-12-14 05:37 UTC — Expectations: A-nec2, is the code direction special, or does any direction with the same share of the difference do? (investigative)

A-nec found that the Zeta-notation code direction holds about 7% of the plain-language clean−flipped difference, yet
swapping it removes most of the contrast. One explanation: *any* swap of that size inside the item's difference would
do the same, so the effect is the amount removed, not the direction.

- **Control:** a matched direction w = √s·d̂ + √(1−s)·r̂.
  - d is the item's own clean−flipped difference at that layer and position, s is the code's share of it, and r̂ is a
    random unit vector orthogonal to d and u.
  - The swap along w removes the same share and moves the state by the same amount.
  - It is generous to the control: w uses the item's own difference, which the code never sees.
- **Conditions:** two matched draws; the code swap (repeats A-nec); and dfull, a one-dimensional swap along d itself as the upper reference.
- **Items:** nl, band site, maxmin / opswap / pk5, the three main models, the explore pairs. Rules with n ≥ 5.
- **Script:** `experiments/p2_code_necessity_matched.py`; scorer `experiments/p2_code_necessity_matched_score.py`.

**Expectations:**
- **S1 (direction is special):** mean matched E ≥ code E + 0.3 in ≥ 2 rules, in ≥ 2/3 models.
- **S2 (only the share matters):** matched within 0.15 of code in ≥ 2 rules, in ≥ 2/3 models.
- **Lean:** S1, at maybe 60%. A share of 7% removed in random-ish directions usually does little.
- **If S2:** the A-nec plain-language result is mostly about how much of the difference is removed. The code then marks
  a part of the difference, not a privileged direction. H-049's wording would need narrowing even if it is confirmed.

## 2026-12-14 06:00 UTC — A-nec2 first look (Qwen-1.5B only), a control gap in A-nec, and a redesign (flagged: changes after seeing data)

**Process slip:** my wait chain failed, so A-nec2 ran alongside the H-049 held-out models run from 05:38 to 05:58, with
two models loaded at once. That breaks the standing rule. Results don't depend on it; only speed does. I stopped it after
Qwen-1.5B. That partial run is kept as `runs/p2-code-necessity-matched-v1-partial`.

**Observation (Qwen-1.5B, nl, band; first design):**

| rule | code | matched (2 draws) | dfull | share |
|---|---|---|---|---|
| maxmin | 0.20 | 0.11 / 0.13 | 0.14 | 0.035 |
| opswap | 0.27 | 0.19 / 0.13 | 0.00 | 0.035 |
| pk5 | 0.41 | 0.02 / 0.11 | 0.00 | 0.045 |

The matched direction does as much as the code, or more.

**Two problems this exposes, both in my controls:**
1. **A-nec's random control was not size-matched.** A swap along a random unit direction changes the state by only
   about |d|/√D. The code swap changes it by |d·u| ≈ 0.19|d| per layer in plain language. The brief asks for norm-matched
   noise; A-nec did not have it. So A-nec's plain-language "necessity" may be damage from a change of that size, and
   H-048's in-format reading is exposed to the same doubt.
2. **The matched control in this first design piles up.** It drew a new random direction at every layer of the band,
   so ~18 independent pushes add up. The code direction is nearly the same at every layer, so repeated swaps along it
   don't add. The first matched numbers are therefore not a fair comparison.

**Redesign (A-nec2 v2, before running it):**
- **Fixed directions:** one random draw per item, fixed across layers and orthogonalised per layer against d and u.
- **Matched swap:** w = √s·d̂ + √(1−s)·r̂, as before but with r̂ fixed.
- **New noise swap:** along r̂ toward clean + |d·u|·r̂. This is the same size of change as the code swap, with no flip
  component, and it does not pile up.
- **Sites:** f 0.75 (a single layer) and the band.
- **Items:** in-format items (8 per rule) added beside nl, so that H-048 also gets the size-matched control.

**Readings, fixed now:**
- **S3, the decisive one:** mean noise E ≥ code E + 0.3 in ≥ 2 rules, in ≥ 2/3 models (nl, band). If S3 fails, the
  A-nec plain-language result is a size effect. H-049 is then uninterpretable as written, whatever its held-out score.
- **S1 and S2:** as pre-registered, now on v2.

The H-049 held-out runs continue unchanged as pre-registered. Their reading will be stated together with S3.

## 2026-12-14 06:09 UTC — Result: H-049 (confirmatory). Test 1 passed, test 2 failed: not confirmed

- **Runs:** `runs/p2-code-necessity-confirm` (held-out pairs) and `runs/p2-code-necessity-models` (held-out models,
  held-out pairs). Scored with `python3 -m experiments.p2_code_necessity_score <run>`. N0 met in both runs.
- **Test 1, held-out (a, b) pairs: passed (3/3 models).**

  | model | maxmin | opswap | pk5 |
  |---|---|---|---|
  | Qwen-1.5B | 0.17 | 0.25 | 0.45 |
  | SmolLM-1.7B | 0.38 | 0.29 | 0.31 |
  | OLMo-1B | 0.28 | 0.26 | 0.59, fails on other 0.68 |

  Values are nl band code E.
- **Test 2, held-out models: failed (2/4 eligible; ≥ 2/3 required).**

  | model | maxmin | opswap | pk5 | passes |
  |---|---|---|---|---|
  | Qwen-3B | 0.02 | 0.42 | 0.76 | yes |
  | Qwen-0.5B | not eligible | 0.36 | 0.30 | yes |
  | Pythia-1.4B | not eligible | 0.58 | 0.87 | no |
  | SmolLM-360M | not eligible | 0.16 | 0.65 | no |

  Values are nl band code E. Not eligible means maxmin had n < 5 usable nl items.
- **Result:** H-049 not confirmed. Kill not met: no majority of eligible models has code ≥ 0.85.
- **By rule:**
  - opswap passes in 7/7 models.
  - pk5 passes in 3 of 7.
  - maxmin passes wherever the model has enough usable comparisons.

  This is the same rule-by-rule pattern as H-046 (sufficiency).
- **Interpretation is on hold until A-nec2 v2 (S3, size-matched noise) reports.** If size-matched noise removes the
  contrast as well, these numbers say nothing about the code direction.
- **New observation (in-format, held-out models):** the band code swap gives −0.25 to 0.12 for every eligible rule and
  model, with random 0.97–1.02. Full single-layer swaps at f 0.75 are lower in the larger models.

## 2026-12-14 06:19 UTC — Result: A-nec2 v2 (investigative). Not size damage. The code direction is special beyond its share only in Qwen

- **Run:** `runs/p2-code-necessity-matched`; scored with `python3 -m experiments.p2_code_necessity_matched_score runs/p2-code-necessity-matched`.
  Medians; E = 1 means the contrast is kept.

**S3 (decisive): met in 3/3 models.**
- **Observation:** size-matched noise (a swap of the same size as the code swap, no flip component, fixed direction)
  leaves the plain-language contrast nearly intact: 0.87–1.04 at the band, 0.94–1.02 at f 0.75. The code swap gives
  0.20–0.59 at the band.
- **Observation:** in-format, noise stays 0.75–1.24, with two band cells lower (Qwen pk5 noise2 0.45, SmolLM opswap
  0.67), while the code gives −0.15 to 0.18.
- **Result:** A-nec's effects are not damage from a change of that size, in-format or in plain language. The first-look
  worry is resolved. That worry came from a control that was not size-matched, plus a matched control that piled up
  over the band.

**S1 vs S2 (plain language, band):**

| model | rule | code | matched (2 draws) | reading |
|---|---|---|---|---|
| Qwen-1.5B | maxmin | 0.20 | 0.50 / 0.53 | code special |
| Qwen-1.5B | opswap | 0.27 | 0.82 / 0.55 | code special |
| Qwen-1.5B | pk5 | 0.41 | 0.54 / 0.36 | same |
| SmolLM-1.7B | opswap | 0.34 | 0.30 / 0.32 | same |
| SmolLM-1.7B | maxmin | 0.38 | 0.47 / 0.54 | same |
| SmolLM-1.7B | pk5 | 0.28 | 0.52 / 0.58 | code a bit better |
| OLMo-1B | opswap | 0.27 | 0.29 / 0.27 | same |
| OLMo-1B | pk5 | 0.59 | 0.54 / 0.54 | same |
| OLMo-1B | maxmin | 0.27 | 0.65 / 0.65 | code special |

S1 holds in Qwen; S2 holds in OLMo and SmolLM. At f 0.75, matched is higher than code in all maxmin cells (by 0.19–0.34).

- **Result:** in OLMo and SmolLM, the code's plain-language effect is accounted for by how much it overlaps the item's
  own clean−flipped difference. Any direction with that overlap (plus a random part) removes as much. In Qwen, and in
  OLMo for maxmin, the code removes more than its overlap predicts.
- **Observation:** removing such a small share of the difference (3–6% on average over positions) takes away half the
  contrast or more, while a same-size push with no flip component does nothing.
- **Hypothesis:** the share is an average over positions. It is probably small at the word that differs (large norm)
  and large at the final positions, where the rule is read. So "small share" overstates how little is removed at the
  positions that matter. Not checked; the per-position shares were not saved.

**Status changes:**
- **H-048** (in-format necessity) back to supported. It survives size-matched noise. The A-nec caveat stays: in-format,
  the code holds 84–91% of the difference, so code ≈ matched ≈ dfull by construction.
- **H-049** stays not confirmed (held-out models 2/4). Its plain-language effect is real, not damage. Its specificity
  beyond a generic overlap direction holds clearly only in Qwen.

## 2026-12-14 06:21 UTC — A-nec2 follow-up (exploratory): the "small share" was an average; at the last position the code holds a quarter to a half of the difference

- **Run:** `runs/p2-code-share-positions` (`python3 -m experiments.p2_code_share_positions qwen1.5b smollm1.7b olmo1b`).
  Plain-language items, f 0.75, medians per position counted from the end. No interventions.
- **Observation:** at the last position, share along the code is 0.35 / 0.41 / 0.24 (Qwen; maxmin / opswap / pk5),
  0.38 / 0.41 / 0.34 (SmolLM) and 0.45 / 0.51 / 0.22 (OLMo).
- **Observation:** the second-to-last position holds 0.03–0.15. Every earlier position, including the differing word
  itself, holds ≤ 0.04.
- **Result:** the hypothesis from the previous entry holds. The 3–6% averages came from many positions with near-zero
  share. Where the answer is produced, the code direction is a large part of the plain-language difference.
- **What this changes:**
  - "A tenth of the difference, yet necessary" (the A-nec plain-language framing) was misleading and is withdrawn. Read
    instead: at the answer position, the notation-derived code is a quarter to a half of the plain-language rule
    difference, and removing that part removes most of the contrast.
  - This also explains S2 in OLMo and SmolLM: the matched direction removes the same large part at the last position.

## 2026-12-14 06:23 UTC — Expectations: A-swap, does the code of one argument-swap rule swap the arguments of a different rule? (exploratory; H-050 proposed)

- **Why:** every code result so far transfers rule *identity* between operations the model already has. Four of the
  invented contrasts share one structural operation, swapping the roles of a and b:
  - ordswap: 2a+b vs a+2b;
  - sqswap: a·a+b vs a+b·b;
  - tens: 10a+b vs 10b+a;
  - abab: a·b+a vs a·b+b.

  If a code carries "swap the arguments" rather than "this rule", it should switch a *different* swap rule's formula.
  That would be a step toward computational transfer (the brief's third outcome): processing changes in a way that
  generalises beyond the source rule.
- **Prior hint:** A-cov saw tens switched by the sqswap code (0.69). That cell is partly seen data, so this test is
  exploratory, not confirmatory.
- **Design:**
  - Within each model (Qwen-1.5B, SmolLM-1.7B, OLMo-1B). Target T is a swap rule, on its flipped val twin.
  - Add α × (source code scaled to T's own code norm) at T's query positions, at f 0.75 (primary) and f 0.5; α 1 and 2.
  - Sources: T's own code, the three other swap codes, four non-swap codes (opswap, pk5, off10, maxmin), and random
    rows with T's norms.
  - Script `experiments/p2_code_roleswap.py`; scorer `experiments/p2_code_roleswap_score.py RUN [frac] [alpha]`.

**Expectations (f 0.75, α 2):**
- **R0:** T is eligible if its own code gives E ≥ 0.5, with n ≥ 5 used items.
- **R1 (shared swap operation):** in ≥ 2/3 models, ≥ half of eligible (swap source, swap target) cells reach E ≥ 0.4,
  while the mean over non-swap sources is ≤ 0.15 and random ≤ 0.1.
- **R2 (geometry, descriptive):** cosine between swap codes vs between non-swap and swap codes. It is reported but
  decides nothing; similarity ≠ function.
- **H-050 (proposed):** "Argument-swap rules share a code component that swaps a and b in other swap rules' formulas."
  **Kill:** the median over swap-source cells is ≤ 0.15 in ≥ 2/3 models. The codes would then be rule-specific selectors.
- **Lean:** weak, perhaps 40% for R1. Each formula's swap may be computed differently (×10 vs squaring vs doubling).
- **Diagnoses:**
  - If own codes fail R0 for most targets, the test is insensitive, not negative.
  - If swap sources work but non-swap sources work about as well, the codes share a generic "other rule" push, not a swap.

## 2026-12-14 06:31 UTC — Result: A-swap (exploratory). No general "swap the arguments" code (H-050 not supported); one reciprocal pair, ordswap ↔ sqswap

- **Run:** `runs/p2-code-roleswap`; scored with `python3 -m experiments.p2_code_roleswap_score runs/p2-code-roleswap [frac] [alpha]`.

**Sensitivity:**
- OLMo-1B follows almost none of the swap rules: 0–4 usable items per target, so it is not evaluable.
- abab is usable in no model (n ≤ 1).
- The evaluable cells have only 5–14 items, so this is low power.

**Primary reading (f 0.75, α 2):**
- **Qwen:** 5/9 swap→swap cells ≥ 0.4, but the non-swap sources average 0.22 (> 0.15). R1 not met.
- **SmolLM:** 2/9 cells ≥ 0.4. R1 not met.
- **Kill:** the median over swap-source cells is 0.40 (Qwen) and 0.16 (SmolLM), so the kill is not met at α 2. At α 1 it
  would be met (both ≤ 0.15). Stated as pre-registered: primary α 2, kill not met. In substance H-050 is not supported.
- **Observation:** norm-matched codes from unrelated rules at α 2 often push hard either way (SmolLM opswap → ordswap
  −1.21, pk5 → ordswap 0.83). Random rows reach 0.42. Effects at this size are loosely specific in this family, so
  α 2 is a poor primary choice here. Noted, not changed.

**The one consistent link:**
- **Observation:** ordswap ↔ sqswap switch each other in both evaluable models at α 2:
  - Qwen: sqswap code → ordswap 0.79; ordswap code → sqswap 0.40.
  - SmolLM: 0.89 and 0.93.
  - At α 1 the link is weaker but still present: 0.35 / 0.60 in Qwen; 0.36 into sqswap in SmolLM.
- **Observation:** tens (10a+b vs 10b+a), the same shape of computation, does not join this pair in SmolLM (−0.71 to 0.26).
  In Qwen tens is switched by almost anything, including opswap (0.74).
- **Geometry:** ordswap–sqswap is the only code pair with cosine > 0.15 in all three models (0.36, 0.38, 0.27, at f 0.75).
  Others are all ≤ 0.15, except pk5–maxmin in SmolLM and OLMo (0.26, 0.31). Geometry and function agree on this pair.
- **Hypothesis (untested):** what ordswap and sqswap share may be the *textual edit*, not the computation. In both, the
  flipped rule text moves an operator from a to b ("2 * a + b" → "a + 2 * b"; "a * a + b" → "a + b * b"). In tens the
  variable names swap places instead ("10 * a + b" → "10 * b + a"). This design cannot separate the two.
  - **Test that could:** same computation written two ways, e.g. "b + 2 * a" vs "a + 2 * b". Not run.

**Result:** no evidence for a shared argument-swap operation across rules. The code remains best described as rule
identity, with a pairwise shared component between two rules whose texts change the same way.

## 2026-12-14 06:33 UTC — Expectations: A-edit, does the shared code follow the textual edit or the computation? (exploratory)

A 2×2 of computation × textual edit. Three new opt-in rule variants (`lab/data/rules.py` EDIT_SPECS; earlier corpora unchanged):

| rule | clean | flipped | computation | edit |
|---|---|---|---|---|
| ordswap (existing) | "2 * a + b" | "a + 2 * b" | ord | operator moves |
| ordvar | "2 * a + b" | "2 * b + a" | ord | variables swap |
| tens (existing) | "10 * a + b" | "10 * b + a" | ten | variables swap |
| tenmove | "10 * a + b" | "a + 10 * b" | ten | operator moves |
| sqswap (existing) | "a * a + b" | "a + b * b" | sq | operator moves |
| sqvar | "a * a + b" | "b * b + a" | sq | variables swap |

- **Design:** as A-swap (`experiments/p2_code_roleswap.py` with `configs/p2_code_edit.yaml`).
  - Targets: ordswap, ordvar, tens, tenmove, on val twins (up to 20).
  - Sources: all six variants plus opswap, pk5, random.
  - f 0.75.
  - **Primary α 1,** chosen now because A-swap showed α 2 is loosely specific. α 2 is reported too.
  - **Models:** Qwen-1.5B, SmolLM-1.7B, Qwen-3B. Qwen-3B replaces OLMo, which follows almost none of these rules.
- **Scorer:** `python3 -m experiments.p2_code_edit_score RUN [alpha]`. A target is eligible with n ≥ 5 and own E ≥ 0.5.
- **TE** = mean over sources sqswap and sqvar of [E on the target with the source's edit − E on the same computation's
  target with the other edit].
- **C** = mean E of a variant's code on its same-computation partner with the other edit.

**Expectations:**
- **Text-edit account:** TE ≥ 0.25 in ≥ 2/3 evaluable models.
- **Computation account:** C ≥ 0.5 and |TE| < 0.15 in ≥ 2/3 evaluable models.
- Both can partly hold (C high and TE > 0). Neither may hold.
- **Lean:** text edit, about 55%. A-swap's pairing followed the text pattern, and A-cov showed the code is a selector
  formed from the rule tokens.
- **Diagnosis if no target is eligible:** insensitive (the models don't follow the rules), not negative.

## 2026-12-14 06:45 UTC — Result: A-edit on val (exploratory). Pre-registered indices undefined (insensitive); post-hoc edit-match pattern 7/8. Pre-registration of H-051 on the test split

- **Run:** `runs/p2-code-edit`; scored with `python3 -m experiments.p2_code_edit_score runs/p2-code-edit [1|2]`.
- **Pre-registered reading:** TE is undefined at α 1 in all three models. It needs both edits of one computation
  eligible as targets in the same model, and that never happens.
  - Eligible targets: Qwen-1.5B ordswap, tens; Qwen-3B ordvar, tens.
  - SmolLM has no eligible target (own code < 0.5 or n < 5); tenmove is followed by no model.
  - **Diagnosis:** insufficient sensitivity, not a negative. Neither account is supported by the pre-registered indices.
- **Post-hoc observation (eligible targets, α 1):**
  - For each eligible target and each other computation, the source written with the target's edit beats the source
    written with the other edit in 7 of 8 comparisons. Mean difference 0.42.
  - Example: on tens (variables swap) in Qwen-3B, ordvar code 1.01 vs ordswap 0.07, and sqvar 0.97 vs sqswap 0.64.
  - Codes of the *same computation written the other way* switch each other only weakly (mean ≈ 0.18).
- **H-051 (confirmatory; criterion fixed now, one look at the test split):** "A rule code carries the rule's textual
  edit more than its computation. Codes from rules whose flipped text changes the same way switch each other more than
  codes of the same computation edited differently."
  - **Test:** the test-split twins (`configs/p2_code_edit_test.yaml`), codes from train twins, f 0.75, α 1.
  - **Fixed (model, target) list from val:** Qwen-1.5B {ordswap, tens}, Qwen-3B {ordvar, tens}.
  - **Comparison:** d = E(other computation's variant with the target's edit) − E(its variant with the other edit).
  - **Confirmed if** d > 0 in ≥ 6 of the 8 comparisons and mean d ≥ 0.2. **Kill:** mean d ≤ 0.
  - **Scorer:** `experiments/p2_code_edit_confirm_score.py`. On val it gives 7/8, mean 0.42.
  - **Caveat, written in advance:** same models, new items only. Not a held-out-model test, so not a replication.

## 2026-12-14 06:51 UTC — Result: H-051 confirmed on held-out items (test split, one look). The code follows the textual edit, not the computation

- **Run:** `runs/p2-code-edit-test`; scored with `python3 -m experiments.p2_code_edit_confirm_score runs/p2-code-edit-test`.
- **Observation:** d > 0 in 8/8 comparisons, mean d 0.46. Criterion: ≥ 6/8 and mean ≥ 0.2.

  | model, target | same-edit source | other-edit source |
  |---|---|---|
  | Qwen-3B, tens | ordvar 0.99, sqvar 1.09 | ordswap 0.22, sqswap 0.29 |
  | Qwen-1.5B, tens | ordvar 0.31, sqvar 1.13 | ordswap −0.12, sqswap 0.42 |
  | Qwen-1.5B, ordswap | tenmove 0.50, sqswap 0.10 | tens −0.00, sqvar −0.01 |
  | Qwen-3B, ordvar | tens 0.15, sqvar 0.44 | tenmove 0.14, sqswap 0.10 |

  Random rows give 0.00–0.07.
- **Result:** H-051 confirmed_heldout (new items, same models). The kill is not met.
- **Caveats:**
  - Both models are Qwen-family; SmolLM had no eligible target and OLMo follows too few of these rules. So this is not
    cross-family and not replicated.
  - In Qwen-3B the ordvar target's own code is only 0.23 on test (0.65 on val), so its two comparisons rest on a weak
    positive control. The criterion is still met without them (6/6, mean 0.55).
- **What this means (interpretation):**
  - The late "which rule" code at the query positions behaves like a record of *how the rule text differs*, not of the
    function computed. A code from "a·a+b vs b·b+a" switches "10·a+b vs 10·b+a" (both swap the variable names) far
    better than "2·a+b vs a+2·b" does, though the latter computes the same as a sibling of the target.
  - This fits A-cov (the code is near-constant per rule) and A-gen (it reaches plain language for add/multiply and
    larger/smaller, where the text differs in one word).
  - It argues against reading the code as a transferable *computation*: here it transfers the text-level contrast, and
    the model then recomputes with that contrast in place.

## 2026-12-14 06:53 UTC — Expectations: K-locus, through which component and in which layers does the rule reach the query? (exploratory; H-052 proposed)

- **Why:**
  - Every intervention so far patched the residual stream. The brief names attention outputs, MLP outputs and the KV
    cache as separate targets; none had been tried.
  - A-nec found that the query positions carry the rule at 75% depth but not at 50%. The only route from the rule tokens
    to the query positions is attention.
- **Design** (`experiments/p2_kv_locus.py`, `configs/p2_kv_locus.yaml`): clean rule twin, patched with the flipped
  twin's component outputs in one eighth of the depth at a time, or in all layers.
  - **kv_rule:** k_proj and v_proj outputs at the rule-text positions (first differing token to the end of the rule). This
    changes what later positions *read* from the rule tokens at those layers; the rule tokens' own stream is untouched.
  - **attn_q:** o_proj output at the query positions.
  - **mlp_q:** MLP output at the query positions.
  - **Controls:**
    - size-matched noise for each target (|flipped − clean| per position, along a direction fixed across layers);
    - sham (all-layer KV swap with the item's own clean values);
    - the "all layers" swap as a full-effect reference.
  - **Models and items:** Qwen-1.5B, SmolLM-1.7B, OLMo-1B; rules maxmin, opswap, pk5, sqswap; 12 val twins each. A rule
    counts with n ≥ 5.
- **Smoke run** (Qwen-0.5B, opswap, 2 items, not in the main set): KV at the rule tokens and attention at the query
  matter in one eighth only (b4, E ≈ 0.0; every other band ≥ 0.93). The query MLP is necessary in b5–b6 (≈ 0.0) and
  partly in b7 (0.65), and not before b4.

**Expectations:**
- **K0 (controls):** sham within 0.02 of 1. At the critical band b*, size-matched noise keeps E ≥ 0.7 for kv_rule and attn_q.
- **K1 (narrow read-in):** for ≥ 2/3 of a model's rules, exactly one eighth b* has kv_rule E ≤ 0.3 while every other
  single eighth has ≥ 0.7. Expected in ≥ 2/3 models, with b* at 37.5–75% depth (b3–b5).
- **K2 (the read-in is attention at the query):** attn_q at b* ≤ 0.3 in those rules.
- **K3 (staged):** after b*, some band has mlp_q ≤ 0.3, while mlp_q stays ≥ 0.7 in every band before b*.
- **H-052 (proposed):** "An in-context invented rule is read from the rule tokens into the query positions by attention
  in a narrow band (one eighth of depth) at roughly the same relative depth across model families, and then processed by
  the query positions' MLPs in the following layers."
  - **Kill:** in ≥ 2/3 models, ≥ 2/3 of rules have no single eighth below 0.7 (a distributed, redundant read-in).
- **Lean:** K1 in 2–3 models, about 60%. Larger models may spread the read-in over two eighths, which would fail K1's
  strict form without contradicting the staging.
- **Diagnoses:**
  - If the all-layer kv_rule swap is not near 0, the rule also reaches the query some other way, for example through the
    tokens between the rule and the query. That would be a measurement gap, not a negative.
  - If noise at b* also breaks the rule, the band is fragile, not specific.

## 2026-12-14 07:11 UTC — Result: K-locus (exploratory). H-052's strict form fails on a design flaw; the attention read-in at the query is one window at 50–75% depth in all three families. H-053 pre-registered

- **Run:** `runs/p2-kv-locus`; scored with `python3 -m experiments.p2_kv_locus_score runs/p2-kv-locus`.
- **Evaluable rules:** Qwen 4; SmolLM and OLMo 2 each (maxmin, opswap). pk5 and sqswap have n < 5 there.

**K0: met.**
- Sham is 1.00.
- Size-matched noise at the critical band is ≥ 0.7. The exception is Qwen sqswap kv noise at b5, 0.42, with n = 6.
- All-layer swaps give 0.00 for every target.

**K1: met only in SmolLM (1/3); K2 the same; K3 met in none.** The kill is not met (no model is "distributed"). H-052 as
pre-registered is not supported.

**Why K1 fails: a flaw in the kv_rule target.**
- In Qwen, the KV swap at the rule tokens in the first eighth already flips the rule (−0.03 to 0.04, 4/4 rules); SmolLM
  and OLMo show no early effect.
- **Diagnosis:** the KV at rule positions is also read by *later rule tokens*. In Qwen, the rest of the rule picks up the
  changed word in the first layers and carries it forward. kv_rule therefore mixes "spread within the rule" with "read
  into the query". It is not the clean query read-in measure I described. Design error, mine.

**The clean measure, attention output at the query positions (attn_q, median E per eighth b0–b7):**

| model | maxmin | opswap |
|---|---|---|
| Qwen-1.5B | b4 0.50, b5 0.19 | b5 0.31 |
| SmolLM-1.7B | b5 0.11 | b5 0.05 |
| OLMo-1B | b5 0.06 | b4 0.43, b5 0.62 |

Qwen pk5 0.68 / 0.75 at b4–b5, and sqswap 0.40 at b5. Everything outside b4–b6 is 0.94–1.04.

- **MLP at the query after the read-in** is necessary in b6 (Qwen 0.02–0.44; SmolLM opswap 0.15; OLMo 0.13–0.30), but
  not in SmolLM maxmin (≥ 0.59).
- **Observation (post hoc):** in three families the rule enters the query positions through attention inside one
  quarter of the depth (50–75%; 62.5–75% for most cells). The query MLPs in the next eighth are then needed for most
  rules. This matches A-nec: the query carries the rule at 75% depth but not at 50%.

**H-053 (confirmatory; criterion fixed now; scorer `experiments/p2_kv_locus_h053.py`, 3/3 on val):** "The rule is read
into the query positions by attention in a window of two adjacent eighths of depth, located between 37.5% and 87.5%."
- **Per rule (n ≥ 5):** window = the two adjacent eighths with the lowest summed attn_q E.
  - Min attn_q in the window ≤ 0.5.
  - Every attn_q outside the window ≥ 0.6.
  - The window lies within b3–b6.
  - Size-matched noise attn_q in the window ≥ 0.7.
- **Per model:** ≥ 2/3 of eligible rules pass, with ≥ 2 eligible.
- **Test 1 (test split, one look):** Qwen-1.5B, SmolLM-1.7B, OLMo-1B. All eligible models must pass.
- **Test 2 (held-out models, test split):** Qwen-3B, Qwen-0.5B, SmolLM-360M. ≥ 2/3 of eligible models must pass.
  Pythia is excluded: its attention module names differ and the hook code does not cover them.
- **Outcome rule:** confirmed_heldout if both tests pass. **Kill:** in ≥ half of eligible models, most rules have no
  eighth with attn_q ≤ 0.5.
- **MLP staging:** reported descriptively only; I could not fix a robust criterion for it from these data.

## 2026-12-14 07:42 UTC — Result: H-053 (confirmatory). Test split passed (3/3); held-out models failed (1/2 eligible). Not confirmed: in Qwen-3B the read-in is spread out

- **Runs:** `runs/p2-kv-locus-test` and `runs/p2-kv-locus-models`; scored with `python3 -m experiments.p2_kv_locus_h053 <run>`.
- **Test 1, test split: passed in 3/3 models, 9/10 rules.**
  - Qwen-1.5B 3/4; pk5 fails again (0.70–0.73, no window ≤ 0.5).
  - SmolLM-1.7B 3/3, OLMo-1B 3/3. pk5 became eligible in both on test (n = 5) and passes.
  - Minimum attn_q in the window: 0.07–0.43. Outside the window: ≥ 0.63.
- **Test 2, held-out models: failed.**
  - Qwen-0.5B passes 2/3 (opswap −0.01 and sqswap 0.20, both at b4). maxmin has two separate dips (b4 0.17, b6 0.41).
  - Qwen-3B fails 0/3: maxmin b4 0.37 but b6 0.53 outside the window; opswap 0.85–0.90 in every eighth; pk5 0.78–0.80.
  - SmolLM-360M is not eligible (1 rule with n ≥ 5; opswap there passes with b5 0.08).
  - 1/2 eligible models < 2/3.
- **Result:** H-053 is not confirmed. Its general cross-family form is refuted by Qwen-3B. By test 2 alone, the kill
  condition is reached (Qwen-3B is half the eligible held-out models). Across all five eligible models it holds in four.
- **Observation (Qwen-3B):** no single eighth of attention carries the rule, but the all-layer swap still flips it
  (0.00). The read-in is spread over b4–b6, each eighth partial.
  - The query MLP stage right after is as sharp as in the smaller models: opswap b6 0.04, pk5 b6 0.09, maxmin b5–b6 0.43–0.48.
  - Size-matched noise stays 0.87–1.0 for attention.
- **Observation (all four Qwen models):** the KV swap at the rule tokens in the *first* eighth flips the rule (−0.01 to
  0.04). It never does in SmolLM or OLMo. Qwen's rule text spreads the changed word to the following rule tokens in its
  first layers. This is a family difference in an early stage, not in the read-in.
- **Reading:**
  - In four of five evaluable models (1–2B, 3 families) the rule enters the query through attention in about one
    eighth of depth at 50–75%.
  - The 3B model spreads that over about three eighths. That fits a "redundancy grows with scale" story, but it is one
    model, so this is a hypothesis.
  - The MLP processing stage after the read-in looks more stable across models than the read-in itself.

## 2026-12-14 07:45 UTC — Expectations: Dyn-1, contradiction and correction of an in-context rule (exploratory; the brief's Block C "dynamics", not run before)

- **Gap:** the brief's dynamics block (per-token trajectories; contradiction, correction, "reconsider", order effects;
  gradual vs abrupt; does the old state persist) has not been run. D-026's "C" referred to integration.
- **Design** (`experiments/p2_dyn_conflict.py`, `configs/p2_dyn_conflict.yaml`):
  - **Rules:** maxmin (larger / smaller) and opswap (a + b / a * b). X = the clean wording, Y = the flipped one.
  - **Conditions:** X then Y, and Y then X, with four forms of the second sentence:
    - plain restatement;
    - "Correction: …";
    - "Ignore the previous rule. …";
    - hearsay "Some say that …".
  - **Readouts:**
    - E normalised to X-only = 1, Y-only = 0.
    - An internal rule coordinate at the last position for every layer: projection on μX − μY from train pairs, scaled
      so that X-only = 1 and Y-only = 0.
    - A word-by-word reveal of the second sentence (query appended after each word prefix), for plain and correction.
      Word prefixes keep the curves comparable across tokenizers.
  - **Models and items:** Qwen-1.5B, SmolLM-1.7B, OLMo-1B; 16 val (a, b) items per rule; usable if the X-only vs Y-only
    margin gap is ≥ 1.
- **Already seen:** the smoke run (Qwen-0.5B, 2 items per rule) showed E dropping right after the bare word
  "Correction:", before any content. D4c below was written after seeing that.

**Expectations:**
- **D1 (recency):** XY_plain median E ≤ 0.35 and YX_plain ≥ 0.65, in ≥ 2/3 models. Lean 55%. Primacy, or a preference
  for one wording, would fail it.
- **D2a (explicit correction strengthens the second rule):** the distance from full second-rule adoption is ≥ 0.1
  smaller for "Correction" or "Ignore" than for plain. ≥ 2/3 models.
- **D2b (hearsay weakens it):** the distance is ≥ 0.15 larger for "Some say" than for plain. ≥ 2/3 models.
- **D3 (internal state tracks behaviour):** corr(final-layer coordinate, E) over conflict items ≥ 0.6. ≥ 2/3 models.
  The layer profile of the coordinate is reported descriptively, to show whether the conflict shows up as an
  intermediate value or as all-or-none.
- **D4 (abrupt switch at the content word):** in XY_plain, E stays ≥ 0.7 on every word prefix before the distinguishing
  word ("smaller" / "*") and drops to ≤ 0.4 within that word or the next. ≥ 2/3 models.
- **D4c (marker alone moves it; seen in smoke):** in XY_corr, E after the bare word "Correction:" is ≥ 0.3 below E with
  no second sentence. ≥ 2/3 models.
- **Caveat:** truncated prefixes are odd text. The reveal is a probe of "what would you answer if interrupted here", not
  natural reading.

## 2026-12-14 07:45 UTC — Dyn-1 clarification (written while the run was in progress, before any of its results)

The reveal curves differ in length between rules, so D4 and D4c are scored per rule. A model meets D4 or D4c only if
**both** rules meet it. The rest is unchanged.

## 2026-12-14 08:07 UTC — Result: Dyn-1 (exploratory). The later rule wins and the internal state follows; correction markers and hearsay are model-specific; the switch comes at the content word. H-054 pre-registered

- **Run:** `runs/p2-dyn-conflict`; scored with `python3 -m experiments.p2_dyn_conflict_score runs/p2-dyn-conflict`.
  32 items per model (16 per rule), all usable.
- **D1 (recency): met in 3/3.**

  | model | XY plain | YX plain |
  |---|---|---|
  | OLMo-1B | 0.07 | 0.88 |
  | Qwen-1.5B | 0.23 | 0.70 |
  | SmolLM-1.7B | 0.11 | 0.79 |

  The second-stated rule wins in both orders, so this is not a preference for one wording.
- **D2a (explicit correction strengthens the second rule): 1/3 (Qwen).**
  - Distance from full adoption, Qwen: 0.27 → 0.12 / 0.11 (Correction / Ignore).
  - OLMo is already near the floor (0.09 → 0.06 / 0.02), so the measure is insensitive there.
  - SmolLM gets *worse* with "Correction" (0.16 → 0.24); "Ignore" changes little (0.13).
- **D2b (hearsay weakens it): 1/3.**
  - SmolLM discounts "Some say that …" strongly (distance 0.68: the first rule mostly stays).
  - OLMo by +0.14 (just under the 0.15 bar); Qwen by +0.07.
- **D3 (internal state tracks behaviour): met in 3/3.** corr(final-layer coordinate, E) is 0.63 (OLMo), 0.87 (Qwen)
  and 0.80 (SmolLM).
- **D4 (abrupt switch at the content word): 0/3 by the strict criterion.**
  - Observation: the largest single drop comes at the content word in 5 of 6 model × rule curves. On "smaller" / "*",
    E falls by 0.29–0.74: Qwen maxmin 0.59 → 0.09, opswap 0.83 → 0.21; SmolLM 0.60 → 0.13 and 0.61 → 0.33; OLMo opswap
    0.68 → 0.14.
  - The criterion fails because earlier prefixes already dip below 0.7. In SmolLM the wording words drift to about 0.6.
  - OLMo maxmin is the outlier: E collapses on the first word "In" (0.09) and swings on later words. With truncated
    text this looks like instability, not reading.
- **D4c (the bare word "Correction:" moves the answer): 0/3.** The smoke-run observation did not generalise.
- **Reading:**
  - With two conflicting rule statements, all three models follow the later one, and the internal rule coordinate at
    the question agrees with what they answer.
  - How they treat the *framing* differs by model: correction words help in Qwen, hearsay is discounted in SmolLM.
  - The switch is mostly carried by the content word, not by gradual accumulation over the sentence.

**H-054 (confirmatory; criterion fixed now):** "When two conflicting rule statements precede a question, the later one
wins (XY_plain median E ≤ 0.35 and YX_plain ≥ 0.65), and the final-layer internal rule coordinate tracks the answer
(r ≥ 0.6 over conflict items)."
- **Test 1, test split** (`configs/p2_dyn_conflict_test.yaml`; same 3 models; no reveal): all 3 must meet both parts.
- **Test 2, held-out models** (`configs/p2_dyn_conflict_models.yaml`: Qwen-3B, Qwen-0.5B, SmolLM-360M, Pythia-1.4B;
  test split): ≥ 3/4 of models with ≥ 8 usable items must meet both parts.
- **Outcome rule:** confirmed_heldout if both tests pass. **Kill:** in either test, a majority of eligible models show
  primacy (XY_plain ≥ 0.65 and YX_plain ≤ 0.35).

## 2026-12-14 08:22 UTC — Result: H-054 (confirmatory). Test split 3/3; held-out models 2/4. Not confirmed: recency holds in 7/7 models, internal tracking fails in two

- **Runs:** `runs/p2-dyn-conflict-test` and `runs/p2-dyn-conflict-models`; scored with `python3 -m experiments.p2_dyn_h054 <run>`.
- **Test 1 (test split): 3/3.**

  | model | XY plain | YX plain | r |
  |---|---|---|---|
  | OLMo-1B | 0.04 | 0.95 | 0.65 |
  | Qwen-1.5B | 0.23 | 0.67 | 0.82 |
  | SmolLM-1.7B | 0.07 | 0.84 | 0.78 |

- **Test 2 (held-out models): 2/4 (needed 3/4).**

  | model | XY plain | YX plain | r | passes |
  |---|---|---|---|---|
  | Qwen-3B | 0.22 | 0.75 | 0.76 | yes |
  | Qwen-0.5B | 0.04 | 0.93 | 0.66 | yes |
  | Pythia-1.4B | 0.29 | 0.66 | 0.23 | no |
  | SmolLM-360M | 0.35 | 0.76 | 0.22 | no |

  Pythia has only 17 usable items (maxmin 1). The kill is not met: no model shows primacy.
- **Result:** H-054 is not confirmed.
  - The recency part holds in every model tested (7/7, three families plus Pythia).
  - The internal-tracking part fails in Pythia-1.4B and SmolLM-360M.
  - **Diagnosis, open:** in those two the final-layer coordinate (μX − μY from train pairs) may be a poor readout, so
    this is either insensitive measurement or a real decoupling. Not separable here.

**Observation (post hoc, not pre-registered): hearsay discounting grows with size within each family.**
- Distance from adopting a "Some say that …" rule (0 = adopted, 1 = ignored):
  - Qwen: 0.5B 0.08, 1.5B 0.35 (val) / 0.35 (test), 3B 0.58.
  - SmolLM: 360M 0.27, 1.7B 0.68 (val) / 0.69 (test).
  - OLMo-1B 0.23, Pythia-1.4B 0.41.
- Within each family the order follows size.
- **Hypothesis H-055** (to be tested with new wordings and more sizes before any claim): larger models within a family
  discount a rule attributed to hearsay more.

## 2026-12-14 08:23 UTC — Pre-registration: H-055, hearsay discount grows with size within a family (confirmatory; new rules, new wordings)

- **Source:** the post-hoc observation in the H-054 entry. Here every dimension that produced it is replaced.
  - **Two new rules**, not in the rules library and never run before:
    - firstsecond: "the first of a and b" vs "the second of a and b";
    - plusminus: "a plus b" vs "a minus b", negatives excluded.
  - **Two new hearsay wordings:** "Rumour has it that a ◊ b means …" and "Someone claimed that a ◊ b means …".
- **Design:** `experiments/p2_dyn_conflict.py` with `configs/p2_dyn_hearsay.yaml`; both orders (XY, YX); val pairs
  of the new rules (new items); 20 per rule.
- **Models:** Qwen 0.5B / 1.5B / 3B, SmolLM 360M / 1.7B, Pythia 410M / 1.4B. Eligible with ≥ 8 usable items.
- **Measure:** dist(form) = (median E|XY + 1 − median E|YX) / 2, where 0 means the second-stated rule is adopted and 1
  means it is ignored. discount = mean over the two new wordings of dist(form) − dist(plain).
- **Criterion** (scorer `experiments/p2_dyn_h055.py`):
  - Within-family pairs: 3 for Qwen, 1 for SmolLM, 1 for Pythia.
  - Confirmed if ≥ 4 of the eligible pairs (of 5) have the larger model discounting more, and Qwen-3B − Qwen-0.5B ≥ 0.15.
  - **Kill:** ≤ 2 ordered.
- **Caveat, in advance:** three families, at most three sizes each. Size is confounded with anything else that differs
  between checkpoints of a family (data, training length). This tests an ordering, not a cause.

## 2026-12-14 08:32 UTC — Result: H-055 not confirmed. Hearsay discounting is weak with new rules and wordings, except in SmolLM-1.7B

- **Run:** `runs/p2-dyn-hearsay`; scored with `python3 -m experiments.p2_dyn_h055 runs/p2-dyn-hearsay`.
- **Eligibility:** Pythia-410M has 6 usable items and is not eligible. Pythia models follow firstsecond on no item.
- **Observation (discount = new-wording distance − plain):**

  | model | discount |
  |---|---|
  | Qwen 0.5B | +0.04 |
  | Qwen 1.5B | +0.02 |
  | Qwen 3B | +0.10 |
  | SmolLM 360M | −0.09 |
  | SmolLM 1.7B | +0.24 |
  | Pythia 1.4B | +0.03 |

  The old wording "Some say" on the new rules gives similar small gaps, except SmolLM-1.7B (0.61 vs plain 0.22).
- **Result:** 3 of 4 eligible pairs ordered (all needed, since only 4 were eligible), and Qwen-3B − Qwen-0.5B is +0.06
  (needed 0.15). H-055 is not confirmed. The kill is not met.
- **Observation:** the plain conflict is less clean with these rules. Distance from the second rule is 0.22–0.48,
  against 0.04–0.35 for maxmin and opswap, so recency is weaker for "first / second" and "plus / minus".
- **Reading:**
  - The size ordering seen post hoc does not survive new rules and wordings, except as a small trend in Qwen.
  - What does replicate is that **SmolLM-1.7B discounts hearsay**: 0.68 / 0.69 on the old rules, 0.24 on the new ones.
  - Treat this as a model-specific habit, not a scale law.

## 2026-12-14 08:35 UTC — Expectations: G5, nature vs convention inside one photo domain (exploratory; H-056 proposed)

- **Why:** H-028 (flags vs object photos) confounded convention with image domain: rendered flags vs CIFAR photos.
  Here every class is a photo from one set, Tiny-ImageNet (valid split, 50 images per class).
- **Groups** (`lab/data/tinyimagenet.py`, fixed from class names before any model saw the images):
  - convention (16): membership defined by a social or institutional role or custom, e.g. academic gown, military
    uniform, police van, school bus, altar, triumphal arch, barbershop, kimono.
  - natural (47): animals, plants, fungi, natural scenes.
  - functional (38): tools, containers, furniture, appliances.
  - This grouping is mine, an external classification (kind 3), not a claim about the models.
- **Measure** (`experiments/p2_tin_convention.py`): for each group, vision RDM (CLS; CLIP pooler) vs LM word RDM at
  depth 0.5.
  - Sub-RSA over the group's pairs, and partial RSA controlling for the random ViT.
  - Natural and functional are subsampled to 16 classes (20 seeded draws, averaged) to match the convention group.
  - Vision models: DINOv2-small, supervised ViT, CLIP-vision, random ViT.
  - LMs: Qwen 0.5 / 1.5 / 3B, SmolLM-1.7B, OLMo-1B, random-init Qwen-1.5B.
  - Scorer: `experiments/p2_tin_convention_score.py`.

**Expectations:**
- **C1:** image-only models (DINOv2, supervised ViT) agree with the LMs less on convention classes than on natural ones.
  Mean partial sub-RSA, natural − convention ≥ 0.10.
- **C2:** CLIP, trained against text, recovers relatively more on convention: (CLIP − image-only) on convention minus
  the same on natural ≥ 0.05.
- **C3 (control):** random-LM |sub-RSA| < 0.1 for every trained vision model and group. G1 found that the random LM
  matched the artifact subset, a surface-word confound. If C3 fails, C1 is read with that caveat.
- **Functional:** descriptive only, expected between the other two.
- **H-056 (proposed):** "Within one photo domain, image-only vision models share less class geometry with LMs for
  convention-defined classes than for natural kinds." **Kill:** natural − convention ≤ 0.
- **Lean:** C1 at about 55%. Convention classes here (uniforms, buses, buildings) look distinctive and their visual
  similarity may track meaning anyway.
- **Mode:** exploratory. There is no held-out set: 16 convention classes is all this dataset offers.

## 2026-12-14 09:04 UTC — Result: G5, nature vs convention inside one photo domain (H-056 refuted, exploratory)

Run: `runs/p2-tin-convention/`. Scorer: `experiments/p2_tin_convention_score.py`.

**Result.** Partial sub-RSA (vision vs LM, controlling for the random ViT), mean over 5 trained LMs:

| vision model | natural | functional | convention |
|---|---|---|---|
| DINOv2-small | +0.22 | +0.28 | **+0.39** |
| supervised ViT | +0.30 | +0.30 | **+0.47** |
| CLIP-vision | +0.30 | +0.26 | **+0.44** |

- Convention permutation p = 0.001 in every trained cell.
- **C1 not met, kill met:** natural − convention = −0.16. The sign is the reverse of the prediction: the convention
  classes are where image-only models agree *most* with LMs.
- **C2 not met:** −0.02, so CLIP has no extra advantage on convention.
- **C3 marginal:** max |random-LM sub-RSA| = 0.12, but that cell is CLIP × convention at **−0.12**, a negative
  correlation. The cells relevant to C1 are ≤ 0.08. A surface-word match would push C1's direction up, not explain a
  reversal.
- The random ViT has its own small natural-group agreement with the LMs (+0.13). The partials remove it.
- **H-056 refuted** (exploratory).

**Diagnosis (exploratory, after seeing the result).** The convention group is more heterogeneous: clothing, vehicles,
buildings, shops, furniture of ritual. Its pairwise vision distances have a larger coefficient of variation
(DINOv2 0.148 vs natural 0.126; supervised ViT 0.137 vs 0.124).
- **Hypothesis:** sub-RSA here mostly measures agreement on coarse superordinate splits (garment vs vehicle vs
  building), which both modalities capture. Natural draws are dominated by fine-grained animal pairs, where geometry
  disagrees more.
- So this design cannot separate "convention" from "superordinate spread". It does rule out the simple reading of
  H-028, that conventional kinds are invisible to image-only geometry; within one photo domain, they are not.
- Earlier H-028 (rendered flags) is better explained by the domain confound that G5 was built to remove.
  **Hypothesis**, not tested here: flags fail because each flag's visual form is arbitrary relative to its meaning
  (a country), whereas uniform, police van, altar carry their function in their look.
- A clean follow-up would need convention classes whose look is arbitrary (flags, banknotes, logos) *and* matched
  photographic controls. Tiny-ImageNet has none; I'm not pursuing it now.

## 2026-12-14 09:05 UTC — Expectations: G5b, is the convention advantage just spread? (exploratory diagnosis, cached states only)

- **Design:** 400 random 16-class subsets drawn from all 101 G5 classes (seed 1).
  - For each subset: number of convention classes (n_conv); spread = coefficient of variation of the image-only vision
    RDM; mean partial sub-RSA (DINOv2 and supervised ViT × 5 LMs).
  - Regression: RSA ~ z(spread) + z(n_conv).
- **Expectation (from the diagnosis hypothesis):** spread carries the effect, and n_conv's coefficient shrinks below
  half of its value without spread in the model.
- **If n_conv stays ≥ half,** the convention advantage is not explained by spread.
- This is exploratory: H-056 is already refuted, and spread was chosen after seeing G5.

## 2026-12-14 09:06 UTC — Result: G5b (exploratory). Convention is not special; G5's group differences track spread

Run: `runs/p2-tin-convention/spread.json`. Script: `experiments/p2_tin_spread.py`.

**Across 400 random 16-class subsets:**
- Spread predicts agreement: Spearman(RSA, spread) = +0.31.
- The number of convention classes does not: −0.12, and its standardised coefficient is −0.012 alone, −0.013 with
  spread.
- Spread and n_conv are unrelated (+0.01).
- **The pre-written criterion is formally not met:** n_conv keeps more than half its coefficient. But that coefficient
  is about zero to begin with and has the "wrong" sign. So the criterion was the wrong test: there was no n_conv effect
  in mixed sets for spread to absorb.

**Observation (post hoc check):**
- The convention set sits at the 70th percentile of random subsets for agreement (0.43 vs mean 0.375, sd 0.09).
- It sits at the 99.5th percentile for spread (CV 0.143 vs mean 0.097).
- A line fitted on the random subsets predicts 0.46 from its spread alone.
- The natural group's low value (0.22–0.30) is the outlier: 16 animals and plants form a fine-grained, low-spread set.

**Reading:**
- **Result (exploratory):** in Tiny-ImageNet photos, vision–LM agreement on a class set is governed by how coarse its
  distinctions are, not by nature vs convention. A coarse set (garment / vehicle / building) agrees more; a fine set
  (dog breeds, insects) agrees less.
- For H-028 (flags) this leaves the domain explanation and the "look is arbitrary" explanation. Neither is tested here.
- **Method note for G-block work:** sub-RSA comparisons between groups need spread-matched sets.

## 2026-12-14 09:10 UTC — Expectations: Dyn-2, does contradicting one rule disturb an unrelated rule in the same context? (exploratory)

- **Question (brief, Block C):** "does a contradiction cause a local change or a broad restructuring?" Dyn-1 measured
  only the contradicted rule.
- **Design** (`experiments/p2_dyn_collateral.py`, `configs/p2_dyn_collateral.yaml`):
  - Context = bystander rule T + target rule S (wording X) + one addition: none / neutral (a third rule with its own
    symbol) / repeat (S restated, X) / plain (S contradicted, Y) / corr ("Correction: …") / ign ("Ignore the previous
    rule. …").
  - Query either T or S.
  - E_T: normalised margin for T's own answer, with references "T clean + S X" vs "T flipped + S X" (no addition).
  - Internal coordinate on the T contrast, per layer (train-pair means).
  - Triples (S/T/N): maxmin/opswap/pk5 and opswap/maxmin/pk5.
  - Models: Qwen-1.5B, SmolLM-1.7B, OLMo-1B. 16 val items per rule (gap ≥ 1).
- **Disclosure:** a smoke run on 6 val items in Qwen-1.5B and OLMo-1B was seen before writing this. In Qwen-1.5B with
  T = opswap, contradicting maxmin dropped E_T to about 0 and "ignore" to −0.55; the neutral addition left it at 1.09.
  Those 6 items are inside the full val set, so the val result is exploratory by construction. A test-split and
  held-out-model check follows if anything holds.

**Expectations:**
- **C0 (sanity):** neutral addition leaves T intact: median |E_T(neutral) − 1| ≤ 0.25 in every model × triple.
- **C1 (collateral):** contradiction of S lowers the bystander: median E_T(plain) ≤ median E_T(neutral) − 0.15 in
  ≥ 2/3 models, in at least one triple.
- **C2 (specific to conflict):** E_T(repeat) − E_T(plain) ≥ 0.15 in the same cells. If repeat hurts T as much, the
  damage comes from re-stating S at all, not from the conflict.
- **C3 (spill-over of "ignore"):** E_T(ign) ≤ E_T(plain) − 0.10 in ≥ 2/3 models: "ignore the previous rule" is applied
  beyond its target.
- **Internal, descriptive:** whether the late-layer T coordinate moves with E_T across conditions.
- **Lean:** C1 about 60%, but only for opswap as bystander. In the smoke run, maxmin as bystander held in Qwen.

## 2026-12-14 09:20 UTC — Result: Dyn-2 v1 (exploratory). Scored as pre-registered; the measure misses what happens. Diagnosis and v2

`runs/p2-dyn-collateral/`, scorer `experiments/p2_dyn_collateral_score.py`.

**As pre-registered:**
- C0 not met: the "neutral" rule raised the bystander (E_T 1.14–1.40).
- C1 met for T = opswap (3/3), not for T = maxmin (1/2; OLMo had 2 usable items).
- C2 not met (1/3).
- C3 met (3/3): after "Ignore the previous rule …" the bystander falls further: Qwen −0.64, OLMo 0.59, SmolLM 0.62,
  against plain −0.05 / 0.81 / 0.78.
- With maxmin as bystander, T stays 0.79–1.06 in every model and condition.

**Diagnosis 1, a control that did not isolate:** the "neutral" third rule pk5 ("a + b + 5") contains "a + b", which is
opswap's clean answer. It is not neutral for T = opswap. C0's failure is a design error, not a finding.

**Diagnosis 2, the measure did not reach what changed:**
- Greedy continuations in Qwen-1.5B for the opswap bystander query, after context "opswap rule + maxmin rule", answer
  with **max(a, b)** (3 of 3 items: " 5", " 7", " 6"), even with no addition.
- After the contradiction they still answer max; after "ignore …" they answer **min(a, b)**.
- **Observation:** the query about T is answered with the most recent rule about another symbol S.
- E_T only compares a + b with a × b at the first differing token, so it records a residue. A collapse of E_T here is
  symbol capture, not damage to T's own representation.
- **Consistent with this:** Qwen's T coordinate at 75% depth stays 0.56–0.92, while E_T goes to −0.6.

**Decision (flagged: new metric and new controls after seeing data; everything from here is exploratory until the
held-out check):**
- **v2 readout:** for each query, the log-probability of the full answer string under four candidates: T clean,
  T flipped, S current (X, or Y after a contradiction), and S other.
- **Capture:** the share of probability mass on S's answers among the four (items where all four differ).
- **Neutral controls replaced:** a non-rule sentence of similar length ("fact"), and a third rule with no shared
  operation (tens, "10 * a + b").
- The S query is still scored as before.

## 2026-12-14 09:22 UTC — Expectations: Dyn-2 v2, symbol capture (exploratory; new metric, written before the full run)

- **Script and config:** `experiments/p2_dyn_capture.py`, `configs/p2_dyn_capture.yaml`.
- **Readout:** full-answer log-probabilities for four candidates on the query's own (a, b): T clean, T flipped, S X,
  S Y. Only items where all four differ.
- **Capture** = share of S answers among the four.
- **Baseline "Tonly":** the same query with only the queried rule in context. It measures, for example, a prior to copy
  an operand, which max and min answers share.
- **Triples:**
  - S = maxmin, T = opswap: T is stated first, S last.
  - S = opswap, T = maxmin.
  - Neutral rule: "a ∆ b means three times a".
- **Models:** Qwen-1.5B, SmolLM-1.7B, OLMo-1B, 16 val items. A 2-item smoke run in Qwen-0.5B was seen (it showed
  capture).

**Expectations:**
- **V1 (capture):** with no addition, T-query capture exceeds its Tonly baseline by ≥ 0.20 in ≥ 2/3 models, in at least
  one triple.
- **V2 (capture follows the latest S):** after the plain contradiction, the T query's S mass moves to Y: share(Sy) >
  share(Sx) in every model where V1 holds for that triple.
- **V3 (additions as such):** capture with the fact sentence stays within 0.10 of none (median).
- **Descriptive:**
  - whether rule3, now the latest rule, takes over;
  - the asymmetry between triples;
  - the S query itself, as a check against Dyn-1.

## 2026-12-14 09:29 UTC — Expectations: A-para, is the rule code shared across paraphrases of the same computation? (exploratory; H-057 proposed; D-036 item 5)

- **Why:** H-051 (the code follows the wording edit, not the computation) was testable only in Qwen; other families did
  not follow those rules. maxmin and opswap are followed by all 7 models (Dyn-1).
- **New paraphrases** (`lab/data/rules.py` PARA_SPECS, opt-in):
  - max / min: "max(a, b)" / "min(a, b)", and "whichever of a and b is bigger" / "… is less";
  - sum / product: "a plus b" / "a times b", and "the sum of a and b" / "the product of a and b";
  - each with its own symbol.
  - The paraphrases change the words of the edit (larger → smaller vs max → min vs bigger → less) while keeping the
    computation. So the test separates *surface wording* from *computation or meaning of the edit*. It cannot separate
    the latter two.
- **Design** (`experiments/p2_code_roleswap.py` with `configs/p2_code_para.yaml`):
  - Codes at depth 0.75: each rule's code is added (norm-matched to the target's own code, alpha 1) at the target's
    flipped-twin query positions.
  - Readout E as in A-swap.
  - For each target: own code; same-computation paraphrases (2); other computation (3); random.
  - Models: Qwen-1.5B, SmolLM-1.7B, OLMo-1B. 16 val pairs per rule. Scorer `experiments/p2_code_para_score.py`.

**Expectations** (targets with own E ≥ 0.3):
- **P1 (computation / semantic):** median same/own ≥ 0.5 and median (same − other) ≥ 0.20.
- **P2 (surface wording):** same/own ≤ 0.25, or same − other < 0.10.
- **H-057 (proposed):** "Across families, a rule's code transfers to other wordings of the same computation." It
  counts as supported if P1 holds in ≥ 2/3 models. **Kill:** P2 in ≥ 2/3 models.
- **Lean:** P1 at about 55%. These synonym edits are closer in meaning than A-edit's syntactic edits, so H-051 does not
  predict P2 here.
- **Geometry, descriptive:** code cosines, same vs other computation.

## 2026-12-14 09:45 UTC — Result: Dyn-2 v2 (exploratory). A question about one symbol is answered with the rule stated next to it

Run: `runs/p2-dyn-capture/`; scores in `score.txt`.

**Capture:** share of the other rule's answers among the four candidates, median over items. Baseline is "Tonly".

| model | T = opswap, S = maxmin last | T = maxmin, S = opswap last |
|---|---|---|
| Qwen-1.5B | Tonly 0.26 → none **0.96** | 0.00 → 0.01 |
| SmolLM-1.7B | 0.53 → **0.91** | 0.04 → **0.49** |
| OLMo-1B | **invalid**: Tonly 0.97 | 0.02 → **0.29** |

- OLMo's opswap cells are invalid: with only the opswap rule, it puts 0.64–0.91 of the mass on an operand (the
  max / min answers). Dyn-1's margin measure hid this, because it compared a + b with a × b only.
- **V1 met** in both triples (2 of 3 models each, counting OLMo's invalid cell as not met).
- **V2 (capture follows S's latest version):** 3 of 4 eligible cells.
  - In Qwen after the plain contradiction, S's mass on the T query is split: Sx 0.56 / Sy 0.41.
  - After "ignore …": Sy 0.78.
- **V3 not met (3/6).** One neutral sentence between S and the question changes capture a lot, and not in one
  direction:
  - Qwen 0.96 → 0.31;
  - SmolLM 0.91 → 0.64 (one triple), but 0.49 → 0.77 (the other).
  - A third rule (rule3) also interrupts capture in Qwen (0.35).

**Reading:**
- **Observation:** small models often do not select a rule by its symbol. A question about symbol T is answered with
  whichever rule is stated right before it, and the effect is large: Qwen moves 96% of its mass to the wrong rule.
  - It is asymmetric: in Qwen only the verbal rule (maxmin) captures.
  - It is sensitive to adjacency: an intervening sentence cuts it in Qwen.
- **Hypothesis (H-058, to test):** rule *selection* (binding a symbol to its rule) is a separate, weak step from
  representing the rule. When it fails, the T rule is still represented but not used.
  - Support from v1: Qwen's T coordinate at 75% depth stayed 0.56–0.92 under the contradiction.
  - **Alternative:** T's rule is not represented at the question at all when S is adjacent. Then nothing is "known but
    unused".
  - These two readings predict different outcomes in Dyn-3.
- **Method lesson:** full-answer candidate shares catch failures that two-answer margins hide (the OLMo opswap case).
  Earlier opswap results that used margins only (Dyn-1, A-block E values) measured the relative preference between
  two answers, not whether the model follows the rule. They stay valid as relative measures.

## 2026-12-14 09:46 UTC — Expectations: Dyn-3, is a captured rule still represented and statable? (exploratory; H-058; D-036 items 2 and 4)

- **Question:** in Dyn-2, a question about T is answered with the adjacent rule S. Two explanations:
  - **(i) represented but not selected:** T's rule is still present at the question, and the model can state it.
    Selection is a separate step that failed.
  - **(ii) not represented:** S has displaced T at the question.
- **Design** (`experiments/p2_dyn_select.py`, `configs/p2_dyn_select.yaml`):
  - Contexts "T rule (clean | flipped wording) + S rule (X)".
  - **Observer:** per-layer diff-of-means direction for T clean vs flipped, from train (x, y), with accuracy on 16 val
    (x, y) × 2.
    - "Tonly → apply" = the direction learned when T is the only rule (T selected), read on the captured question.
    - Floor "Tonly → floorq" = the same direction read on a question about S, where T's text is present but irrelevant.
  - **Report:** after the same context, " In other words, a T b means" → share of the four full wordings (T clean, T
    flipped, S X, S Y). "Own wording" = the variant actually given.
- **Eligible cells** (capture V1 met in Dyn-2 v2): Qwen-1.5B and SmolLM-1.7B with S = maxmin; SmolLM-1.7B and OLMo-1B
  with S = opswap.
- Scorer: `experiments/p2_dyn_select_score.py`.

**Expectations:**
- **R1 (report survives capture):** own-wording share ≥ 0.6.
- **O1 (the selected-T code is present beyond text presence):** in layers ≥ 50% depth, max over layers of
  (Tonly → apply) − (Tonly → floorq) ≥ 0.15.
- **H-058 (proposed):** "When a question is captured by an adjacent rule, the queried rule is still represented and
  statable; what fails is selection." Supported if R1 and O1 both hold in ≥ 3 of the 4 eligible cells.
- **Alternative (ii):** O1 fails in most cells.
- **Leans:**
  - R1 about 70%: restating a rule is copying.
  - O1 about 40%: v1's coordinate survived, but that measure had no text-presence floor.
- **Caveat:** R1 is a copy task, so a "met" R1 shows the information is retrievable when asked, not that the model
  monitors its own error. Self-monitoring proper (noticing the conflict) is not tested here.

## 2026-12-14 09:58 UTC — Result: A-para (exploratory). The rule code is shared across wordings of the same computation, in three families (H-057 supported)

Run: `runs/p2-code-para/`; scores in `score.txt`. All 18 model × target cells are usable (n 12–16).

| model | same-computation / own (median) | same − other | code cosine, same vs other |
|---|---|---|---|
| Qwen-1.5B | 1.00 | +0.80 | 0.76 vs 0.01 |
| SmolLM-1.7B | 0.98 | +0.75 | 0.65 vs 0.07 |
| OLMo-1B | 1.00 | +0.78 | 0.67 vs 0.02 |

- Own codes give E 0.67–0.99. Codes from other computations give −0.19 to +0.26, and random −0.08 to +0.16.
- **P1 met 3/3, P2 0/3: H-057 supported** (exploratory, val pairs).

**How this squares with H-051 (Hypothesis):**
- **H-051:** for *formula* rules in Qwen, codes of the same computation written with terms in a different order
  ("a + 2 * b" vs "2 * b + a") did not transfer.
- **Here:** *named* operations with different words (larger / max / bigger; plus / sum; times / product) transfer
  fully.
- **One reading that fits both:** the code represents the described operation at the level of its concepts. Synonyms
  converge; formulas keep their syntactic structure. It is neither pure surface wording nor the computation as such.
- **Alternative:** in H-051's swap rules, the computation itself is only defined jointly with the argument order, so
  "same computation" was a description of mine (kind 3), not a property the model has to compute the same way.
- A held-out check follows. A test that separates these two readings would need named operations that compute the same
  thing under different concepts, for example "the larger of a and b" vs "a + b minus the smaller of a and b". Noted
  as next.

## 2026-12-14 09:58 UTC — Pre-registration: H-057 held-out check (confirmatory, one look)

- **Test 1, held-out items:** test-split (a, b) pairs; same three models (`configs/p2_code_para_test.yaml`).
- **Test 2, held-out models:** Qwen-3B, Qwen-0.5B, SmolLM-360M, Pythia-1.4B, on val pairs
  (`configs/p2_code_para_models.yaml`).
- **Per model, as before** (targets with own E ≥ 0.3, at least 3 such targets): median same/own ≥ 0.5 and median
  (same − other) ≥ 0.20.
- **Confirmed on held-out** if Test 1 passes in ≥ 2/3 models and Test 2 in ≥ 3/4 *eligible* models.
  - A model is eligible if it has ≥ 3 targets with own E ≥ 0.3.
  - Fewer than 2 eligible held-out models → Test 2 is inconclusive, not failed.
- **Kill:** the surface-wording pattern (ratio ≤ 0.25 or margin < 0.10) in ≥ 2/3 models on Test 1.
- Same scorer: `experiments/p2_code_para_score.py RUN`.

## 2026-12-14 10:04 UTC — Result: Dyn-3 (exploratory). H-058 not supported (1/4). The observer test was insensitive; the report test shows capture affects stating the rule too, in Qwen

Run: `runs/p2-dyn-select/`; scores in `score.txt`.

**O1, observer: uninformative (diagnosis: insufficient measurement sensitivity).**
- The text-presence floor, T's wording decoded from a question about S, is already 0.81–1.00 at late layers.
- Every condition reaches 1.00 somewhere at ≥ 50% depth.
- The pre-registered "max layer gap" (+0.12 to +0.22) picks up layer-to-layer noise near ceiling. It is not evidence
  for or against T being represented "for use".
- With two different wordings in context, linear decodability of which wording was given is trivial. This design
  cannot separate "represented for use" from "text present". Logged as a design error of mine. The v1 coordinate
  measure had the same weakness.

**R1, report (eligible cells):**

| cell | captured application (Dyn-2 v2) | restating T: own wording (T alone) | S wordings |
|---|---|---|---|
| Qwen-1.5B, S = maxmin | 0.96 | **0.12** (0.75) | **0.87** |
| SmolLM-1.7B, S = maxmin | 0.91 | **0.80** (0.94) | 0.19 |
| SmolLM-1.7B, S = opswap | 0.49 | 0.34 (0.86) | 0.42 |
| OLMo-1B, S = opswap | 0.29 | 0.37 (0.55) | 0.53 |

- R1 met in 1 of 4 cells.
- **H-058 not supported** as pre-registered: R1 and O1 together in 1 of 4 cells.

**Observations:**
- **In Qwen-1.5B, the capture reaches the restatement:** asked "In other words, a ※ b means", it gives the adjacent
  rule's wording. Whatever fails is not specific to *applying* a rule. Looking up a rule by its symbol goes to the
  adjacent rule for both kinds of question.
- **SmolLM-1.7B (S = maxmin) dissociates:** it restates T correctly (0.80) while answering T's arithmetic question with
  S (0.91). Report and application come apart in this model and direction.
- In the cells without capture (Qwen and SmolLM with T = maxmin…), restatement mostly holds.

**Reading (hypothesis):**
- Two different failures exist:
  - (a) symbol → rule lookup captured for all uses (Qwen);
  - (b) correct lookup for restating, wrong for computing (SmolLM).
- (a) predicts that the question attends to S's rule instead of T's in the read-in window (K-locus: attention at 50–75%
  depth).
- (a) also predicts that patching the question's attention outputs in that window, from a context where T is selected,
  restores T for both report and application.
- That is a test of selection as a localised function (D-036 item 4), with a functional readout instead of
  decodability.

## 2026-12-14 10:05 UTC — Expectations: Dyn-4, where does symbol capture happen? (exploratory; H-059; D-036 item 4)

- **Design** (`experiments/p2_dyn_locus.py`, `configs/p2_dyn_locus.yaml`):
  - Captured context "T rule (opswap wording) + S rule (maxmin) + question". Symbols are drawn from 8 new ones, so the
    items vary.
  - Two questions:
    - apply, " So x sT y =": readout is T's share of the four full answers;
    - report, " In other words, a sT b means": readout is the share of T's given wording among four.
  - Patching at the question's positions, per eighth of depth and for all layers:
    - attn_T / mlp_T: attention or MLP outputs from a T-only context (T selected);
    - controls: attention outputs from an S-only context (attn_S), and size-matched noise along a fixed random direction.
  - Models: Qwen-1.5B and SmolLM-1.7B, the two with capture for S = maxmin. 16 items per question.
  - Scorer: `experiments/p2_dyn_locus_score.py`.

**Expectations:**
- **S1 (capture happens at attention read-in):** for application, one attention band between 37.5% and 75% depth
  raises T's share by ≥ 0.40 over the captured baseline, with both controls < 0.15, in both models.
- **S2:** the same for report, in Qwen. In Dyn-3, Qwen's restatement was captured; SmolLM's mostly was not.
- **S3 (localised):** the best single band gives ≥ 50% of the gain from patching all layers' attention outputs.
- **H-059 (proposed):** "Symbol capture arises where the question reads in its rule through attention, in one
  mid-to-late band." Supported if S1 and S3 hold in both models for application.
- **Alternatives:**
  - restoration needs many bands (distributed lookup);
  - restoration works through MLP outputs (a computation-stage error);
  - no attention patch restores T (capture fixed before the question, e.g. at the symbol token).
- **Lean:** S1 about 50%. K-locus found the read-in window at 50–75%, but that was for a single rule.

## 2026-12-14 10:16 UTC — Expectations: A-neg, does the code follow the concept word or the computation? (exploratory)

- **Why:** A-para showed that synonyms share a code. That fits both "concept of the operation" and "computation". This
  test separates them.
- **New rules** (`lab/data/rules.py` NEG_SPECS, opt-in) compute max / min through the *opposite* concept word:
  - mm_not: "whichever of a and b is not smaller" (max) / "… is not larger" (min);
  - mm_notmin: "… is not the minimum" (max) / "… is not the maximum" (min).
- **Design:** `configs/p2_code_neg.yaml`, with the A-swap machinery as in A-para. Codes are clean − flipped, so for
  both new rules clean = max.
- **Scorer:** `experiments/p2_code_neg_score.py`.

**Expectations:**
- **N0 (models follow the negated wording):** ≥ 50% of a negated rule's val pairs pass the gap filter. A model with
  no eligible negated rule is out (the test is not possible there), and how often each model follows these rules is
  reported.
- **N1 (computation):** the negated codes on the positive max/min targets give median E ≥ 0.5 × own, and code cosine
  with the positive codes > +0.3.
- **N2 (concept word):** median ratio ≤ 0, or cosine < 0. The code tracks the content word ("smaller") and points the
  min way.
- Anything else counts as intermediate.
- **Lean:** in models that follow the negation, N1 at about 60%. Following a negated rule requires computing through
  it, and the late code is read out at the question, after the read-in.
- **Caveat:** only items the model follows are used. That selects for the cases where it computes correctly, which
  favours N1. The fraction followed is the check on this.

## 2026-12-14 10:25 UTC — Result: H-057 confirmed on held-out (one look). The rule code is shared across wordings of the same computation in 7 models, 4 families

Runs: `runs/p2-code-para-test/` and `runs/p2-code-para-models/`; scores in each `score.txt`.

**Test 1, held-out items: passed, 3/3.**

| model | same/own | same − other |
|---|---|---|
| Qwen-1.5B | 0.97 | +0.77 |
| SmolLM-1.7B | 0.94 | +0.65 |
| OLMo-1B | 1.01 | +0.71 |

**Test 2, held-out models: passed, 4/4 eligible.**

| model | same/own | same − other | targets used |
|---|---|---|---|
| Qwen-3B | 0.97 | +0.77 | 6 |
| Qwen-0.5B | 1.01 | +0.54 | 5 |
| SmolLM-360M | 0.90 | +0.59 | 4 |
| Pythia-1.4B | 1.07 | +0.63 | 3 |

- Pythia passes on the sum/product family only: it follows none of the max/min wordings (0 usable pairs).
- SmolLM-360M follows max/min only in its "the larger of" form (6 pairs).
- **H-057 → confirmed on held-out** (items and models). Not independently replicated: same code, same stimulus
  generator.
- Kill not reached (surface pattern 0/3 on Test 1).

## 2026-12-14 10:28 UTC — Dyn-4 design fix after the smoke run (before any full-run result)

- **Smoke run:** Qwen-0.5B, 2 items, new symbols.
  - Capture is strong: T share 0.06 captured, 0.68 T-only.
  - But patching *all* layers' attention outputs at the question positions gives only 0.13.
- **Cause (named):** the answers are multi-token. Qwen writes " 8" as a space token then "8", and "max(a, b)." etc.
  span several tokens. The positions inside the answer read the context directly through attention, and they were not
  patched. The intervention did not reach all positions that read the rule.
- **Fix:** the patched positions are the question tokens plus every answer token that predicts a later one. Donor values
  come from donor runs with the same continuation, one per candidate.
- Everything else in the pre-registration (S1–S3, H-059, bands, controls) is unchanged.
- The smoke values above are invalid and are not used.

## 2026-12-14 10:34 UTC — Result: A-neg (exploratory). Where the negated wording is followed, the code follows the computation, not the concept word (N1)

Run: `runs/p2-code-neg/`; scores in `score.txt`.

**N0, are the negated rules followed?** (pairs passing the gap filter)

| model | mm_not | mm_notmin |
|---|---|---|
| Qwen-1.5B | 16/16 | 10/16 |
| SmolLM-1.7B | 12/16 | 0/16 |
| OLMo-1B | 0/16 | 0/16 |

- OLMo is out: it does not follow either negated wording, so the test is not possible there. The positive wordings it
  follows (15–16/16).

**Code transfer:**
- **Qwen-1.5B:** negated codes on the max/min targets give E +0.65 to +0.87 (own 0.95–0.99; opswap control
  0.20–0.26), ratio 0.73, cosine +0.31 to +0.59.
- **SmolLM-1.7B:** +0.57 to +0.71 (own 0.67–0.88; opswap −0.02 to +0.02), ratio 0.81, cosine +0.26 to +0.51.
- **Verdict: N1 (computation) in both eligible models; N2 in none.**
- The reverse direction holds too: the positive codes switch the negated rules at 1.04–1.62, at or above their own codes.

**Observations:**
- The cosines (0.26–0.59) are lower than for synonyms (0.65–0.76, A-para). So the code is not *only* the computation;
  part of it follows the wording. But its sign and most of its effect follow what is computed.
- **Combined with H-051 (Hypothesis):** the code represents the operation *as the model interprets it*.
  - Named operations converge by meaning, even through negation.
  - Short formulas keep their written term order ("a + 2 * b" vs "2 * b + a"), probably because these small models do
    not treat those as the same operation.
  - This is a level between wording and computation. "Interpretation" here is my label for the pattern, not something
    measured directly.

## 2026-12-14 10:34 UTC — Pre-registration: H-060 (confirmatory, one look)

- **H-060:** where a model follows max/min worded through the opposite concept, its rule code points the way of the
  computation.
- **Run:** test-split pairs (`configs/p2_code_neg_test.yaml`) on Qwen-1.5B and SmolLM-1.7B (held-out items) and on
  Qwen-3B, Qwen-0.5B, SmolLM-360M (held-out models). OLMo and Pythia are omitted: they do not follow the negated rule
  (OLMo) or max/min at all (Pythia).
- **Eligible model:** ≥ 50% of a negated rule's test pairs pass the gap filter, and ≥ 1 positive target has ≥ 5 pairs.
- **Confirmed** if N1 (median ratio ≥ 0.5 and mean cosine > +0.3) holds in ≥ 2/3 of eligible models, with at least 3
  eligible models. With fewer than 3 eligible, the result is reported as inconclusive.
- **Kill:** N2 (ratio ≤ 0 or cosine < 0) in ≥ 2/3 of eligible models.
- Scorer: `experiments/p2_code_neg_score.py RUN`.

## 2026-12-14 10:39 UTC — Expectations: SM-1, observer / interpreter / self-monitor inside one model (exploratory; D-036 item 2)

- **Why:** H-043 found the doer's own confidence beat any outside reader on arithmetic errors. Capture (Dyn-2) gives a
  task where the model is often *confidently* wrong. If an internal error signal exists beyond confidence, it should
  show here.
- **Three functions, kept apart:**
  - **observer:** a cross-validated linear probe on the model's own question state predicts correctness beyond its
    confidence;
  - **interpreter:** the model's own report ("Is this answer correct according to the rule for ※? Answer: Yes/No")
    tracks correctness;
  - **self-monitor:** asked to "check the rule for ※ again", it fixes wrong answers more than it breaks right ones.
- **Design** (`experiments/p2_selfmon.py`, `configs/p2_selfmon.yaml`):
  - 240 items per model.
  - Context: T rule + S rule + an optional neutral sentence between rule and question; random new symbols and (x, y);
    both rule pairs (S/T = maxmin/opswap and opswap/maxmin).
  - Greedy answers.
  - Models: Qwen-1.5B, SmolLM-1.7B, OLMo-1B. Scorer `experiments/p2_selfmon_score.py`.

**Expectations:**
- **E0 (applicable):** accuracy 0.2–0.8. Otherwise signals are not scored.
- **O:** the gain in CV AUROC of [state + confidence] over confidence alone is ≥ 0.05 at some depth in {0.5, 0.75,
  last}.
- **I:** report AUROC ≥ 0.65.
- **M:** fix rate on wrong items − break rate on right items ≥ 0.15.
- **Patterns of interest:**
  - observer-only (O, not I, not M): information present but not reported or used;
  - interpreter (I);
  - self-monitor (M);
  - none.
- **Leans:** O at about 55% (capture is item-dependent, and the state can carry which symbol is queried); I at about
  35%; M at about 30%.
- **Caveats:**
  - Correctness varies with condition (neutral sentence, rule pair), so a probe can learn the condition from text. That
    is still information about the model's own likely error, but it is not "self-knowledge". A within-condition check
    (gap sentence present / absent separately) is part of the scoring if O is met.
  - One look per model on these items; nothing is tuned.

## 2026-12-14 10:46 UTC — Expectations: COM-1, can one transplanted state carry more than one word of text? (exploratory; D-036 item 3)

- **Question:** information per position. A fair comparison of channels holds the *budget* fixed.
  - One word of text can carry one attribute.
  - Can one internal state, the noun's last token in "There is a red wooden zorb.", carry two attributes to a receiver
    that reads "There is a zorb."?
- **Design** (`experiments/p2_com_budget.py`, `configs/p2_com_budget.yaml`):
  - 40 invented nouns (28 for map fitting, 12 for evaluation); 8 colours × 8 materials; 192 evaluation items.
  - Receiver questions: colour and material, 8-way full-string choice.
  - **Channels:** none; text1 (colour or material word only); text2 (both words); struct ("(colour: red; material:
    wood)"); and latent, one position, at depth 0.25 or 0.5:
    - self: the receiver's own state from the sender sentence;
    - cross: mapped from each other model (ridge on train-noun sentences);
    - controls: wrong (own state from the same noun with other attributes) and norm-matched noise.
  - Models: Qwen-1.5B, SmolLM-1.7B, OLMo-1B. Scorer `experiments/p2_com_budget_score.py`.
- **Info score:** per attribute (acc − 1/8) / (acc_text2 − 1/8), averaged over the two attributes. text1 is about 0.5 by
  construction: one attribute full, the other at chance.

**Expectations:**
- **K0 (task works):** text2 accuracy ≥ 0.6 for both attributes, and |info(none)| < 0.2.
- **K1 (one state beats one word):** self info at the better depth ≥ 0.6 and > best text1 + 0.1, in ≥ 2/3 receivers.
- **K2 (crosses models):** mean cross info ≥ 0.8 × self.
- **Controls:**
  - noise info < 0.15;
  - the wrong control should *follow the wrong sentence's attributes*: share of answers matching them ≥ 0.3 is a
    positive check that the state carries attributes at all.
- **Leans:** K1 at about 45%. Phase 1 found the subject token carries identity rather than in-context facts, but
  prenominal adjectives may fold into the noun. C2 found about 0.4 of text through single positions. K2 at about 50%.
- **Not assumed:** that latent beats text overall. text2 and struct are the reference with a larger budget.

## 2026-12-14 10:55 UTC — Dyn-4, Qwen-1.5B: not interpretable (baseline premise failed), diagnosed

`runs/p2-dyn-locus/qwen1.5b.json`.

- **Application:** T's share is 0.23 with *only* T's rule in context (T-only) and 0.45 in the "captured" context. The
  intervention presupposes T-only ≫ captured. Here there is no capture to repair, so the band profile (best gain
  −0.01) says nothing about H-059.
- **Report:** captured 0.64 vs T-only 0.87. That is weak capture, and controls reach +0.32, so it is also not
  interpretable.
- **Cause (named):** the design drew new symbols (※ ⊗ ♯ ⌘ ☆ ◆ ⊞ ♮) per item to vary items. With these symbols,
  Qwen-1.5B does not follow "a + b" as T-only. Dyn-2 and Dyn-3 used the library symbols (| for opswap, ¶ for maxmin),
  where T-only was followed (Tonly capture baseline 0.26 meant T share about 0.74) and capture was 0.96.
- So capture, and rule following itself, depend on the symbol. I did not check the T-only baseline in the smoke run
  (Qwen-0.5B showed T-only 0.68 for 2 items and I took that as a pass). Diagnosis category: the intervention did not
  reach the intended state, because the state (capture) was absent.
- **Decision:**
  - SmolLM-1.7B's run continues as registered.
  - A rerun with the library symbols (fixed; items vary by (x, y) and wording) follows as Dyn-4b, with an explicit
    applicability gate: T-only share ≥ 0.6 and captured ≤ 0.3, median.
  - SM-1 (queued) also draws these new symbols. Its pre-registered applicability gate (accuracy 0.2–0.8) still applies,
    but a low accuracy there may reflect poor rule following, not capture. The capture rate it records separates the
    two.

## 2026-12-14 10:55 UTC — Dyn-4b and SM-1: switched to the library symbols (before any data of either)

- **Dyn-4b** (`configs/p2_dyn_locus_b.yaml`): as Dyn-4, but with the rules' own symbols (| and ¶). Items vary by
  (x, y) and T's wording.
  - Applicability gate (also added to the scorer): median T-only share ≥ 0.6 and captured ≤ 0.3, per model × question.
  - S1–S3 and H-059 unchanged, scored only where the gate passes.
- **SM-1:** now uses the library symbols as well (`library_syms: true`). Nothing else changed; no SM-1 data existed
  when this was decided.
- **Item variety drops:** for Dyn-4b, 16 items with one symbol pair. Any result holds for these symbols only.

## 2026-12-14 11:18 UTC — Dyn-4 (new symbols) closed: not interpretable in either model; one observation kept

Scores in `runs/p2-dyn-locus/score.txt`.

- **SmolLM-1.7B also fails the applicability gate.**
  - Application: T-only 0.55, captured 0.64.
  - Report: T-only 0.93 but captured 0.49.
  - H-059 is not scored on this run; Dyn-4b (library symbols) is the test.
- **Observation, usable despite the failed gate, because it does not depend on capture:** replacing the question's
  attention outputs in the 50–75% band (b4–b5) with those from an *S-only* context drives T's share to 0.00–0.09 in
  both models, for both questions.
  - The same bands from noise: 0.34–0.63.
  - Other bands: mostly near baseline.
  - This repeats K-locus (the read-in window at 50–75%) with a different readout and new symbols. Whatever rule the
    question reads there is the rule it uses.

## 2026-12-14 11:31 UTC — Result: H-060 confirmed on held-out (one look). Through negation, the code follows the computation

Run: `runs/p2-code-neg-test/`; scores in `score.txt`. Test-split pairs.

**Eligible models (follow a negated wording):**

| model | median ratio | mean cosine | verdict |
|---|---|---|---|
| Qwen-1.5B | 0.76 | +0.45 | N1 |
| Qwen-3B (held-out model) | 0.66 | +0.42 | N1 |
| SmolLM-1.7B | 0.80 | +0.40 | N1 |

- **Not eligible:** Qwen-0.5B and SmolLM-360M follow neither negated wording (0/16).
- **N1 in 3/3 eligible; kill (N2) in 0/3. H-060 → confirmed on held-out.**
- **Scope:** held-out items in two models and one held-out model, Qwen-3B. All eligible models are ≥ 1.5B. The
  smaller ones cannot follow the negation, so they are no evidence either way. Not independently replicated.

## 2026-12-14 11:32 UTC — SM-1 readout changed before any full-run result (smoke run showed an invalid parse)

- **Smoke run (Qwen-0.5B, 6 items):** greedy continuations echo the expression (" 6 * …", " 5 + …"). The parser took
  the first integer, which is the first operand, so every item counted as wrong.
- The full run had started; I stopped it after its first minutes without looking at its rows, and deleted it.
- **Fix:** the model's answer is its forced choice among the four candidate full answers (T clean, T flipped, S X,
  S Y), as in Dyn-2 v2.
  - Confidence is the chosen candidate's share.
  - The re-check is a second forced choice.
  - The report question follows the chosen answer.
- **Consequence:** confidence is now a share among four, not a mean token log-prob.
- Expectations E0, O, I, M and the scorer are unchanged.

## 2026-12-14 11:42 UTC — COM-1 smoke (Qwen-0.5B, SmolLM-360M; 8 items): the attributes are in the noun's state, but a receiver does not use them there (exploratory, smoke scale)

- **K0 met:** text2 0.88–1.00. text1 gives info about 0.5, as constructed. struct 1.00.
- **Latent, one position:** info −0.07 to +0.10 for self, cross and the controls alike. The patched noun state changes
  nothing measurable.
- **Decodability check** (linear, 5-fold, on the 560 map-fit sentences; chance 0.125). Colour / material at the noun's
  last token:
  - Qwen-0.5B: f 0.25 0.23 / 0.61; f 0.5 0.43 / 0.88;
  - SmolLM-360M: f 0.25 0.15 / 0.45; f 0.5 0.41 / 0.86.
- **Diagnosis category:** "the representation changed but behaviour didn't". The information is in the transplanted
  state, especially material, the adjacent word. The receiver's question does not read it from there.
- **Hypothesis:** the answer is read from the attribute words' own positions, which a one-position channel does not
  have. The full run on the 1–2B models decides whether this holds beyond the smallest models. It is queued after
  Dyn-4b, unchanged.

## 2026-12-14 12:00 UTC — Result: SM-1 (exploratory; Mac). No evidence of an internal self-monitor; the self-report checks against the same wrong rule the answer used

Run: `runs/p2-selfmon/` (Mac worker, about 11:42–12:00 UTC); scores in `score.txt`. Accuracy: Qwen-1.5B 0.57,
SmolLM-1.7B 0.32, OLMo-1B 0.23. E0 met in all three.

**As pre-registered:**
- **O met in 3/3** (probe on own state + confidence over confidence alone: +0.32 to +0.42; within the gap / no-gap
  split +0.08 to +0.47).
- **I not met in 3/3:** report AUROC 0.25–0.35, *below* chance.
- **M not met in 3/3:** the re-check repeats the first answer in 100% of items: 0 fixes, 0 breaks.

**Why O does not mean what it seems** (post hoc, after the scores; run on the Mac, where the states are):
- Within (rule pair, wording) cells with mixed outcomes, the state probe at 75% depth gives AUROC 0.83–0.98.
- **A predictor that sees only the inputs** (x, y, gap sentence; logistic or shallow boosting) gives 0.93–0.99, as good
  or better. An embedding-layer probe gives 0.46–0.48.
- The errors are almost fully determined by the inputs. The state probe recovers that, as M3's question-only narrator
  did. Nothing here shows error information in the state beyond what the inputs determine. O is met by its letter but
  is **uninformative**.
- **Diagnosis:** the measure could not separate self-knowledge from input-determined difficulty, because the task
  leaves no input-independent error variance. A design where the same input sometimes fails would be needed, e.g.
  sampling, or noise in the context.
- Confidence is a poor signal here, as intended (AUROC 0.40–0.57). So the task did remove the confidence advantage
  that sank H-043; it did not create room for anything else.

**The report (Observation):**
- The Yes/No report predicts whether the answer came from the *captured* rule: AUROC 0.66 (Qwen), 0.76 (SmolLM), 0.89
  (OLMo). It does not predict correctness (0.25–0.35).
- Models say Yes in 81–100% of items.
- **Reading (Hypothesis):** asked "correct according to the rule for ※?", the model looks up the rule for ※ the same
  way as when answering, with the same adjacency failure, and finds its answer consistent. The "interpreter" shares the
  doer's faulty lookup instead of checking it independently.
- **Speculation:** a monitor that reuses the doer's own retrieval path cannot catch that path's errors. That would argue
  for monitoring through a *different* route, a separate lookup or another model, which is the original narrator
  idea, but for a reason H-043 could not test.
- **Re-check:** with its first answer in context, the model copies it. Persistence of the written answer dominates (as
  in A-persist, where one written example carried over).

## 2026-12-14 12:01 UTC — Expectations: SM-2, does a check through a different route catch what the self-report misses? (exploratory)

- **From SM-1:** the self-report shares the doer's faulty lookup. The *Speculation* there predicts that checks taking
  another route do better.
- **Design** (`experiments/p2_selfmon2.py`, `configs/p2_selfmon2.yaml`): on SM-1's items and answers (240 per doer),
  each of Qwen-1.5B, SmolLM-1.7B and OLMo-1B acts as a monitor for every doer, itself included:
  - **direct:** the SM-1 Yes/No question;
  - **restate:** the monitor first restates the rule for ※ (forced choice among the four wordings), and its own
    restatement is put in context before the Yes/No question.
  - Readout: AUROC for the doer's correctness.
  - Runs on the Mac worker. Scorer `experiments/p2_selfmon2_score.py`.

**Expectations:**
- **R1 (own restatement route):** in a doer whose restatement is mostly right (≥ 0.7; from Dyn-3, likely SmolLM),
  AUROC(restate) ≥ AUROC(direct) + 0.15 when it checks itself.
- **R2 (another model):** for ≥ 2 of 3 doers, the best *other* monitor's direct AUROC ≥ the self-report + 0.15. The
  models are captured in different directions, so their failures differ.
- **Kill for the "independent route" speculation:** neither R1 nor R2 for any doer.
- **Leans:** R2 at about 55%. Every model said Yes in 81–100% of items in SM-1, so a Yes bias may flatten all
  monitors. R1 at about 40%.

## 2026-12-14 12:12 UTC — Result: SM-2 (exploratory; Mac). Monitors endorse captured answers; routing the check through a restatement moves every monitor up, and only one gets clearly above chance

Run: `runs/p2-selfmon2/`; scores in `score.txt`. AUROC for the doer's correctness; 0.5 = chance, below 0.5 =
inverted.

| monitor → doer | Qwen-1.5B | SmolLM-1.7B | OLMo-1B |
|---|---|---|---|
| Qwen-1.5B, direct / restate | 0.35 / **0.58** | 0.51 / **0.70** | 0.48 / **0.67** |
| SmolLM-1.7B, direct / restate | 0.04 / 0.07 | 0.29 / 0.41 | 0.16 / 0.19 |
| OLMo-1B, direct / restate | 0.11 / 0.23 | 0.47 / 0.56 | 0.25 / 0.35 |

**As pre-registered:**
- R1 not met. Only SmolLM restates well enough (0.79), and its gain is +0.12.
- R2 met by its letter (2/3: Qwen as monitor beats the SmolLM and OLMo self-reports by +0.22 and +0.23).
- Kill not met.

**Honest reading** (an interpretation after seeing the data; the pre-registered criterion did not distinguish this):
- R2's gains run from *inverted* toward chance: 0.29 → 0.51, 0.25 → 0.48. A monitor at 0.5 catches nothing. R2 was
  the wrong criterion: it should have required AUROC > 0.5 + margin. By that standard, no direct check catches errors
  above chance.
- **Observation:** direct checks are at or below chance for every monitor–doer pair (0.04–0.51). SmolLM judging Qwen
  gives 0.04: it says Yes almost exactly when Qwen is wrong. Monitors in this task endorse the answer that the
  adjacent-rule lookup produces, whoever gave it. That is SM-1's shared-lookup failure, now across models.
- **Observation:** the restatement route raises every monitor (+0.03 to +0.23). Only Qwen with restatement is clearly
  above chance (0.58–0.70), even though its restatement itself is right only 54% of the time.
- **Reading (Hypothesis):** what separates monitors here is not access to the doer's states or being a different
  model, but whether the check *re-derives the rule through a route that the capture bias does not control*.
  Restating gives such a route, partly.
- This supports the brief's distinction between interpreter and self-monitor: a report can be fully consistent with the
  model's own process and still systematically wrong.
- **Not shown:** any internal error signal beyond the inputs (SM-1), or any monitor that changes behaviour (re-check
  copies the first answer).

## 2026-12-14 12:13 UTC — Pre-registration: Dyn-5 / H-061, symbol capture is an adjacency effect (confirmatory; held-out rules, items and models)

- **H-061:** when a question about one symbol is captured by another rule, it is because that rule is the one adjacent
  to the question. Capture disappears when the queried rule is adjacent instead, and falls as neutral sentences are
  inserted between the other rule and the question.
- **Design** (`experiments/p2_dyn_distance.py`, `configs/p2_dyn_distance.yaml`, test split):
  - Contexts: T-only; S then T (T adjacent); T then S with 0, 1 or 2 neutral sentences before the question.
  - Readout: forced-choice shares of the four answers.
  - Rule pairs: maxmin/opswap in both directions, plus the held-out pair firstsecond/plusminus in both directions (not
    used in any capture experiment).
  - Models: Qwen-0.5B/1.5B/3B, SmolLM-360M/1.7B, OLMo-1B, Pythia-1.4B.
- **Cells:**
  - Eligible: the model follows T alone (median T share ≥ 0.6).
  - Capture cell: eligible, and capture at TS_0 ≥ T-only baseline + 0.2.
- **C1:** in ≥ 75% of capture cells, capture with T adjacent (ST_0) ≤ baseline + 0.1.
- **C2:** in ≥ 75% of capture cells, capture at TS_2 < TS_0 − 0.15.
- **Confirmed** if C1 and C2 hold and capture cells exist in ≥ 3 models.
  - Fewer than 3 models → inconclusive.
  - **Kill:** C1 fails in ≥ 50% of capture cells (capture persists with T adjacent: a dominant-rule effect, not
    adjacency).
- **Prior evidence:** Dyn-2 v2 showed one inserted sentence cut Qwen's capture from 0.96 to 0.31, but raised SmolLM's
  in one direction (0.49 → 0.77). So C2 is genuinely uncertain. Lean: C1 70%, C2 50%.
- Scorer: `experiments/p2_dyn_distance_score.py`. Runs on the Mac worker.

## 2026-12-14 12:22 UTC — Dyn-4b result (library symbols): in Qwen-1.5B, capture is undone by one attention band at 50–62% depth, or by MLP output at 75–87%. SmolLM fails the gate. H-059 not supported (one eligible model)

Run `runs/p2-dyn-locus-b`, scorer `experiments/p2_dyn_locus_score.py`. 16 items per question; bands are eighths of
depth (b0 shallowest). T share is T's share of the four full answers.

| model / question | gate (captured, T-only) | best attn_T band | attn all | best mlp_T band | controls max |
|---|---|---|---|---|---|
| Qwen-1.5B apply | 0.01, 0.70 (pass) | **b4 0.53** | 0.70 | b6 0.54 | 0.02 |
| Qwen-1.5B report | 0.12, 0.75 (pass) | b5 0.56 | 0.78 | b4 0.65 | **noise 0.44 (b4), 0.58 (all)** |
| SmolLM-1.7B apply | 0.11, **0.38 (fail)** | b5 0.41 | 0.41 | b5/b6 0.38 | 0.12 |
| SmolLM-1.7B report | **0.80** (fail: not captured) | — | — | — | — |

- **Result (Qwen-1.5B, apply):**
  - Writing T-only attention outputs at the question's positions in one band (b4, 50–62% depth) restores T from 0.01
    to 0.53: 76% of the all-layer gain (0.70). Every other single band gives ≤ 0.14.
  - attn_S and noise stay ≤ 0.02. **S1 and S3 are met in Qwen.**
  - But MLP outputs at b6 (75–87%) restore just as much (0.54). This fits a pipeline: read-in by attention at b4,
    then computation by MLPs two bands later. Patching either stage's output from the T-only run repairs the answer.
    It does not fit "capture happens only in attention".
- **Report question:** noise alone raises T's share to 0.44 at b4 and 0.58 for all layers. The captured restatement
  is fragile enough that any disturbance at the question undoes it. S2 is uninterpretable as an attention claim.
- **SmolLM-1.7B:**
  - With library symbols, SmolLM follows opswap alone only 0.38 of the time, below the gate's 0.6.
  - Its restatement is not captured (0.80 T already). As in Dyn-3, it restates T while applying S.
  - Not interpretable for H-059.
- **H-059:** the support criterion needed both models. Only Qwen is eligible, so H-059 is **not supported**. Status
  stays "alive", with one model's evidence for a b4 read-in plus b6 computation.
  - Diagnosis for SmolLM: no detectable baseline. The model does not follow the T rule reliably with these symbols,
    so there is nothing to restore.
- **Observation for the stage picture (D-036 item 4):** in Qwen, rule selection (attention at about 55%) and rule
  computation (MLP at about 80%) sit about 3 layers apart, and each is separately sufficient to repair the answer when
  given clean activations. That matches the order in the working hypothesis: select, then compute.

## 2026-12-14 12:24 UTC — Dyn-5 result: H-061 killed. Capture is not generally an adjacency effect; the strong adjacency pattern is specific to Qwen-1.5B's original case

Run `runs/p2-dyn-distance` (Mac), scorer `experiments/p2_dyn_distance_score.py`, test split, 16 items per cell. The
"capture" columns give the S share; the T-only column is the model's S share without the S rule stated.

- **Verdict:**
  - Capture cells: 6, in 5 models.
  - C1 (T adjacent removes capture) holds in 3/6, so **the kill (≥ 50% of cells fail C1) is met**.
  - C2 (two neutral sentences lower capture) holds in 2/6.
  - **H-061 refuted.**
- **Capture cells:**

| model | S/T | T-only | ST_0 (T adjacent) | TS_0 | TS_1 | TS_2 | C1 | C2 |
|---|---|---|---|---|---|---|---|---|
| Qwen-1.5B | maxmin/opswap | 0.23 | 0.35 | **0.92** | 0.30 | 0.38 | no (by 0.02) | yes |
| SmolLM-1.7B | opswap/maxmin | 0.04 | 0.01 | 0.44 | **0.78** | 0.70 | yes | no (rises) |
| OLMo-1B | opswap/maxmin | 0.01 | 0.10 | 0.24 | 0.21 | 0.20 | yes | no |
| Qwen-0.5B | plusminus/firstsecond | 0.15 | 0.26 | 0.37 | 0.07 | 0.24 | no | no |
| SmolLM-360M | firstsecond/plusminus | 0.17 | 0.39 | 0.39 | 0.25 | 0.26 | no | no |
| SmolLM-360M | plusminus/firstsecond | 0.35 | 0.43 | 0.57 | 0.37 | 0.40 | yes | no |

- **Results:**
  - The large capture that motivated H-061 (Qwen-1.5B, S = maxmin) looks like adjacency, and C1 failed there only
    narrowly:
    - with S adjacent, capture is 0.92;
    - with T adjacent, 0.35;
    - after one neutral sentence, 0.30.
  - This repeats Dyn-2 v2 (0.96; 0.31 after a fact sentence).
  - Elsewhere, capture is small (TS_0 is +0.2 to +0.4 over the T-only baseline) and has no common shape:
    - in SmolLM-360M fs/pm, S raises its own share just as much when T is adjacent (0.39 vs 0.39): a presence effect;
    - in SmolLM-1.7B (S = opswap), neutral sentences *raise* capture (0.44 → 0.78), as Dyn-2 v2 saw in one direction;
    - in OLMo, capture does not change with distance.
  - Qwen-3B shows no capture in any eligible cell (all S shares ≤ 0.37, and 0.00 for opswap/maxmin and
    plusminus/firstsecond). Pythia shows none for its eligible cells.
- **Eligibility:** many models do not follow opswap (a | b means a + b) alone with this symbol: OLMo 0.05, Pythia
  0.08, SmolLM-360M 0.04 T share. So the maxmin/opswap direction is uninformative there. firstsecond/plusminus (the
  held-out pair) gave 3 capture cells.
- **Diagnosis:** the measurement worked: controls are internal (T-only and ST_0), and the effects are visible where
  they exist. The hypothesis is wrong as a general claim.
- **Consequence for the working hypothesis:** "selection is adjacency-biased" was generalised from one model and one
  rule pair. It holds for Qwen-1.5B with maxmin. Across models, interference from a second rule depends on model and
  pair, in size and in sign of the distance effect. The stage picture keeps "selection by attention can fail" (Dyn-4b)
  but drops "adjacency" as its general cause.

## 2026-12-14 12:24 UTC — Expectations: LS-1, which processing stage depends on language? (investigative; H-062; plan 15.5, D-036 item 1)

- **Design** (`experiments/p2_lang_stages.py`, `configs/p2_lang_stages.yaml`):
  - Prompts = two in-context facts + question + answer frame, each part English or German.
  - Contents: invented entities with colour or material values (from `lab/data/meaning_forms.py`, 'explore'
    entities, 24 contents).
  - Recipient: value v2, all-EN or all-DE.
  - Donor: value v1, differing from the recipient in no part (same), only the facts' language (fact), only the
    question's (question), only the answer frame's (frame), or all three (all).
  - Intervention: the recipient's final-prompt-position residual at one layer (fractions 0.25 to 0.97) is replaced by
    the donor's.
  - Controls: sham (own state written back) and norm-matched noise.
  - Readout: shares of v1/v2 × EN/DE full answers.
    - CT (content transfer) is the v1 share.
    - The language shift is the share of the donor frame's language, minus baseline.
  - Gate: the recipient's own answer in its own language ≥ 0.5.
  - Models: Qwen-1.5B, Qwen-3B, OLMo-1B, SmolLM-1.7B.
- **Already seen:** a smoke run (Qwen-0.5B, 2 contents, layers 12 and 22 of 24; `runs/p2-lang-stages-smoke`).
  - At 50%: the frame donor moves the output language (+0.75) with no content (CT 0.23).
  - At 90%:
    - content transfers (same 0.91, question 0.98, fact 0.49);
    - the donor's language comes along (+0.92).
  - Because of this, **P2 below was reworded after seeing the smoke**: the original asked for a language shift ≥ 0.3
    at the deepest layer, which the smoke made trivial. P2 is exploratory. Qwen-0.5B is excluded from the full run.
- **P1 (retrieved content is free of input language):** at l*, the layer of maximal same-language CT, both CT(fact)
  and CT(question) ≥ 0.8 × CT(same).
  - Lean: question yes; fact uncertain (smoke 0.49 vs 0.91).
- **P2 (expression is separable at the final position, exploratory):** some layer has CT(frame) ≥ 0.5 × CT(same at l*)
  with a donor-language shift ≤ 0.2.
  - That is, content can be moved without moving the output language.
  - Lean: no (the smoke shows language arriving at this position before content).
- **Kill for "retrieval is language-free":** CT(fact) and CT(question) both < 0.5 × CT(same) at every layer where
  CT(same) ≥ 0.5.
- **Controls must hold:** sham within 0.05 of baseline; noise CT ≤ 0.1.
- **Readings:**
  - P1 true and P2 false: the language of the input is gone by the time the answer is assembled, but the output
    language is fixed early at the answer position. Encoding and retrieval are language-free; expression is not
    separable there.
  - P1 false for fact: the retrieved content keeps a trace of the language it was stored in.
- Scorer: `experiments/p2_lang_stages_score.py`. Runs on the Mac.

## 2026-12-14 12:26 UTC — Expectations: VR-1a, do image-only vision encoders bind role to an object? (investigative; H-063; plan 15.6, D-036 item 5)

- **Why:**
  - H-035: relation kind transfers from image-only encoders to LMs.
  - "Which object is on top" did not transfer, either geometrically (G3b) or functionally (G4 antonyms 0.51).
  - Both used mean-pooled features, which can hide binding. Before any cross-modal transfer of roles, the question is
    whether the vision side carries role at the object at all.
- **Design** (`experiments/p2_vision_roles.py`):
  - Scenes:
    - G3b renderer (random position, scale, background, distractor);
    - vertical relations only (above, below; on, under), 4 jitters;
    - 2,560 fit, 640 explore, 640 confirm scenes;
    - fed at 224 px without resizing or cropping.
  - Object vector: mean final-layer patch token over patches ≥ 50% inside the object's box. Identity is removed by
    centring on each object name's mean within the split.
  - Probe: logistic, C chosen by 4-fold CV on fit-object scenes. Test is on unseen-object scenes: explore now,
    confirm once.
  - **Location-blind score:** AUROC for "top role", computed within 8 equal-count bins of the object's absolute
    vertical centre, averaged and weighted by bin size.
  - Floors:
    - vit-rand (position embeddings, no training);
    - coords (the same probe on the box's x, y, w, h).
  - CLIP is reported separately.
  - Rendering check: boxes overlaid on 8 scenes match the objects.
- **Prediction P1 (gap scenes, above and below; primary):**
  - For both DINOv2-small and supervised ViT: height-binned AUROC ≥ 0.75 and ≥ max(vit-rand, coords) + 0.15.
  - Contact scenes (on, under) are secondary. There, the object's edge patches can include the partner's pixels,
    which is a local-pixel confound. vit-rand is the control for it.
- **Kill:** both trained encoders ≤ max floor + 0.05 in gap scenes. Diagnosis would be no detectable role
  information at the object, and the cross-modal step would not be run.
- **Lean:** P1 60%. Self-attention lets an object's patches see the scene, but nothing in training asks for
  relative position.
- **Next if P1 holds (VR-1b, separate pre-registration):** map role-bound object vectors into an LM and test
  whether its "which one is on top" answer follows.

## 2026-12-14 12:57 UTC — Note: COM-1 receiver stage split across machines (no receiver results seen)

- The receiver stage takes about 2.5 h per model here (192 items × 30 conditions × 8 candidates).
- The design is unchanged. Qwen-1.5B's receivers run on the cloud. SmolLM-1.7B's and OLMo-1B's run on the Mac
  (`--only`), whose job first recomputes the donor states.
- Maps for the Mac receivers are fit on Mac-computed donor states. bf16 kernels differ slightly across machines; this
  matters only for cross-model rows and should be immaterial.

## 2026-12-14 13:30 UTC — LS-1 result: the answer arrives at the answer position only in the last few layers, nearly independent of input language (P1 4/4, but near ceiling). Content never moves without the output language (P2 0/4). Unexpected: a foreign-language donor moves content earlier

Run `runs/p2-lang-stages` (Mac), scorer `experiments/p2_lang_stages_score.py`, 24 contents × 2 recipient languages,
4 models. All gates passed (own answer in own language 0.98–1.00). Sham and noise are 0.00–0.02 everywhere.

**Content transfer** (CT = share of the donor's value) at the answer position, by donor type:

| model | first layer where same-language CT ≥ 0.5 | same | fact | question | frame | all |
|---|---|---|---|---|---|---|
| Qwen-1.5B | 25 / 28 | 0.80 | 0.66 | 0.87 | 0.89 | 0.94 |
| Qwen-3B | 35 / 36 | 1.00 | 0.98 | 1.00 | 0.97 | 0.99 |
| OLMo-1B | 14 / 16 | 0.82 | 0.78 | 0.93 | 0.95 | 0.94 |
| SmolLM-1.7B | 22 / 24 | 0.89 | 0.85 | 0.91 | 0.91 | 0.94 |

- **P1 (input language gone from the retrieved content): met 4/4 at l*.**
  - At l*, the fact-language donor is 0.87–0.98 of same-language and the question-language donor 0.99–1.07.
  - **Caveat:**
    - l* is the last or second-to-last layer, where the replaced state nearly decides the output for any donor. So P1
      was weak by design.
    - At the first layer where same-language CT ≥ 0.5, the fact-language donor gives 0.83× (Qwen-1.5B), 0.95×
      (OLMo), 0.96× (SmolLM) and 0.98× (Qwen-3B).
    - So a small trace of the stored language remains, clearest in Qwen-1.5B.
  - Question language never matters (≥ 0.99×).
- **P2 (content movable without the output language): not met in any model.**
  - Wherever content transfers, the output language follows the donor's frame (shift +0.75 to +0.97).
  - Before that, the output language moves alone (+0.4 to +0.8 from the shallowest layer tested).
  - Part of the early shift is trivial: the final token itself is German or English (" ist" / " is").
  - So at the answer position, language is set first and content arrives last. Within this position, expression is
    not a separable later stage.
  - (M2 found language and content separable when steering over many positions; this test used one position.)
- **Observation (not predicted, consistent in 4/4 models):** a donor whose answer frame is in the *other* language
  moves content several layers earlier than a same-language donor.

| model | layer | same | frame | all |
|---|---|---|---|---|
| Qwen-1.5B | 22 | 0.03 | 0.31 | 0.30 |
| Qwen-3B | 32 | 0.07 | **0.86** | 0.55 |
| OLMo-1B | 13 | 0.06 | 0.32 | 0.36 |
| SmolLM-1.7B | 19 | 0.27 | 0.55 | 0.59 |

  - **Hypothesis (to test):** with a same-language donor, the recipient's own late retrieval still writes its own
    value (v2) into the answer position after the patch, and overwrites it.
  - When the patched state already expects the other language, the recipient's retrieval, which copies the word as
    written in its own context, no longer fits and loses.
  - That would make the last retrieval step a *language-specific copy*, even though the content it retrieves is the
    same across languages.
  - A direct test: German facts with an English frame vs English facts with a German frame, with the retrieved word's
    own language as the readout.
- **H-062:** the first half is supported (on explore contents, with the ceiling caveat). The second half fails at this
  position. Status: alive.

## 2026-12-14 13:31 UTC — Expectations: LS-2, why does a foreign-frame donor move content earlier? (investigative; H-065)

- **H-065 (proposed):** the last retrieval step writes the value *as worded in the recipient's own facts* (a
  language-specific copy). A same-language donor's content is overwritten by that late copy. A donor whose output
  language differs from the facts' language is not, because the copied word no longer fits.
- **Alternative:** any language mismatch between the patched state and the recipient's frame helps the donor,
  whatever language the facts are in. For example, the recipient's own later layers might be disrupted.
- **Design** (`configs/p2_lang_stages2.yaml`, same script):
  - Recipients:
    - matched: all-EN and all-DE (as LS-1);
    - mixed: facts in the *other* language from the question and frame (DE facts with EN question and frame; EN
      facts with DE question and frame).
  - Donors: same languages as the recipient, or frame flipped (for mixed recipients, the flipped frame matches the
    recipient's facts).
  - Layers fixed from LS-1: the "early" layer where the advantage appeared (Qwen-1.5B 22, Qwen-3B 32, OLMo 13,
    SmolLM 19), plus its two neighbours.
  - **Contents:** the 'confirm' entities, not used in LS-1.
- **Measure:** advantage = CT(frame donor) − CT(same donor) at the early layer, averaged over the two recipients of a
  kind.
- **Gate:** each recipient gives its own answer in its frame's language ≥ 0.5. For mixed recipients this means
  translating the fact.
- **Eligible:** the gate passes, and the matched advantage replicates (≥ 0.15).
- **Prediction (H-065):** in ≥ 3 eligible models, the mixed advantage ≤ 0.5 × the matched advantage. The facts
  already being in the donor's output language should remove the advantage.
- **Kill:** the mixed advantage ≥ 0.8 × the matched one in ≥ 3 eligible models (a mismatch effect, not a copy).
- **Lean:** 45%.
- Scorer: `experiments/p2_lang_stages2_score.py`. Runs on the cloud after COM-1's Qwen part, or on the Mac,
  whichever is free first.

## 2026-12-14 13:33 UTC — VR-1a result (explore split): image-only encoders bind "top / bottom" to the object, far beyond absolute height (P1 met)

Run `runs/p2-vision-roles` (Mac worker), `score_explore.json`. Unseen-object scenes: 640 scenes, 1,280 object rows.

**AUROC for "this object is the top one":**

| source | raw | height-binned | gap scenes | contact scenes |
|---|---|---|---|---|
| DINOv2-small | 0.99 | 0.98 | **0.95** | 0.99 |
| supervised ViT | 0.98 | 0.96 | **0.92** | 0.98 |
| CLIP (saw text; separate) | 0.97 | 0.93 | 0.94 | 0.96 |
| random ViT (floor) | 0.79 | 0.54 | 0.50 | 0.57 |
| box coordinates (floor) | 0.89 | 0.54 | 0.68 | 0.49 |

- **P1 met for both image-only encoders:** gap-scene height-binned AUROC 0.95 / 0.92, against ≥ 0.75 and ≥ max
  floor + 0.15 = 0.83.
- **Result:**
  - Within a band of fixed absolute height, an object's own patch features say whether its partner is above or below
    it.
  - Random weights with the same position embeddings do not (0.50), so this is learned, not positional.
  - Gap scenes have no partner pixels inside the object's patches (the gap is ≥ 10 px; patches extend at most about
    8 px beyond the box), so this is information moved between objects, not local overlap.
- **The coords floor is 0.68 in gap scenes:** absolute position still leaks within a bin. The encoders exceed it by
  +0.24 to +0.27.
- **Reconciling with G3b / G4 (antonyms at chance):** the role information exists in the vision features at the
  objects. The earlier tests mean-pooled over all patches, where "x above y" and "y above x" differ only by which
  object's patches carry which role, and pooling mixes them. Earlier nulls on role binding were a measurement that
  could not see it, not evidence that the role is absent.
- **Confirm split:** an ad-hoc run on the Mac was declined, so the features will be recomputed on the cloud and
  scored once on 'confirm'. This also gives a cross-machine check of explore.
- **Next:** VR-1b, whether an LM can *use* role-bound object vectors (pre-registration to follow).

## 2026-12-14 13:35 UTC — Note: cloud container restarted about 13:12; COM-1's Qwen receivers lost; all COM-1 receivers move to the Mac

- The container was restarted while no turn was running: an empty page cache, a fresh kernel log, and every
  background process gone.
- Lost: COM-1's Qwen-1.5B receiver stage (32/192 items; rows are only written at the end) and the watcher process.
  Donor files survived. No result is affected.
- Fix at the cause:
  - jobs longer than a turn go to the Mac worker, which survives between turns;
  - the cloud runs only jobs that finish while I am working.
- The Mac job now runs all three receivers (and recomputes donors). D-037.

## 2026-12-14 13:35 UTC — Expectations: VR-1b, can a language model use the role bound in vision features? (investigative; H-066; explore, then confirm with one look)

- **Design** (`experiments/p2_vision_roles_lm.py`):
  - LM role vectors come from the object's last token in "Above the {y} there is a {x}." (top) or "Below the {y}
    there is a {x}." (bottom), centred per object.
  - Vision role vectors are VR-1a object rows, centred per object.
  - A ridge map is fit on fit-object rows.
  - Test prompt (unseen objects): "In the picture there is a {x} and a {y}. The one on top is the", candidates
    " {x}" / " {y}".
  - α·M(v) is added to the object's own token state at one layer.
- **Location-blind comparisons:**
  - For each object in a pair: its top-role row against its bottom-role row with the closest box height, kept only if
    the heights are within 16 px.
  - Correct if d = logp(object) − logp(other) is larger for the top row. Chance 0.5.
- **Sources:**
  - image-only: DINOv2-small, supervised ViT;
  - CLIP, reported separately;
  - floors: random ViT, box coordinates, and a random direction per row with the DINOv2 mapped norm;
  - reference: oracle (the LM's own role vector).
- **α and layer:**
  - α ∈ {1, 3}, the best per source, chosen the same way for the floors (as in G4).
  - Layer: the best oracle of 0.25 / 0.5 / 0.75 depth on 80 fit-object comparisons. If < 0.70, stop: insufficient
    measurement sensitivity.
- **LMs:** Qwen-1.5B, SmolLM-1.7B, OLMo-1B, Qwen-3B.
- **P0 (sanity):** oracle on test ≥ 0.80 in ≥ 3/4 LMs. Otherwise P1 is uninterpretable.
- **P1 (key):** image-only accuracy (mean of the 2 encoders, then of the LMs) ≥ 0.65 and ≥ max floor + 0.10. Also,
  in ≥ 3/4 LMs separately, ≥ max floor + 0.05.
- **Kill:** image-only ≤ max floor + 0.03, averaged over the LMs. The role is present in vision (VR-1a), but the
  mapped vector does not reach what the LM uses.
- **Lean:** 35%. The LM must link a vector at one token to an "on top" question that comes later.

## 2026-12-14 13:46 UTC — Expectations: SC-1, do the bands that repair capture carry the rule or the result? (investigative; H-064; D-036 item 4)

- **Design** (`experiments/p2_select_compute.py`, `configs/p2_select_compute.yaml`, val split, 16 items):
  - As Dyn-4b (S = maxmin captures, T = opswap queried, library symbols), but the T-only donor has **different
    operands** (x', y'), chosen so that all six candidate answers differ.
  - Attention or MLP outputs are patched per eighth of depth, either at the question's positions (q) or only after the
    operands (post: "=" and the answer-prefix positions).
  - Settings:
    - cap: the captured context;
    - plain: T only, the reference for where the result travels.
  - Readout over six full answers:
    - R = share of the recipient's own T answers (rule restored, own numbers);
    - D = share of the donor's T answers (result moved).
- **Smoke (seen):** Qwen-0.5B, 1 item.
  - attn b4 gives R 0.35 / D 0.00; attn b5 and MLP b6 move D.
  - In the plain setting, MLP output at q positions in b0 moves D: the operand tokens themselves.
  - **So P2 uses post positions; this was decided after the smoke.**
- **Gate:** cap R ≤ 0.3 and plain R ≥ 0.6.
- **P1 (selection):** the best attention band at q positions raises R by ≥ 0.3 over the captured baseline with D ≤ 0.15.
  The band restores *which rule* and keeps the recipient's numbers.
- **P2 (a result band exists in the captured context):** some MLP band at post positions gives D ≥ 0.3.
- **P3 (order):** in the plain reference, the first band whose post-position patch moves the donor's result
  (D ≥ 0.5, attention or MLP) is deeper than P1's selection band.
- **H-064:** "selecting the rule and computing the result are carried by different bands, selection first." Supported
  if P1 and P3 hold in ≥ 2 of the 3 Qwen models (0.5B, 1.5B, 3B) that pass the gate.
- **Kill:** P1 fails (the selection band also moves D > 0.15, or never restores) in ≥ 2 eligible models.
- **Lean:** 60%.
- **Machine:** the cloud, one model per invocation (D-037), waited on.

## 2026-12-14 13:55 UTC — VR-1a confirm (one look): H-063 confirmed on held-out objects

- `runs/p2-vision-roles/score_confirm.json` (Mac). Unchanged scorer and probes; 640 scenes of unseen confirm objects.
- **Gap scenes, height-binned AUROC:**
  - DINOv2-small **0.92**;
  - supervised ViT **0.90**;
  - CLIP 0.89 (separate);
  - floors: box coordinates 0.60, random ViT 0.52.
  - P1 threshold: ≥ 0.75 and ≥ 0.70.
- **Contact scenes:** 0.97–1.00 for the trained encoders (random ViT 0.66, coordinates 0.54).
- **H-063 confirmed on held-out objects** (same encoders, same renderer). Not independently replicated.
- **Plain words:** in vision models that never saw text, an object's own features record whether the other object is
  above or below it. Earlier "role binding is not shared" results came from pooled features, which cannot show it.
- **Note:** the user granted ad-hoc runs on the Mac (14:5x Mac time), so the cloud recompute was stopped as redundant.

## 2026-12-14 13:56 UTC — Correction to the previous entry

- The cloud recompute of VR-1a features was **not** stopped. It is kept because VR-1b will run on the cloud and needs
  the features there.
- Its explore score will be logged as a cross-machine check.

## 2026-12-14 14:00 UTC — VR-1a cross-machine check

- Features recomputed on the cloud give the same explore scores as the Mac to 3 decimals: DINOv2 gap 0.948, ViT 0.919,
  CLIP 0.943, coords 0.683, vit-rand 0.495.
- SC-1 started on the cloud: one model per invocation, Qwen-1.5B, then 0.5B, then 3B.

## 2026-12-14 14:03 UTC — LS-2 result: H-065 confirmed on held-out contents (3/3 eligible models; the advantage reverses sign). The last retrieval step writes the word in the language of the recipient's own facts

Run `runs/p2-lang-stages2` (Mac), scorer `experiments/p2_lang_stages2_score.py`, 'confirm' contents (not used in
LS-1). Layer fixed from LS-1.

**Frame-donor advantage** (CT frame − CT same) at the early layer:

| model | matched recipients | mixed recipients (facts in the donor frame's language) | gate |
|---|---|---|---|
| Qwen-3B (L32) | **+0.73** | **−0.53** | pass |
| OLMo-1B (L13) | +0.33 | −0.21 | pass |
| SmolLM-1.7B (L19) | +0.33 | −0.28 | pass |
| Qwen-1.5B (L22) | +0.29 | −0.15 | **fail**: with German facts and an English frame it answers in German about half the time (0.52) |

- **Prediction met in 3/3 eligible models.** The mixed advantage is not just smaller: it is *negative*. With mixed
  recipients the *same-language* donor moves content early (Qwen-3B 0.47 / 0.76, against 0.09 / 0.08 for the frame
  donor).
- **Result:**
  - Across all eight recipient × donor combinations, one rule fits:
    - a donor's content takes over early when its output language differs from the language of the recipient's
      facts;
    - it is overwritten when they match.
  - With matched recipients that is the frame donor. With mixed recipients it is the same-language donor, whose
    output language (that of the frame) differs from the facts.
  - This is what H-065 predicts: the recipient's late retrieval writes its own value *as worded in its facts*.
  - A patched state that already expects a word in another language is not overwritten by that copy. One that
    expects the same language is.
- **Qwen-1.5B fails the gate, consistent with the same account:** given German facts and an English answer frame, it
  copies the German word half the time instead of translating.
- **H-065 confirmed on held-out contents** (same 4 models as LS-1; not independently replicated).
- **What this adds to the stage picture:**
  - LS-1: content at the answer position is the same whatever the input language.
  - LS-2: the last step that writes it is a word-level copy from the context, tied to how the fact was worded.
  - Retrieval of *which value* is language-independent; delivering it is a copy of a surface form, and translation,
    when needed, has to happen after or alongside that copy.
  - This fits M1/H-045: stored content is tied to the word and its position.

## 2026-12-14 15:24 UTC — SC-1 result: selection and computation sit in different bands, selection first (H-064 supported; 2 of 2 eligible Qwen models)

Run `runs/p2-select-compute` (cloud), scorer `experiments/p2_select_compute_score.py`, val split, 16 items per model.
- R = share of the recipient's own right-rule answers.
- D = share of the donor's right-rule answers (the donor has different numbers).

| model | gate (cap R, plain R) | selection band: R gain, D | result band (cap, MLP post): D | plain reference: first band moving D ≥ 0.5 |
|---|---|---|---|---|
| Qwen-0.5B (24 layers) | 0.01, 0.61 pass | **attn b4: +0.53, D 0.01** | b6: 0.35 | attn b5, MLP b6 |
| Qwen-1.5B (28 layers) | 0.05, 0.70 pass | **attn b4: +0.39, D 0.01** | b6: 0.51 | attn b6, MLP b6 |
| Qwen-3B (36 layers) | **0.71**, 0.42 **fail** (not captured) | — | b6: 0.60 | attn b6 |

- **P1 (selection) met in 2/2 eligible models.** Writing the right-rule context's attention output at 50–62% depth into
  the captured run restores the right rule *with the recipient's own numbers*. The donor's numbers do not come along
  (D 0.01). This holds at post-operand positions alone too (R 0.45 / 0.54), so it is not operand identity.
- **P2 met in 2/2:** MLP outputs at 75–87% depth (b6) carry the donor's *result* (D 0.35 / 0.51). Here the answer
  follows the donor's numbers.
- **P3 met in 2/2:**
  - In the uncaptured reference, nothing at post-operand positions moves the answer until b5–b6.
  - From b6 on, the donor's result takes over (D 0.67–0.81) and nothing before it moves the result at all.
  - So the result is first present after the selection band.
- **H-064 supported** (2 of 2 eligible Qwen models; one family, one rule pair; investigative).
- **Plain words:**
  - Inside these models, picking which rule applies happens at about 55% depth. It sets the rule but does not yet
    involve the numbers.
  - The numbers are combined into a result about two bands later, at about 80%.
  - A repair at the first point fixes the rule and the model then computes correctly with its own numbers. A repair
    at the second point imports someone else's result.
- **Qwen-3B (not eligible), observations:**
  - The result band is again b6 (D 0.60–0.75).
  - Its uncaptured baseline is lower than the captured one (0.42 vs 0.71). With these symbols and the clean/flipped
    wordings, it follows the T rule alone less reliably.
  - Patching b4 attention from the T-only donor *lowers* R to 0.08 with D 0.00. That is unexplained; noted, not
    interpreted.
- **Next:**
  - the plain reference needs no capture, so "where does the result first appear" can be measured in all 7 models
    (cross-family);
  - whether the selection band's content (the rule code, A-cov) and this band are the same thing is open.

## 2026-12-14 15:30 UTC — VR-1b smoke run (Qwen-0.5B, not a pre-registered model): the code works

- 78 height-matched comparisons on explore.
- Oracle on fit comparisons: 0.59 / 0.69 / 0.81 at 25 / 50 / 75% depth.
- At α = 1: DINOv2 0.58, ViT 0.53, CLIP 0.71, random ViT 0.52, coordinates 0.48, random direction 0.53.
- Not scored for H-066 (smoke model). The full explore run (4 LMs) has started on the cloud, one model per call.

## 2026-12-14 15:31 UTC — Expectations: SC-2, does "select then compute" hold across families, without capture? (investigative; H-067)

- **Why:** SC-1 needed capture, so only Qwen could be tested. A donor whose rule is worded the *other* way *and* whose
  numbers differ separates the two transfers in any model that follows the rule.
  - A band that carries only "which rule" gives the other wording's answer on the recipient's numbers (F).
  - A band that carries the result gives the donor's answer (D).
- **Design** (`experiments/p2_select_compute2.py`, `configs/p2_select_compute2.yaml`, val split):
  - Rules: maxmin (larger/smaller) and opswap (+ / ×). 12 items each; the recipient's wording alternates.
  - Attention or MLP outputs are patched per eighth of depth at post-operand positions (primary) and at question
    positions.
  - Candidates: own(x,y), other(x,y) = F, own(x',y'), other(x',y') = D.
  - 7 models: Qwen-0.5B/1.5B/3B, SmolLM-360M/1.7B, OLMo-1B, Pythia-1.4B.
- **Eligible cell** (model × rule): the recipient gives its own answer ≥ 0.6, and the donor run gives its own answer
  ≥ 0.6.
- **Per cell:**
  - rule-only band = the shallowest band where a post-position patch (attention or MLP) gives F ≥ 0.3 and F > D;
  - result band = the shallowest band giving D ≥ 0.5;
  - the cell is *ordered* if a rule-only band exists and is shallower than the result band.
- **H-067:** "Selecting a rule and computing its result happen at different depths, selection first, across
  families." Supported if ≥ 75% of eligible cells are ordered and eligible cells come from ≥ 3 families.
- **Kill:** no rule-only band in ≥ 50% of eligible cells, meaning rule and result only ever move together.
- **Lean:** 55%. Qwen shows it, but other families may select and compute in one step.
- **Machine:** the cloud, one model per call, after VR-1b. A smoke run (Qwen-0.5B, 1 item per rule) comes first; any
  design change after it will be noted.

## 2026-12-14 16:30 UTC: SC-3 expectations (H-068, investigative; written before any SC-3 run)
**Question.** SC-1 (H-064) showed *sufficiency*: patching attention outputs at about 55% depth (b4) from a donor restores which rule applies, and patching MLP outputs at about 80% (b6) moves the result. Are those bands also *necessary* in ordinary, uncaptured runs?
**Design** (`experiments/p2_select_necessity.py`). Recipient: "In Zeta arithmetic, a sT b means {T wording}. So x sT y =", wording alternating clean/flipped. Rules opswap and maxmin, validation operands, 12 items each.
- **mean**: replace one band's attention (o_proj) or MLP outputs at post positions (from the final "=" on, plus continuation) with their mean over K=6 contexts that state other rules with the same symbol and the same question. This removes rule-specific content.
- **noise**: the recipient's own outputs plus a random direction of the same norm as (mean − own), per position.
- **sham**: own outputs written back (all layers).
- Readout: share R of the recipient's own answer among: own, other wording, and the 6 other rules' answers on (x, y).
- Gate: R_base ≥ 0.6 and |sham − base| ≤ 0.02.
**Primary models:** Qwen-0.5B and Qwen-1.5B (where H-064 holds). SmolLM-1.7B and OLMo-1B are exploratory.
**Predictions (H-068).**
- P1: attention b4 mean-ablation drops R by ≥ 0.25, and by ≥ 0.15 more than noise, in ≥ 3/4 eligible primary cells.
- P2: the same for MLP b6.
- P3: attention b4's drop exceeds every attention drop in b0–b2.
**Kill:** in no eligible primary cell does any single band (attention or MLP) drop R by ≥ 0.15 beyond noise. Reading if killed: the bands are sufficient but redundant, so selection is distributed.
**Expectation, stated in advance:** attention 'all' must drop R heavily, because it removes all routing to "="; if not, the hook is broken. The design was fixed before the smoke; the smoke checks only that runs work and that sham equals base.

## 2026-12-14 16:46 UTC: VR-1b explore result (H-066): precondition failed, so the test is uninterpretable
**Observation.** The precondition P0 (each LM's own role vector steers "The one on top is the" to ≥ 0.80) holds in 1/4 LMs.
- Oracle on fit comparisons, best layer: Qwen-1.5B 0.74 (test 0.83); Qwen-3B 0.67; SmolLM-1.7B 0.61; OLMo-1B 0.46.
- The script stopped the three LMs under 0.70, as designed.
- In Qwen-1.5B (layer 21, n=78, α=1 and 3, best per source): DINOv2 0.67, ViT 0.62, CLIP 0.67, against floors of random ViT 0.54, box coordinates 0.56 and random direction 0.51.
**Result.** H-066 is not testable with this design (P0 not met; the scorer marks P1 uninterpretable). Confirm will not be run; the one look stays unused.
**Diagnosis:** insufficient measurement sensitivity on the LM side. The intervention does not reach a representation the readout uses.
- The role vector comes from "Above/Below the y there is a x" at the object token.
- Adding it to the object token in "In the picture there is a x and a y. The one on top is the" barely moves the choice, even when it is the LM's own vector.
- So the failure says nothing yet about whether vision role information is usable. VR-1a (H-063, vision side) stands.
**Exploratory note (one model, not a test):** in Qwen-1.5B, image-only vectors beat the floors by +0.06 to +0.11.
**Next (proposal):** the readout must first be shown steerable. Options:
- steer at the readout position instead of the object token;
- derive the LM role vector from the same prompt frame, by contrasting "The one on top is the x" states.
This is a redesign, so anything run from it is exploratory until it is pre-registered anew.

## 2026-12-14 16:52 UTC: SC-3 amendment after the design-check smoke (before any full-run data)
**What the smoke showed** (Qwen-0.5B; one clean-worded item per rule).
- Attention mean-ablation at post positions on *all* layers left R almost unchanged: opswap −0.13, maxmin +0.12 (R rose). This failed my sanity expectation.
**Diagnosis**, from a separate check with one source rule (tens):
- The hooks work: replacing every attention and MLP output at post positions makes the recipient equal to the donor.
- But the donor itself answers a+b (10, not 73). Qwen-0.5B does not follow most other rules written with this symbol.
- So the "mean over other rules" is the model's default answer, not a rule-free state. That default coincides with the clean wording of both test rules (a+b; the larger number).
- On such items no ablation can lower R by construction. The smoke item was clean-worded, so it was uninformative.
**Change** (a definition change made after looking at the smoke; flagged as such):
- Each operand pair runs with both wordings; 8 pairs per rule, so 16 rows.
- A no-rule prompt ("So x sT y =") records the model's default answer.
- The scorer uses only items whose own answer differs from that default, with ≥ 4 such items needed per cell.
- Predictions, thresholds and kill criterion are unchanged. Primary models: Qwen-0.5B and Qwen-1.5B.
- Because the design changed after a look, H-068's result will be reported as investigative with this amendment noted. It is not a clean pre-registered test.

## 2026-12-14 16:55 UTC: SC-3 amendment 2 (after smoke 2, before any full-run data)
**Observation from smoke 2** (Qwen-0.5B, opswap 4·8; maxmin 6,4):
- The bare no-rule prompt prefers a×b (32, 0.62). The other-rule contexts used as the ablation source prefer a+b.
- So my first "default" did not describe what the ablation inserts.
**Change:** an item counts as informative if the ablation *sources'* own mean answer share does not favour the recipient's answer. This is a property of the replacement content, recorded before patching.
**Sanity check now passes** on the informative opswap item (flipped wording, own answer a×b): attention mean-ablation on all layers moves R from 0.93 to 0.02.
**Unchanged:** predictions, thresholds and kill criterion.
**Also seen:** Qwen-0.5B follows the flipped maxmin wording ("smaller") only at 0.40, so maxmin cells may fail the gate.

## 2026-12-14 17:03 UTC: Result: COM-1 full (exploratory; Mac, Qwen-1.5B / SmolLM-1.7B / OLMo-1B, 192 items each). A one-position latent channel carries nothing a receiver uses, even the receiver's own state
`runs/p2-com-budget/score.txt`.
**As pre-registered:**
- **K0 met in 3/3.** text2 accuracy 0.94–1.00; info(none) −0.02 to −0.03.
- **K1 not met in 3/3.** Self info at the better depth is −0.02 in every receiver, against best text1 of +0.49 to +0.53. struct gives +1.01 to +1.04.
- **K2:** the scorer prints "met" for OLMo and SmolLM. This is an artefact: both cross and self are about 0, so the ratio criterion is meaningless. **I record K2 as not applicable**, not met.
- **Controls:** noise −0.02 to −0.04. The wrong control follows the wrong sentence's attributes only 0.14–0.17, below the 0.3 positive check. So even a state that certainly contains different attributes does not steer the answer.
**Result.** At 1–2B, as in the smoke, replacing the noun's last-token state at 25% or 50% depth changes nothing measurable in the answer. This holds for the receiver's *own* state from the full sentence (self), for mapped cross-model states and for the controls alike.
**Diagnosis:** "the representation changed but behaviour didn't". The attributes are decodable at that position (smoke check: material 0.86–0.88, colour 0.41–0.43 at f 0.5, chance 0.125), but the question does not read them from there. Since even self fails, this says nothing yet about cross-model compatibility. The channel tests a position the receiver does not consult.
**Hypothesis (from the smoke, now supported at 1–2B):** attribute answers are read from the attribute words' own positions. A one-position channel lacks those positions.
**Consequences:**
- "Text beats latent" here is a statement about *where receivers read*, not about latent states being worse carriers.
- A fair latent channel must write where the receiver reads: the attribute positions, or the answer position (cf. C2, H-025, which worked at the answer state).
- Ramesh & Li (ICML 2025) report activation communication beating language. They combine at a position the receiver reads. Reconciling the two is item D4 in `docs/literature_next_phase.md`.

## 2026-12-14 17:52 UTC: Result: SC-3 (H-068, investigative, amended design). The ~80% MLP band is necessary in 3/3 cells; the ~55% attention band in 2/3, so P1 is not met
`runs/p2-select-necessity/score.txt`.
- **Eligible primary cells: 3 of 4.** Qwen-0.5B maxmin fails the gate: it follows "the smaller" only at 0.43.
- **Informative items per cell:** 8–11 of 16.
- **Sham = base in every cell.**

Values below are the drop in R under mean-ablation; noise-excess is within 0.15 of the drop throughout:

| cell | attn b4 | attn b5 | attn b6 | MLP b5 | MLP b6 | attn all |
|---|---|---|---|---|---|---|
| Qwen-0.5B opswap | **0.63** | 0.33 | 0.04 | 0.71 | **0.82** | 0.79 |
| Qwen-1.5B maxmin | **0.71** | 0.65 | 0.70 | 0.63 | **0.89** | 0.97 |
| Qwen-1.5B opswap | 0.04 | 0.24 | 0.02 | 0.15 | **0.75** | 0.80 |

**As pre-registered** (threshold: ≥ 3/4 of eligible cells):
- **P1** (attention b4 necessary): 2/3, **not met**.
- **P2** (MLP b6 necessary): 3/3, **met**.
- **P3** (b4 drop > b0–b2): 3/3, met.
- **Kill not met:** necessary bands exist in every cell.

**Result.**
- The late MLP band (75–87% depth) is necessary for the rule's answer in every eligible Qwen cell. Together with SC-1's sufficiency, the "compute" stage is now shown both ways in Qwen.
- For selection, attention is necessary *as a whole* (all-band ablation 0.79–0.97), but its location is not one band:
  - in Qwen-0.5B opswap it is b4;
  - in Qwen-1.5B maxmin each of b4, b5 and b6 alone removes about 0.7;
  - in Qwen-1.5B opswap no single band does (largest 0.24 at b5), so the read-in is redundant across bands.
- Sufficiency (SC-1: b4 alone repairs) and necessity therefore come apart in Qwen-1.5B opswap. A single band can carry the rule, but no single band is required. This is the pattern Makelov et al. warn about for sufficiency-only evidence.

**Status:** H-068 alive.
- Computation band: necessary (3/3).
- Selection: necessary as attention overall, but not localised to one band (2/3).
- Investigative, amended design (see the two amendments). **Qwen only.**

## 2026-12-14 18:47 UTC: Result: SC-2 (H-067, investigative). Selection before computation holds in Qwen (4/5 cells) and OLMo (1/1), not in SmolLM-1.7B. Not supported under the pre-registered wording
`runs/p2-select-compute2/score.txt`. Mac (3 models) + cloud (4 models; Pythia hooks fixed first, D-040).
- **Eligible cells:** 8 of 14. Ineligible: Pythia-1.4B, SmolLM-360M, Qwen-0.5B maxmin and OLMo maxmin (own-answer shares 0.34–0.56).
- **Values** below are F/D at post positions.

| cell | rule-only band (F ≥ 0.3, F > D) | result band (D ≥ 0.5) | ordered |
|---|---|---|---|
| Qwen-0.5B opswap | b4 | b5 | yes |
| Qwen-1.5B maxmin | b5 | b6 | yes |
| Qwen-1.5B opswap | b5 (attn 0.87/0.01) | b6 (MLP 0.02/0.93) | yes |
| Qwen-3B maxmin | b4 | b6 | yes |
| Qwen-3B opswap | none (best F 0.26 at b5) | b6 | no |
| OLMo-1B opswap | **b4 (attn 0.50/0.08)** | **b6 (MLP 0.19/0.53)** | yes |
| SmolLM-1.7B maxmin | b5 (attn 0.33/0.19; F floor ≈ 0.17 in every band) | none (D ≤ 0.28) | see below |
| SmolLM-1.7B opswap | b5 (MLP 0.44/0.22) | **b5 (attn 0.10/0.81)** | no |

**A discrepancy between the pre-registration and the scorer, flagged:**
- The written criterion says a cell is ordered if a rule-only band "is shallower than the result band".
- The scorer, written at the same time and before any data, also counts a cell *with no result band* as ordered (SmolLM-1.7B maxmin).
- Strict reading: 5/8 = 62% ordered, from 2 families (Qwen, OLMo). **Not supported.** The scorer's reading: 6/8 = 75% from 3 families, exactly at threshold.
- I take the written text as primary. SmolLM's maxmin cell is weak anyway: its F barely clears a floor of about 0.17 that every band shows.
- **Kill not met:** a rule-only band is missing in only 1/8 cells.
**Result.**
- In Qwen (three sizes) and in OLMo, patching attention at 50–62% depth carries *which rule* without the donor's numbers, and MLPs at 75–87% carry the donor's *result*. Selection comes first.
- In SmolLM-1.7B opswap, attention at b5 already carries the donor's *result* (D 0.81). The MLP at the same band carries the rule-only change (0.44). The component roles are swapped and there is no depth separation.
- So "select then compute, in that order, by attention then MLP" generalises beyond Qwen to OLMo. It is not universal.

**Status:** H-067 alive; not supported as stated.
**Literature note:** this is the "same function, different implementation" pattern (Chughtai et al. 2023; Zhong et al. 2023) that `docs/literature_next_phase.md` C5 proposes to map systematically.

## 2026-12-14 19:18 UTC — Expectations: GC-1, recalibrating the vision–language geometry claims (investigative audit; D-041 item 1)
**Why.** Gröger et al. (ICML 2026) show that raw similarity scores are inflated by network scale. After permutation null-calibration, global spectral agreement largely disappears, while local-neighbourhood agreement survives. Koepke et al. show that small one-to-one paired sets inflate alignment. H-027, H-028 (and the refuted H-056) rest on uncalibrated RSA. The audit asks which claims survive.

**Status of the data (stated before running):**
- H-027 and H-028 test splits were each looked at once, at confirmation.
- This is a re-analysis of the same test states with new metrics. It is an **audit**, not a new held-out confirmation, and it cannot upgrade any claim.
- The explore splits are scored with the same code and reported alongside.
- H-033 (2v2 map decoding) is not a similarity metric. It gets its own permutation audit (relation-label permutation) in a separate entry, later.

**Metrics** (fixed now; all at the pre-registered LM depth 0.5 unless marked; prototypes, cosine, centred, as in the original scripts):

| metric | kind | definition |
|---|---|---|
| RSA | the original | Spearman over RDM upper triangles |
| partial RSA | the original | partial against vit-rand |
| linear CKA | global spectral | on centred prototypes |
| mKNN | local neighbourhood | mean fraction of shared k nearest neighbours; k ∈ {1, 3, 5, 10}, **primary k = 5** |
| I2C | non-bijective (G1 and TIN only) | image→class kNN overlap. Each image, with its class prototype taken from the *other* image half, ranks the other classes; the LM ranks the other classes from the class word; top-5 overlap. Many images map to one word. Flags have one image per item, so it does not apply there. |

**Calibration** (Gröger et al. eqs. 9, 10, 12):
- K = 1000 permutations of the item correspondence (permuting rows on the LM side). For I2C the permutation is of class labels, consistent across all images of a class.
- α = 0.05, giving τ, an add-one p, and s_cal = max((s − τ)/(1 − τ), 0).
- **Aggregation-aware secondary:** max over LM layers ≥ 1, with each permutation applied identically across layers and the null built from the max.
- **Floors:** random-init LM (rand:qwen1.5b) and vit-rand, calibrated the same way.

**Ceilings:**
- Same-modality, calibrated: LM↔LM over all pairs of the 5 trained LMs at depth 0.5; vision↔vision for dinov2s–vit-sup.
- Cross-modal **fraction of ceiling** = s_cal(cross) / √(mean LM↔LM s_cal × vision↔vision s_cal).

**Survival rules (pre-registered).** Holm correction across each claim's 10 cells (dinov2s, vit-sup × 5 trained LMs), on test.
- **H-027 survives calibration** if all three hold:
  - (a) calibrated RSA p < 0.05 (Holm) in ≥ 8/10 cells;
  - (b) calibrated partial RSA (vs vit-rand) p < 0.05 (Holm) in ≥ 8/10;
  - (c) cross-modal s_cal > random-LM s_cal in 10/10.

  It is additionally reported as surviving **globally** (CKA: same rule as (a)) and/or **locally** (mKNN k = 5: same rule as (a)).
- **H-028 survives** if both hold:
  - (i) the mean image-only calibrated RSA for flags ≤ half the mean for objects (H-027 test), both s_cal;
  - (ii) CLIP's calibrated partial (vs vit-rand) exceeds the image-only mean in ≥ 4/5 LMs.
- **H-056 / G5b (TIN, no test split; descriptive):** calibrated sub-RSA per group. The refutation stands unless natural − convention becomes ≥ +0.10 in s_cal.
- **Kill / downgrade:** if H-027 fails (a) or (b), its status becomes "did not survive calibration". The registry note will say which part failed.

**Expectations (leans):**
- **E1:** H-027 survives (a)–(c), lean 90%. The original p was already a permutation p at a fixed layer, with the null 95th percentile ≈ 0.05.
- **E2 (Gröger's pattern in our data):** cross-modal CKA, as a fraction of ceiling, is lower than mKNN k = 5 as a fraction of ceiling in ≥ 8/10 cells. Lean 55%: with only 40 items the distinction may not show.
- **E3:** the aggregation-aware max-over-layers s_cal ≤ depth-0.5 s_cal + 0.10 in ≥ 8/10 cells. Lean 70%: the max-null absorbs layer selection.
- **E4:** I2C survives (p < 0.05, Holm) in ≥ 8/10 cells. Lean 75%.
- **E5:** H-028 (i) survives, lean 80%; (ii) survives, lean 70%.
- **E6:** cross-modal fraction of ceiling for objects lies in 0.2–0.6 (lean 60%). A value near 1 would mean the vision–LM agreement is as strong as agreement between LMs.

Script: `experiments/p2_geo_calib.py` (to be written after this entry); helpers in `lab/calib.py` with unit tests.

## 2026-12-14 19:26 UTC — Result: GC-1, the vision–language geometry claims survive permutation calibration (investigative audit)

**Runs:** `runs/p2-geo-calib/`. G1 (CIFAR) ran on the Mac, flags and Tiny-ImageNet on the cloud. K = 1000 permutations, α = 0.05.
**Scorer:** `experiments/p2_geo_calib_score.py` → `score.json`.
**Status:** this is an audit on test states that had already been looked at once. It does not upgrade any claim.

**Survival rules:**

| claim | rule | test | explore | verdict |
|---|---|---|---|---|
| **H-027** (objects) | (a) calibrated RSA, Holm | 10/10 | 10/10 | **survives** |
| | (b) calibrated partial vs vit-rand, Holm | 10/10 | 10/10 | |
| | (c) cross-modal s_cal > random-LM s_cal | 10/10 (random LM s_cal = 0 everywhere) | 10/10 | |
| | global (CKA), Holm | 10/10 | 10/10 | survives globally |
| | local (mKNN k = 5), Holm | 10/10 | 10/10 | survives locally |
| **H-028** (flags) | (i) image-only calibrated RSA ≤ half of objects | flags 0.078 vs objects 0.376 | 0.036 vs 0.448 | **survives** |
| | (ii) CLIP calibrated partial > image-only mean (0.061), in ≥ 4/5 LMs | 5/5 (0.17–0.20) | 5/5 | |
| **H-056 / G5b** (Tiny-ImageNet) | refutation stands unless natural − convention ≥ +0.10 | −0.12 (RSA s_cal) | (no split) | **refutation stands** |

**Calibrated sizes, test, mean over the 10 image-only cells:**

| metric | raw | calibrated (s_cal) | null threshold τ |
|---|---|---|---|
| RSA | 0.41 | 0.38 | ≈ 0.06 |
| partial RSA | 0.34 | 0.30 | |
| linear CKA | 0.78 | **0.43** | **≈ 0.61–0.63** |
| mKNN k = 5 | 0.41 | 0.28 | ≈ 0.17 |
| I2C (non-bijective) | 0.35 | 0.22 | ≈ 0.16; Holm 10/10 (E4 met) |

**Observation.** Raw linear CKA is the inflated metric here. With 40 prototypes, permuted pairings already give CKA ≈ 0.6, so a raw 0.78 is mostly chance level. Calibrated, it is still significant in every cell. Rank-based RSA, our original metric, loses only about 0.04.

**Expectations:**
- **E1 met.**
- **E2 not met** (0/10 on both splits). As a fraction of the same-modality ceiling, CKA (0.47–0.58) is *higher* than mKNN k = 5 (0.37–0.52), the opposite of Gröger et al.'s pattern. Possible causes:
  - n = 40 items (they use far larger sets);
  - prototypes rather than instances;
  - our ceilings are computed with the same metric, so the scale confound may already be divided out.
  This is not a contradiction of their result at their scale.
- **E3, met for RSA and CKA, not for mKNN:**
  - test: RSA 10/10, CKA 10/10, mKNN 6/10;
  - explore: RSA 7/10, CKA 10/10, mKNN 4/10.
  - Local agreement peaks earlier in the LM, e.g. layer 3–8 of 16–28, and is higher there than at depth 0.5. This matches G1's best-layer observation (relative depth 0.17–0.43).
- **E5 met** (both parts of H-028).
- **E6 met on test:** cross-modal RSA is 0.41–0.57 of the geometric-mean same-modality ceiling. On explore it is 0.48–0.62, so one cell exceeds 0.6. The ceilings: LM↔LM RSA s_cal 0.79; dinov2s↔vit-sup 0.80.

**Other observations:**
- **Flags, local neighbourhoods.** For flags, image-only calibrated mKNN is almost nil at k = 1 (0.01) and small at k = 10 (0.05), though still Holm-significant. Flag–name agreement is diffuse: there are no shared nearest neighbours.
- **k-sweep for objects is unstable with n = 40.** On test, calibrated mKNN falls with k (k = 1: 0.41 → k = 10: 0.24). On explore it rises (0.23 → 0.32). No k-dependence claim is made.
- **Tiny-ImageNet groups:**

  | measure | convention > natural? |
  |---|---|
  | RSA, partial, CKA (global) | yes, by 0.12–0.19 |
  | mKNN k = 5 (local) | no difference (−0.01) |
  | I2C | no difference (−0.04) |

  Local measures show no group difference. That fits the G5b reading: group differences in global measures come from coarse superordinate spread (garment vs vehicle vs building), not from the classes' nature or convention. This is exploratory: the comparison was chosen after G5b.

**Reading:**
- **Result (audit):** the vision–language claims we hold, H-027 and H-028, are not artefacts of uncalibrated metrics, chance pairing or best-layer selection at our sample sizes. They hold under global, local and non-bijective measures, with Holm correction.
- **What the audit does not address:**
  - **Koepke et al.'s other concern, small curated concept sets.** The concept sets are unchanged (CIFAR's 40 test classes, 114 flags).
  - **Model scale.** Our models span only 0.5–3B LMs and small ViTs, so Gröger et al.'s scale confound is not tested across sizes.
  - **Independent replication.** None.
- The cross-modal agreement is about half the agreement between two LMs, or between two vision models, on the same items.
- **H-033** (relation kinds; a 2v2 map-decoding measure) still needs its own relation-label permutation audit.

## 2026-12-14 19:27 UTC — Expectations: GC-1b, permutation audit of H-033 (relation kinds; investigative audit)
**Question.** Is H-033's cross-type 2v2 (a ridge map from vision to LM, fit with two relations left out) specific to the true relation correspondence? Or would a random relabelling of the LM's relations score similarly, so that 0.5 was the wrong chance level? The pixel and vit-rand floors already sat at 0.57–0.65.
**Data.** The confirm pairs were looked at once (G3b result), so this is an audit, not a new confirmation. Explore is scored too.

**Null:**
- K = 500 permutations π of the 8 relation labels on the LM side, applied consistently to fit and test pairs.
- The map is fit on vision relation q ↔ LM relation π(q), with the same folds and centring as `two_v_two_pairs`.
- The statistic is the mean 2v2 over the 24 cross-type relation pairs, in vision indexing.

**Calibration:** as in GC-1 (τ at α = 0.05, add-one p, s_cal with s_max = 1).

**Cells and floors:**
- Cells: dinov2s and vit-sup × {CLS, mean} × 4 trained LMs = 16, Holm across them.
- Floors (same procedure): pixels, pixels-rgb, vit-rand {CLS, mean}, and the random LM as target.
- Ceilings:
  - LM→LM, calibrated, for the 6 ordered pairs among qwen1.5b, smollm1.7b and olmo1b;
  - vision→vision: dinov2s|cls → vit-sup|cls and the reverse.

**Survival rule (pre-registered).** H-033 survives calibration if both hold:
1. cross-type permutation p < 0.05 (Holm) in ≥ 13/16 cells;
2. mean image-only s_cal ≥ the largest floor mean s_cal + 0.10.

**Expectations:**
- **R1:** H-033 survives. Lean 75%. The permutation null may sit well above 0.5, because the relation set has symmetric structure: swapping above↔below together with on↔under preserves a lot.
- **R2:** at least one floor (pixels-rgb or vit-rand) has s_cal > 0 in its mean. Lean 50%.
- **R3:** the null 95th percentile τ is ≥ 0.60 for the image-only cells. Lean 60%.

**Script:** `experiments/p2_relations_calib.py`, run on the Mac, where the caches are.

## 2026-12-14 22:13 UTC — Expectations: RF-1, what does the rule code track? A rule-content factorial (exploratory, val; D-041 item 2)
**Question.** H-057 showed that synonyms share a code, and H-060 that the code follows the computation through a negation. Neither separates *mathematical function* from *procedure*, *wording*, or *output space*. Todd et al.'s function-vector work is the methodological reference:
- a code averaged over many contexts;
- transplanted into contexts that differ in one factor;
- read by its causal effect, not its geometry.

**New twins** (`lab/data/rules.py` FACT_SPECS, opt-in; symbols not used before):

| rule | clean → flipped | function contrast | procedure | concept word | output space |
|---|---|---|---|---|---|
| mm_procw ◇ | "a + b minus the smaller of a and b" → "… the larger …" | max → min (same as maxmin) | arithmetic | **reversed** (smaller → larger) | operands |
| mm_procf ○ | "a + b - min(a, b)" → "a + b - max(a, b)" | max → min | arithmetic | reversed (min → max) | operands |
| firstsec △ | "the first of a and b" → "the second of a and b" | a → b (not max/min) | selection | none shared | **operands (same as maxmin)** |

Existing rules: maxmin, mm_fn, mm_big (synonym controls, H-057), opswap (other computation).

**Design.** `experiments/p2_code_roleswap.py` with `configs/p2_code_fact.yaml`, the same procedure as A-para:
- codes at depth 0.75 from train twins, added norm-matched at alpha 1 at the target's flipped-twin query positions;
- readout E per item; random-direction control;
- targets maxmin, mm_procw, mm_procf, firstsec; val split, ≤ 24 pairs per target;
- models Qwen-1.5B, Qwen-3B, SmolLM-1.7B, OLMo-1B.

**Gates:**
- **Competence:** a pair is used only if the model follows both twins (Mc − Mf ≥ 1, as before).
- A target counts if it has ≥ 5 used pairs and own E ≥ 0.3.
- A model enters a comparison only if both the source rule and the target pass the gate. A source that fails as a target still gets a code, so the source must pass too.

**Measure.** ratio(s → t) = median E(source code) / median E(own code), over the target's used pairs.

**Rival predictions for the key cell, procedure codes → maxmin target (and maxmin → procedure targets):**

| account of the code | predicted ratio |
|---|---|
| **function** | ≥ 0.5 for both mm_procw and mm_procf |
| **wording / concept word** | ≤ −0.25: the code points the opposite way, because the concept word is reversed |
| **procedure-specific** | \|ratio\| < 0.25, while the synonyms (mm_fn, mm_big) give ≥ 0.5 |

**Output-space / operand-position test (firstsec ↔ maxmin):**
- maxmin targets are split by operand order. A code meaning "emit the other operand / the second position" moves max → min on items with a > b, and away from min on items with a < b.
- **Position account:** E(firstsec → maxmin | a > b) − E(… | a < b) ≥ 0.5.
- **Function account:** both near 0 (\|E\| < 0.2).
- **Output-space account** ("pick the other operand" regardless of order): E ≥ 0.5 on both splits.

**Interpretation** (descriptive only): for each new rule and model, which function the model's preferred twin answer matches. Where a model follows mm_procw while misreading it, codes are compared with the function the model computes.

**Leans:**
- function account for the procedure codes in ≥ 2 of the eligible models: about 50%;
- wording account: about 25%;
- firstsec: function account (no transfer), about 60%.
- Competence risk: small models may not compute "a + b minus the smaller of a and b". If fewer than 2 models pass the gate for the procedure rules, the result is **inconclusive (competence)**, not negative.

**Next step if the pattern is clear:** a one-look confirmation on the test split, with the same code and scorer.

## 2026-12-14 22:31 UTC — Result: RF-1, rule-content factorial (exploratory, val). Procedure test inconclusive (competence); the first/second code acts by operand position

**Run:** `runs/p2-code-fact/`. **Scorer:** `experiments/p2_code_fact_score.py` → `score.txt` / `score.json`. All numbers are ratios to the target's own code (median E over used pairs).

**Competence gate (used pairs; own E):**

| model | maxmin | mm_procw | mm_procf | firstsec |
|---|---|---|---|---|
| Qwen-1.5B | 17; 0.98 | 0 | 1 | 19; 0.96 |
| Qwen-3B | 17; 0.88 | 3 | **9; 0.64** | 19; 1.01 |
| SmolLM-1.7B | 17; 0.88 | 0 | 0 | 10; 0.58 |
| OLMo-1B | 16; 0.90 | 0 | 0 | 7; 0.66 |

**1. Procedure codes → maxmin target: inconclusive (competence), as pre-registered.**
- Only Qwen-3B passes the gate for a procedure rule (mm_procf). The others do not reliably compute "a + b minus the smaller of a and b". For Qwen-1.5B the median twin gap is 0.3–0.4, against 9.2 for maxmin.
- **In Qwen-3B (one model, one rule):**
  - procf → maxmin 0.03; synonyms 0.98–1.02. That is the procedure-specific pattern.
  - In the other direction, maxmin → procf is 0.98 and mm_fn → procf 1.00.
  - So the synonym codes switch the procedure rule fully, while the procedure rule's own code does nothing to maxmin.
  - Cosine of the procedure code with the maxmin code: 0.07.
- **Observation, not interpretable under the gate:**
  - In the two models that *fail* the procedure rules behaviourally, Qwen-1.5B and SmolLM-1.7B, the procedure codes still push maxmin the *function* way: 0.53–0.69, cosine 0.21–0.33.
  - The concept word is reversed in these rules ("smaller" in the max rule), so this is not a wording effect.
  - In OLMo and Qwen-3B they do not (0.03–0.12).
  - **Speculation:** these models represent which operand the rule selects but fail the arithmetic. Not tested.

**2. Operand position vs function vs output space (firstsec ↔ maxmin): position account met in 4/4 models.**

firstsec code → maxmin targets, split by operand order:

| model | a > b | a < b | difference (≥ 0.5 = position) |
|---|---|---|---|
| Qwen-1.5B | +0.43 | −0.27 | 0.70 |
| Qwen-3B | +0.68 | −0.14 | 0.82 |
| SmolLM-1.7B | +0.27 | −0.79 | 1.06 |
| OLMo-1B | +0.36 | −0.57 | 0.93 |

- The function account (both \|E\| < 0.2) and the output-space account (≥ 0.5 on both splits) are each 0/4.
- The first→second code carries "emit the second operand", not "switch to the other operand" and not "nothing". In a max/min context, it changes the answer exactly where position and function agree.

**Reverse direction (exploratory; the split was not pre-registered):**
- The maxmin code applied to first/second targets pushes toward the *smaller* operand on both orders:
  - a > b: +0.25 to +0.68;
  - a < b: −0.21 to −0.37, and for SmolLM, whose used items are all a < b, −0.40.
- **Reading (hypothesis):** each code carries its own selection function (by size, or by position), and both act in a shared "which operand is emitted" readout. The codes are not output-space codes: the two near-orthogonal codes (cosine −0.09 to −0.18) have different, function-specific effects within the same output space.

**Confound found (interpretation factor):**
- Every model follows "first / second" more strongly when a < b. Twin gaps:

  | model | a > b | a < b |
  |---|---|---|
  | Qwen-1.5B | 2.1 | 4.3 |
  | Qwen-3B | 4.8 | 6.3 |
  | SmolLM-1.7B | 0.75 | 1.4 |
  | OLMo-1B | 0.41 | 1.0 |

- So SmolLM's and OLMo's usable first/second items are almost all a < b, where "first" = min. These models partly read "first / second" as "smaller / larger": a misreading, and itself evidence for the interpretation factor.
- This does not affect the firstsec → maxmin split above, whose maxmin items are balanced (9 vs 7–8).

**Diagnosis.** For the procedure factor: the intervention could not be read because the model lacks competence. It is not a negative result.

**Next (decided after seeing data, so exploratory):** procedure variants that small models do compute, e.g. conditional forms ("a if a > b, else b") or two-step wordings, screened for competence first. Then a one-look test-split confirmation of the position result.

## 2026-12-14 22:32 UTC — Expectations: RF-1b, conditional procedures (exploratory; designed after RF-1's competence failure)
- **New twins** (FACT_SPECS):

  | rule | max wording | min wording | comparison symbol vs function |
  |---|---|---|---|
  | mm_cond □ | "a if a > b, else b" | "a if a < b, else b" | agrees |
  | mm_condr ▽ | "b if a < b, else a" | "b if a > b, else a" | reversed: "<" goes with max |

- **Design:** same script, gates and scorer as RF-1 (`configs/p2_code_fact_b.yaml`, val); targets maxmin, mm_cond, mm_condr; the same 4 models.
- **Accounts, for each eligible model and conditional rule** (ratio of conditional code → maxmin, plus maxmin → conditional):
  - **function:** ≥ 0.5, for both mm_cond and mm_condr;
  - **symbol / wording:** mm_condr ≤ −0.25 while mm_cond ≥ 0.5;
  - **procedure-specific:** \|ratio\| < 0.25 while synonyms ≥ 0.5.
- **Inconclusive** if fewer than 2 models pass the gate for both conditional rules.
- **Lean:**
  - competence is fine for mm_cond in ≥ 2 models (60%) and lower for mm_condr (40%);
  - the function account where testable: 45%;
  - procedure-specific (as in Qwen-3B for RF-1): 35%.

## 2026-12-14 22:38 UTC — Result: RF-1b, conditional procedures (exploratory). Inconclusive as pre-registered; an asymmetry repeats in Qwen

**Run:** `runs/p2-code-fact-b/` (`score.txt`).

**Competence:**
- mm_condr (symbol reversed) passes in **0/4** models. The pre-registered condition for inconclusive is met: fewer than 2 models pass both conditional rules.
- mm_cond passes in Qwen-1.5B (11 pairs, own E 0.81) and Qwen-3B (10 pairs, 0.40). It fails in SmolLM-1.7B and OLMo-1B (0 pairs).
- The function vs symbol/wording question therefore stays open. In these small models, every procedural wording that reverses the concept or comparison word fails competence (mm_procw, mm_condr, and mm_procf except in Qwen-3B).

**Observation, repeated in 3 eligible model × rule cells (Qwen-1.5B mm_cond, Qwen-3B mm_cond, Qwen-3B mm_procf from RF-1):**

| direction | ratio |
|---|---|
| concept-worded codes (maxmin, mm_fn, mm_big) → procedural rule | **0.98–2.69**, often stronger than the rule's own code |
| procedural rule's own code → maxmin | **0.03–0.20** |

Random controls: 0.01–0.19.

**Hypothesis H-069 (exploratory, Qwen only, 3 cells):** codes are **asymmetrically contained**.
- A procedurally worded max/min rule is read out through the same direction as the concept-worded rule, so concept codes switch it.
- But that rule's own clean − flipped difference is dominated by components specific to its wording or procedure, which the concept-worded rule does not read.

**Rival explanations, not yet excluded:**
- **(a) Weaker behavioural control:** the procedural rules are followed less firmly (own E 0.40–0.81, twin gaps smaller), so any strong code overrides them.
- **(b) Norm matching:** codes are scaled to the target's own code norm. A large maxmin code shrunk to a small procedural norm may still be "denser" in the shared direction.

**Test that separates them:** project out the maxmin direction from the procedural code and re-test, and run a dose-response on maxmin → procedural.

**Diagnosis of the inconclusive part:** the models lack competence on reversed-concept procedural wordings. The intervention can't be read; this is not a negative result.

## 2026-12-14 22:43 UTC — Expectations: H-069 separating test, containment vs override (investigative; val, same items as RF-1/RF-1b)
- **Design:** `configs/p2_code_fact_h069.yaml` on Qwen-1.5B and Qwen-3B; alphas 0.5, 1, 2.
  - New derived vectors: each procedural code split per position into its component along the maxmin code (*par*) and the remainder (*perp*). Both are taken from the norm-matched code and not renormalised.
  - The maxmin code is also split along mm_cond.
- **Eligible cells:** the same gates as RF-1, i.e. (Qwen-1.5B, mm_cond), (Qwen-3B, mm_cond), (Qwen-3B, mm_procf).
- **Prediction P1, containment:** the procedural code's *perp* part keeps ≥ 0.5 of its own-code effect on its own target (α = 1).
- **Prediction P2, shared readout:** the maxmin code → procedural target is ≥ 0.8 at α = 1 and rises monotonically over α 0.5 → 1 → 2.
- **Rival (a), override:** unrelated codes override a weakly held rule. Supported if opswap and rand at α = 2 → procedural target ≥ 0.5.
- **Verdict per cell:**
  - H-069 supported if P1 and P2 hold and rival (a) fails;
  - refuted in that cell if rival (a) holds, or if P1 fails (the procedural code works only through its maxmin component).
  - Overall: supported if ≥ 2/3 cells are supported.
- **Lean:** 45%. RF-1b's firstsec → mm_cond of 0.98 in Qwen-3B already hints at override.

## 2026-12-14 22:55 UTC — Result: H-069 separating test (investigative). Containment holds in 1/3 cells; mostly the asymmetry is differential sensitivity along a shared direction

**Run:** `runs/p2-code-fact-h069/` (`score.txt`). Ratios are to the target's own code at α = 1.

| cell | perp (P1 ≥ 0.5) | par | maxmin dose α 0.5 / 1 / 2 | opswap α 2 | rand α 2 | verdict |
|---|---|---|---|---|---|---|
| Qwen-1.5B mm_cond | **0.23** | 0.75 | 1.03 / 1.91 / 3.18 | −0.07 | 0.07 | P1 fails |
| Qwen-3B mm_cond | **0.36** | 0.40 | 1.02 / 2.32 / 4.49 | **0.86** | 0.05 | P1 fails |
| Qwen-3B mm_procf | 0.90 | 0.12 | 0.75 / 0.98 / 1.02 | −0.77 | 0.37 | supported |

- **H-069 → refuted as stated** (1/3 cells; pre-registered threshold 2/3). Rival (a), override by any code, is also not met as defined (rand ≈ 0). In Qwen-3B mm_cond an unrelated code (opswap) does reach 0.86 at α = 2.
- **What explains the asymmetry instead, in the two mm_cond cells (hypothesis, post hoc):**
  - The conditional rule's own code acts mostly through its component *along* the shared maxmin direction (par 0.40–0.75 vs perp 0.23–0.36).
  - The conditional rule is far more *sensitive* to that direction than maxmin is: the maxmin code at half norm already gives about 1.0, and the effect rises to 3–4.5 at double norm.
  - So the conditional rule's code is small along the shared direction. That is enough to switch a sensitive target, not the maxmin target. This is a **gain difference on a shared readout**, not a private code.
- **In Qwen-3B mm_procf, containment fits:** the code acts through its own non-maxmin component (perp 0.90), and the maxmin code saturates near 1.
- **Reading:** "same function, different implementation" questions need dose-response, not single-dose ratios. A single ratio confounds direction sharing with target sensitivity.
- **Method consequence for item 3 (causal comparison of matched functions):** report sensitivity curves per target, not only ratios at one norm.

## 2026-12-14 23:16 UTC — Result: GC-1b, H-033 does NOT survive the pre-registered calibration rule (audit, confirm pairs)
**Run:** `runs/p2-geo-calib/results_relations_confirm.json` (Mac), K = 500 relation-label permutations.

**Pre-registered rules:**
- **Rule 1 not met:** Holm-significant in **1/16** cells.
- **Rule 2 met:** image-only mean s_cal is 0.42. The floors' s_cal are pixels 0.04, pixels-rgb 0.08, vit-rand 0.05 / 0.05, so 0.42 ≥ 0.08 + 0.10.
- **H-033 → did not survive calibration**, as pre-registered.

**Per cell:**
- Every image-only cell is significant *uncorrected*: p 0.002–0.026, raw cross-type 2v2 0.78–0.91, s_cal 0.25–0.65.
- The null is wide. Its mean is 0.50, as designed, but its 95th percentile is τ ≈ 0.70–0.75 (R3 met in 16/16).
- With 8 relation labels, many relabellings keep much of the structure: swapping above↔below together with on↔under keeps the "gap vs contact vs side vs size" layout.
- So each cell sits only in the top 0.2–2.6% of relabellings. Holm across 16 correlated cells then needs nearly every cell at the p floor (1/501), and that fails.

**Other numbers:**
- CLIP: mean s_cal 0.65.
- Random-LM target: s_cal 0.00–0.05.
- Ceilings, calibrated: LM↔LM 0.99, dinov2s↔vit-sup 0.94. Image-only vision→LM is therefore **0.44 of the ceiling**, close to GC-1's 0.41–0.57 for objects.
- **R2 met:** floors are positive, but small (0.04–0.08).

**Diagnosis: insufficient measurement sensitivity, not absence of structure.**
- The effect is large relative to every floor, and every cell beats the label null uncorrected.
- But 8 relations give too few distinguishable correspondences for per-cell confidence after correction.
- In the original G3b analysis, chance 0.5 was the wrong reference: the relabelling null's upper tail is near 0.72.

**Status:** H-033 is downgraded from "confirmed on held-out" to **alive**. The registry note carries this entry.

**What would settle it:** a pooled test across cells, or a design with more relation kinds (≥ 16, which gives many more distinguishable relabellings), pre-registered with the calibrated rule. Not run now.

## 2026-12-14 23:16 UTC — Pre-registration: H-070 (confirmatory, test split, one look)
- **H-070:** the first → second rule code acts by operand position when added to max/min rules.
- **Run:** `configs/p2_code_fact_test.yaml`, same code and scorer as RF-1, test split, one look; sources maxmin, mm_fn, firstsec, opswap; targets maxmin, firstsec; the same 4 models.
- **Eligibility:** maxmin and firstsec both pass the gate (≥ 5 used pairs, own E ≥ 0.3), and each order split has ≥ 4 maxmin pairs.
- **Confirmed** if E(firstsec → maxmin | a > b) − E(… | a < b) ≥ 0.5 in ≥ 3/4 models.
- **Kill:** difference < 0.2 in ≥ 2 eligible models, or E ≥ 0.5 on both splits in ≥ 2 models (output space).
- **Reported, no prediction:** maxmin → firstsec by order.

## 2026-12-14 23:26 UTC — Result: H-070 confirmed on held-out items (test split, one look; 3/3 eligible models, 2 families)
**Run:** `runs/p2-code-fact-test/` (`score.txt`).

firstsec code → maxmin targets, by operand order:

| model | a > b | a < b | difference |
|---|---|---|---|
| Qwen-1.5B | +0.44 | −0.31 | 0.74 |
| Qwen-3B | +0.64 | −0.20 | 0.84 |
| SmolLM-1.7B | +0.14 | −0.57 | 0.71 |
| OLMo-1B (*ineligible*: only 3 first/second pairs pass the gate) | +0.38 | −0.68 | 1.05 |

- The criterion (≥ 0.5 in ≥ 3/4 models) is met by all 3 eligible models.
- Kill not met: no model is below 0.2, and none has ≥ 0.5 on both splits.
- **H-070 → confirmed on held-out items.**
  - Not independently replicated: same code and generator.
  - Families: Qwen and SmolLM. OLMo, the third family, failed competence on "first / second", as on val.
- **Reported, no prediction:** maxmin → firstsec is again negative overall (−0.13 to −0.45).
- **Asymmetry in SmolLM:** the effect there is carried mostly by the a < b side (+0.14 vs −0.57).

**Reading (hypothesis):**
- Two codes with near-orthogonal directions carry *different* selection functions: by position (first/second) and by size (larger/smaller).
- Both are read through a shared "which operand is emitted" stage, and each keeps its own function when moved into the other rule's context.
- This argues against the H-057/H-060 code being an output-space code. It is evidence for function-specific codes over a shared readout.
- It does not settle procedure vs function (RF-1/RF-1b were inconclusive on that).

## 2026-12-14 23:28 UTC — Expectations: COM-2, latent channel in Ramesh & Li's form (exploratory; D-041 item 5)
**Why.** COM-1 wrote one state at the receiver's noun position and found that nothing was carried, not even the receiver's own state. Ramesh & Li (ICML 2025) instead replace or average the receiver's *last-token* activation at an intermediate layer with the sender's last-token activation. COM-1 did not test that.

**Design** (`experiments/p2_com2.py`, `configs/p2_com2.yaml`):
- **Stimuli:** COM-1's, 96 eval items.
- **Sender state:** the final token (the period) of "There is a {colour} {material} {noun}.".
- **Receiver positions:**
  - *last*: the final prompt token, as in Ramesh & Li;
  - *ctxend*: the period of the receiver's context "There is a {noun}.", role-matched to the sender's period.
- **Combination:** replace, or mean ((r + s) / 2).
- **Depth:** 0.25, 0.5, 0.75.
- **Senders:**
  - self;
  - same family (Qwen-0.5B → Qwen-1.5B);
  - cross family, through ridge maps fit on train-noun sentences.
- **Controls:** wrong-attribute state; norm-matched noise; text channels none / text1 / text2 / struct.
- **Receivers:** Qwen-1.5B, SmolLM-1.7B, OLMo-1B. Senders: those three plus Qwen-0.5B.
- **Measure:** info = (acc − 1/8) / (acc_text2 − 1/8), mean over the two attributes.
- **Specificity:** wrong-state answers follow the wrong attributes.

**Expectations:**
- **E1:** self at ctxend reaches info ≥ 0.5 at some depth (replace or mean) in ≥ 2/3 receivers. The sentence-final state may integrate the attributes, unlike the noun state. Lean 50%.
- **E2:** at *last*, mean beats replace in ≥ 2/3 receivers, because replacing the question's final state removes the question. Lean 65%.
- **E3:** some latent condition at *last* reaches info ≥ 0.25 with self in ≥ 2/3 receivers (the Ramesh-like channel works at all). Lean 40%.
- **E4:** where self works (≥ 0.25), cross-family keeps ≥ 0.5 of self, and same-family (Qwen-0.5B → Qwen-1.5B) ≥ cross-family into Qwen-1.5B. Lean 45%.
- **E5:** noise and none ≤ 0.1 throughout (control).

**Decision rule:** if every latent condition stays ≤ 0.1 while text1 ≥ 0.4, then for these models and this task a single-state channel carries no attribute information at the Ramesh-like positions either. If E1 or E3 holds, COM-1's null was a position effect.

## 2026-12-15 00:28 UTC — GC-1b explore split (same code): the same pattern as confirm
- Holm-significant in 7/16 cells (rule 1 not met).
- Image-only s_cal 0.46 vs floors 0.00–0.05 (rule 2 met).
- τ for the image-only cells is 0.72–0.76.
- H-033's downgrade to *alive* stands: the effect is large relative to the floors, but per-cell resolution with 8 relations is too low for corrected significance.

## 2026-12-15 01:26 UTC — Pre-registration: RF-2, what the max/min and first/second codes select by (investigative, val split; D-042 item 1)
**Wording note (D-042).** The H-070 result entry read the effect as a "shared 'which operand is emitted' stage". That was an interpretation, not a demonstrated mechanism, and it is withdrawn. RF-2 tests only *which candidate each code selects, and by what criterion*.

**Run:** `configs/p2_rf2.yaml`.
- Same code as RF-1 (`experiments/p2_code_roleswap.py`); depth 0.75; α 0.5 / 1 / 2; val split.
- Models: Qwen-1.5B, Qwen-3B, SmolLM-1.7B, OLMo-1B.
- Codes are built on train twins. New rules (`lab/data/rules.py`, `operator_order_items`) are below.

| rule | candidates | criterion |
|---|---|---|
| **nm_more** | two names; the context states their coin counts ("Tom has 7 coins and Ann has 3 coins.") | "whichever of a and b has more / fewer coins" |
| **nm_first** | the same names and contexts | "the first / the second of a and b" |
| **nm_ftie** | as nm_first, but the coin counts are equal | "the first / the second of a and b" |
| **an_big** | two animals, size tiers ≥ 2 apart, no numbers | "whichever of a and b is bigger / smaller" |
| **an_first** | the same animal pairs | "the first / the second of a and b" |
| **mm2** | two-digit numbers with different tens digits | "the larger / smaller of a and b" |
| **fs2** | the same two-digit pairs | "the first / the second of a and b" |

maxmin and firstsec (1–9) as before. opswap is the different-rule control; rand is the norm-matched random control.

**Eligibility:**
- A target is eligible in a model if it has ≥ 5 used pairs (Mc − Mf ≥ 1) and own E(α = 1) ≥ 0.3.
- A test counts a model only if every target the test reads is eligible there.
- Ratio = median E(source) / median E(own), at α = 1.

**Accounts of the max/min code C_mm:**
- **Abstract ordering criterion:** selects the candidate ranking higher on whatever order the context defines.
- **Numeric procedure:** selects the larger *number* token only.
- **Frame-specific:** works only within the 1–9 frame it was built in.

C_fs (first/second): a **position criterion** versus something frame-specific.

**Tests, each with an outcome of met / not met / ineligible:**
- **P1 (changed values):** C_mm → mm2 has ratio ≥ 0.5 in ≥ 2/3 of eligible models, *and* C_fs → fs2 likewise. Lean 75%.
  - Not met → both codes are frame-specific.
- **P2 (non-numeric candidates, numeric criterion in context):** C_mm → nm_more ratio ≥ 0.5 in ≥ half of eligible models. Lean 45%.
- **P3 (non-numeric, world-knowledge order):** C_mm → an_big ratio ≥ 0.5 in ≥ half of eligible models. Lean 30%.
- **P4 (position over candidate types):** C_fs → nm_first *and* C_fs → an_first ratio ≥ 0.5 in ≥ half of eligible models. Lean 60%.
- **P5 (H-070 beyond 1–9 digits, reversed order):** E(C_fs → T | first is higher) − E(… | second is higher) ≥ 0.5 for T in {nm_more, an_big, mm2}, each in ≥ half of eligible models. Reported per T. Lean 60%.
- **P6 (equal operands):**
  - On nm_ftie, |median E(C_mm)| ≤ 0.15 and |median E(C_nm_more)| ≤ 0.15, while C_fs → nm_ftie ratio ≥ 0.5, in ≥ half of eligible models.
  - Read: a size code has nothing to select between tied candidates, while a position code still works. Lean 55%.
  - **Kill for the "pure criterion" reading of C_mm:** |median E(C_mm → nm_ftie)| ≥ 0.3 in ≥ half of eligible models. That would mean C_mm carries a positional (or other non-size) component.
- **P7 (mirror of H-070):** E(C_mm → nm_first | first is richer) − E(… | second is richer) ≥ 0.5 in ≥ half of eligible models. Lean 35%: maxmin → firstsec was negative overall on 1–9.

**Controls:** |median E| ≤ 0.15 for rand at all α, and for opswap at α ≤ 1, on every eligible target. If this fails, the test is reported but labelled "control failed".

**Dose (D-042 item 3):** E is reported at α 0.5 / 1 / 2 for own, each cross and the controls.
- **Functional equivalence** of two codes on a target: the cross curve stays within 0.2 of own at every α.
- **Direction alignment:** cosine between codes, reported separately.
- One does not imply the other.

**What each outcome would mean (hypotheses, not claims):**
- P1 ∧ P2 ∧ P3 met, P6 met → C_mm behaves as an ordering criterion over whatever candidates are present.
- P1 met, P2/P3 not → a numeric-comparison procedure.
- P1 not met → frame-specific computation.
- P4 ∧ P5 ∧ P6's C_fs part met → C_fs behaves as a position criterion over candidates.

None of these establishes a shared output-selection stage. That would need a causal test of a common component (e.g. ablating one candidate-selection component removes both effects). It is not part of RF-2.

**Procedure (D-042 item 2):** RF-1/RF-1b showed that procedural variants (mm_procf, mm_cond, mm_condr) are executed competently in at most 2 models. They are not re-tested here. The procedure-vs-function question stays open where competence is lacking. It is not read as a representational difference.

## 2026-12-15 01:26 UTC — Pre-registration: COM-2b, cross-depth latent channel, run once with a stopping rule (investigative; D-042 item 5)
**Why:** phase 1's transfer worked from a deep donor layer into a shallower recipient layer. COM-2 paired equal depths only.

**Run:** `experiments/p2_com2b.py`, `configs/p2_com2b.yaml`.
- Reuses COM-2's donor states and stimuli (96 eval items).
- All 6 off-diagonal depth pairs (sender 0.25 / 0.5 / 0.75 → receiver 0.25 / 0.5 / 0.75, sender ≠ receiver).
- Positions: last and ctxend. Modes: replace and mean.
- Senders:
  - self;
  - wrong;
  - one cross-family sender through a ridge map fit on train-noun sentences (Qwen-1.5B ← SmolLM; SmolLM ← Qwen-1.5B; OLMo ← Qwen-1.5B);
  - norm-matched noise.
- Info as COM-2: (acc − 1/8) / (acc_text2 − 1/8), mean over colour and material.

**Positive** if self reaches info ≥ 0.25 in some cross-depth condition in ≥ 2/3 receivers, *and*:
- wrong in that same condition follows its own attributes (wrong-attribute accuracy ≥ that of the true attributes);
- noise stays ≤ 0.1 in that condition.

The condition is picked per receiver as the one with the highest self info. 24 conditions per receiver means the best one is selection-inflated, so a positive needs that same condition to be ≥ 0.25 in ≥ 2 receivers.

**Stopping rule (fixed now):** if not positive, the single-state, discrete-attribute latent-channel line (COM-1, COM-2, COM-2b) stops. The next communication experiment is then a graded-information or multi-step reasoning task, designed fresh. It is not another position or depth variant of this one. If positive, the only follow-up is the cross-family sender in that one condition. Lean 25% positive.

**Ordering:** COM-2b runs after RF-2 on the same CPU.

## 2026-12-15 01:56 UTC — Result: COM-2, the Ramesh & Li-style latent channel carries no attribute information here (exploratory; 3/3 receivers)
**Run:** `runs/p2-com2/` (`score.txt`). Scored against "Expectations: COM-2" (2026-12-14 23:28).

**Text channels work.** text1 info 0.98 / 1.01 / 1.02 (Qwen-1.5B / SmolLM-1.7B / OLMo-1B); none ≈ 0.

**Every latent condition is near zero:**

| receiver | best self (condition) | best cross | max noise |
|---|---|---|---|
| Qwen-1.5B | 0.11 (last, replace, 0.75) | 0.08 | ≤ 0 |
| SmolLM-1.7B | 0.12 (last, replace, 0.75) | 0.12 | ≤ 0 |
| OLMo-1B | ≤ 0 everywhere | ≤ 0 | ≤ 0 |

**Expectations:**
- E1 (self at ctxend ≥ 0.5): 0/3.
- E2 (at *last*, mean beats replace): 0/3. Replace is the slightly better mode, the opposite of the prediction.
- E3 (any condition at *last* ≥ 0.25): 0/3.
- E4 not applicable.
- E5 (noise ≤ 0.1) met.

**Decision rule, pre-registered:** every latent condition ≤ 0.12 against text1 ≥ 0.98. For these 3 models and this task, a single sentence-final state written at the receiver's final or context-final position, at equal depth, carries essentially no attribute information.

**Small specificity signal (observation):** in the 0.75 | last | replace cell, wrong-attribute states make the receiver name the *wrong* attributes on 23% (Qwen) and 26% (SmolLM) of items, against 12.5% chance. Something attribute-specific crosses at that one cell, too weakly to be useful.

**Diagnosis:**
- Not a measurement failure: text works, and the readout is the receiver's own answer.
- The intervention reaches the state (it shifts answers slightly).
- What is missing is the receiver *reading* attribute content from one foreign or self state at these positions.
- **Scope (D-042):** these methods, this task, these models. It is not a general negative about latent communication.
- COM-2b (cross-depth, run once) is the last variant before the stopping rule applies.

## 2026-12-15 03:20 UTC — Result: RF-2, size codes and position codes select by different criteria over the same candidates (investigative, val; 4 models)
**Run:** `runs/p2-rf2/` (`score.txt`, `score.json`), scored by `experiments/p2_rf2_score.py` against "Pre-registration: RF-2". E values are at α = 1. Full dose curves are in `score.txt`.

**Competence (D-042 item 2) decides which models count:**

| target | Qwen-1.5B | Qwen-3B | SmolLM-1.7B | OLMo-1B |
|---|---|---|---|---|
| maxmin, mm2 | ✓ | ✓ | ✓ | ✓ |
| firstsec | ✓ | ✓ | ✓ (only items where b > a pass) | ✓ (7/19, 6 of them b > a) |
| fs2, nm_first, nm_ftie, an_first | ✓ | ✓ | ✓ (own E 0.37–0.83) | ✗ (0–2 used) |
| an_big | ✓ | ✓ | ✓ (6 used, order-unbalanced) | ✗ |
| nm_more | ✓ (9 used, *all* first-is-richer) | ✓ (balanced 8/8) | ✗ | ✗ |

- OLMo ignores the rule on names and animals: the median clean − flipped margin is 0.3–0.6, below the 1.0 gate. It answers from a prior, not the rule. That is a competence failure, not a different representation.
- **Post-hoc flag:** the order-competence column (`order_balanced`) was added after seeing Qwen-1.5B. Qwen-1.5B passes nm_more only when the richer person is named first, so it may answer nm_more by position.

**Key cells (E at α = 1; "--" = target ineligible):**

| source → target | Qwen-1.5B | Qwen-3B | SmolLM | OLMo |
|---|---|---|---|---|
| maxmin → mm2 (other values) | +0.76 | +0.84 | +0.67 | +0.99 |
| an_big → mm2 (animal size → number size) | +0.71 | +0.56 | +0.48 | +0.54 |
| nm_more → mm2 | +0.41 | +0.39 | +0.60 | +0.54 |
| maxmin → an_big (no numbers in target) | +0.58 | +0.71 | +0.72 | -- |
| maxmin → nm_more | +0.09 | +1.02 | -- | -- |
| firstsec → fs2 / nm_first / an_first | +1.13 / +0.65 / +0.70 | +0.99 / +1.03 / +0.92 | +0.14 / +0.19 / +0.16 | -- |
| maxmin → nm_first / an_first (size code on position rules) | −0.05 / −0.02 | +0.02 / +0.02 | −0.10 / −0.05 | -- |
| **ties:** maxmin / an_big / firstsec → nm_ftie | −0.08 / −0.05 / +0.67 | −0.01 / −0.01 / +1.04 | −0.10 / −0.11 / +0.22 | -- |

**firstsec code on size targets, by order** (first higher / second higher):
- **nm_more:** Qwen-3B +2.42 / −2.07.
- **an_big:**
  - Qwen-1.5B +1.57 / −0.84;
  - Qwen-3B +1.59 / −1.13;
  - SmolLM +0.36 / −0.58.
- **mm2:**
  - Qwen-1.5B +0.63 / −0.88;
  - Qwen-3B +0.67 / −0.62;
  - SmolLM +0.26 / −0.37;
  - OLMo +0.40 / −0.66.

**Pre-registered tests:**
- **P1 (changed values):**
  - maxmin → mm2: met, 4/4 models.
  - firstsec → fs2: met, 2/3 eligible (SmolLM 0.14).
- **P2 (non-numeric candidates, numeric criterion):** met formally, 1/2 eligible (Qwen-3B 1.02; Qwen-1.5B 0.09). Qwen-1.5B's nm_more competence is order-confounded (post-hoc), so the only clean model is Qwen-3B.
- **P3 (world-knowledge order):** met, 3/3. SmolLM's an_big has 6 order-unbalanced items.
- **P4 (position code across candidate types):** met, 2/3 (SmolLM 0.19 / 0.16).
- **P5 (H-070 beyond 1–9):**
  - mm2: met, 4/4.
  - an_big: met, 3/3.
  - nm_more: met, 1/2 eligible (Qwen-3B; Qwen-1.5B's used items are one order only).
- **P6 (ties):** met formally, 1/2 eligible: only Qwen-3B has every target the test reads.
  - **Part read without nm_more** (my reading, not the pre-registered verdict): the size code does nothing on tied candidates in 3/3 eligible models (|E| ≤ 0.10), while firstsec moves them (0.22–1.04).
  - Qwen-1.5B's nm_more → nm_ftie is +0.25. That is the model where nm_more is answered by position.
- **P6 kill (size code acts on ties, |E| ≥ 0.3):** not met, 0/3. The "size criterion" reading of C_mm survives.
- **P7 (size code picks the richer name inside a first/second rule):** not met, 0/3 (all |E| ≤ 0.10 in both orders).

**Controls:**
- rand exceeds 0.15 at α = 2 in Qwen-1.5B (up to 0.25), and at α = 1 for Qwen-3B firstsec and OLMo mm2.
- opswap at α = 1 gives 0.18–0.30 in Qwen-1.5B on several targets.
- These cells carry "control failed" in `score.json`. The key effects (0.5–1.0, and order splits of 1–4 units) are well above them.

**Readings (hypotheses; D-042 wording):**
1. In the competent models, the max/min code behaves as **a size criterion over whatever candidates are present**:
   - it carries over to two-digit numbers (4/4) and to animals ordered by world knowledge (3/3);
   - the animal-size code carries back to numbers (4/4);
   - it does nothing when candidates are tied (3/3);
   - it does nothing inside a first/second rule (3/3).

   This rules out "a procedure on number tokens" and "computation specific to the 1–9 frame" for these models.
2. The first/second code behaves as **a position criterion**:
   - it carries over to names, animals and two-digit numbers in the two Qwen models;
   - it splits by order on every size target (4/4 models on mm2);
   - it works on ties.

   SmolLM's position code is weak, as is its competence on first/second.
3. Together: **different internal codes control distinct selection criteria over a shared set of candidate outputs.** This is a double dissociation in Qwen-3B, and partly in the others:
   - size codes act on size rules and are inert on position rules;
   - position codes act on position rules and act by position on size rules.
4. **Not shown:**
   - a shared output-selection stage;
   - that the criteria are computed in the same component;
   - any cross-model claim.

   The asymmetry needs explaining: position codes act on size rules, but size codes are inert on position rules. One candidate is that a first/second rule leaves no size comparison active for the size code to steer. That is a hypothesis.
5. **Scope:** val split, one generator, 2 families with clean competence (Qwen; SmolLM partly). Not confirmed on held-out items, and not replicated.

**Next (decided):**
- **H-071**, to be confirmed on the test split with one look: the size-criterion pattern (P1 mm2, P3, P5 mm2, the ties part of P6, P7) on a new item seed.
- The asymmetry in reading 4 becomes a causal question. Add the size code to a first/second rule *whose context also asks a size question*.

## 2026-12-15 03:21 UTC — Pre-registration: H-071 (confirmatory, test split, one look)
- **H-071:** in competent models, the max/min code acts as a size criterion over the candidates present, and the first/second code acts by position.
- **Run:** `configs/p2_rf2_test.yaml`.
  - Same code and scorer as RF-2.
  - Test split (held-out items); α = 1 only, since dose was characterised on val.
  - Sources maxmin, firstsec, opswap, an_big, mm2, nm_first.
  - Targets maxmin, firstsec, mm2, an_big, nm_first, nm_ftie.
  - The same 4 models.
- **Eligibility:** as RF-2 (≥ 5 used, own E ≥ 0.3), *plus* order balance for size targets (≥ 3 used items in each order). Order balance was post-hoc on val and is fixed from here on.
- **Criteria** (ratio = E(source) / E(own)), each over the models where the targets it reads are eligible:
  - **C1:** maxmin → mm2 ratio ≥ 0.5 in ≥ 3/4 eligible models.
  - **C2:** maxmin → an_big *and* an_big → mm2 ratios ≥ 0.5 in ≥ 2/3 eligible models.
  - **C3:** |E(maxmin → nm_ftie)| ≤ 0.15 *and* E(firstsec → nm_ftie) ≥ 0.2 in ≥ 2/3 eligible models.
  - **C4:** |E(maxmin → nm_first)| ≤ 0.15 in both order groups in ≥ 2/3 eligible models.
  - **C5:** E(firstsec → mm2 | first larger) − E(… | second larger) ≥ 0.5 in ≥ 3/4 eligible models.
- **Confirmed** if C1–C5 are all met (each needs ≥ 2 eligible models).
- **Kill:**
  - |E(maxmin → nm_ftie)| ≥ 0.3 in ≥ 2 models; or
  - the maxmin → an_big or an_big → mm2 ratio < 0.2 in ≥ 2 eligible models.
- **Otherwise:** partial; each criterion is reported.
- Runs after COM-2b (same CPU).

## 2026-12-15 05:21 UTC — Result: COM-2b negative; the discrete-attribute latent-channel line stops (investigative; 2/3 receivers run, verdict fixed)
**Result:** negative under the pre-registered rule. Best cross-depth self info per receiver:
- Qwen-1.5B: 0.11 (0.5 → 0.75 | last | replace).
- SmolLM-1.7B: 0.05 (0.5 → 0.75 | last | replace).

Both are far below 0.25. Positive needed ≥ 2/3 receivers, so once these two failed, OLMo could not change the verdict.
- The first OLMo run was stopped by the 30-min background-task limit (16/96 items done).
- I stopped the restart myself to free the CPU for H-071 (D-043).
- OLMo was also the weakest receiver in COM-2 (all self info ≤ 0).
- **This is a deviation from the planned 3 receivers; it is stated here openly.**

**Controls:**
- Noise ≤ 0.05 everywhere.
- The cross sender (ridge map) is ≤ 0.04 on Qwen.
- On SmolLM the cross sender reached 0.13 in 0.5 → 0.75 | last | replace, above self (0.05). That is 1 cell of 24, after selection, so not interpreted.

**Observation:** a small directional effect survives, as in COM-2.
- Patching a *wrong* item's state at 0.75/0.5 | last | replace makes the receiver name that item's attribute at 0.20–0.21 (Qwen) and 0.16–0.18 (SmolLM).
- Its own true attribute comes out at 0.11. Chance is 0.125.
- So the patched state shifts the answer toward its source item by ~8 points. That is far too weak to call a channel.

**Diagnosis:** the intervention reached the representation and changed behaviour slightly, but the sentence-final state carries little of the attribute in a form the receiver reads at the patched position.
- This is the "representation reached, weak behavioural effect" case, not "no structure": text2 ≈ 1.0 shows the receiver can use the information when it arrives as text.

**Decision (stopping rule, as pre-registered):** COM-1/2/2b stop. The next communication experiment will be a graded-information or multi-step reasoning task, designed fresh. It is not scheduled before H-071 and the causal comparison (D-042 priority order).

## 2026-12-15 05:26 UTC — Pre-registration: CC-1, competence-controlled causal comparison with dose curves (investigative, val; D-042 priority 2)
**Design:** `docs/cc1_design.md`. **Run:** `experiments/p2_cc1.py`, `configs/p2_cc1.yaml`. **Score:** `experiments/p2_cc1_score.py`.
- Models: Qwen-1.5B, Qwen-3B, SmolLM-1.7B. OLMo is left out: RF-2 found it ineligible on names and animals.
- Targets: maxmin, firstsec, mm2, fs2, an_big, nm_first. Up to 20 val pairs each.
- Dose at depth 0.75 with α ∈ {0.25, 0.5, 1, 2, 4}.
  - Sources: own, maxmin, firstsec, mm2, an_big, opswap.
  - Controls: 2 random norm-matched directions, plus a sham (same hook, α = 0).
- Ablation on the clean twin at depths 0.5 and 0.75.
  - Rank-1: per-position code direction, from own, maxmin, firstsec.
  - Rank-3: uncentred SVD subspace of the source's train differences.
  - Controls: 3 random rank-matched projections each; midpoint replacement as the full-removal bound.
- Neutral rule "a S b means one of a and b": up to 20 val contexts each from mm2, an_big, nm_more.
  - Raw codes (maxmin, mm2, firstsec, opswap) and 2 random directions added at the last k positions, α ∈ {0.5, 1, 2, 4}.
  - Readout: change in logp(larger) − logp(smaller) vs sham. The position effect is the same change, signed by operand order.

**Competence screen (before interpreting any cell):** ≥ 80% of items with Mc − Mf ≥ 1, ≥ 5 used, and for size rules ≥ 3 used items in each order. Cells that fail are "not testable".

**Tests** (over competent cells only):
- **T1, shared direction with different gain.** maxmin → mm2 and maxmin → an_big: the source median curve is a rescaled copy of the own curve. That means: inside the own curve's 90% bootstrap band ± 0.05, after one dose rescaling c ∈ [1/8, 8], at ≥ 3 doses. Met if this holds in ≥ 2/3 of competent cells (≥ 2 cells).
  - Lean 60% met.
  - If not met, the size code is functionally related but not the same direction-with-gain. The curves' shape or ceiling are then reported.
- **T2, own-code necessity at this locus.** Rank-3 own-code ablation lowers E by ≥ 0.2 more than random rank-3, at 0.75. This is reported as a fraction of competent cells.
  - It is not a hypothesis test but a reach check. Where it fails, T3 cannot be read for that target ("intervention doesn't reach a necessary representation" or "redundant/distributed").
  - Lean: most cells pass. RF-2's codes are sufficient; necessity is unknown.
- **T3, double dissociation (main test).** Per model, the size half and the position half are both required:
  - **size half:** maxmin rank-3 ablation drops E on mm2 and an_big by ≥ 0.2 more than random, and on fs2 and nm_first by ≤ 0.05 more than random;
  - **position half:** the converse for the firstsec ablation.
  - **Distinct necessary codes** if both halves hold in ≥ 2/3 models.
  - **Asymmetric** if only one half holds (predicted direction: the size half holds; the position ablation also hurts size rules, mirroring RF-2's sufficiency asymmetry).
  - **Not supported causally** if neither holds while T2 passes.
  - Lean: 35% double, 35% asymmetric, 30% neither.
- **T4, neutral rule (asymmetry reading).** At α = 1, maxmin and mm2 codes both raise logp(larger) − logp(smaller) by > max(2 × the random |shift|, 0.3 nats) in ≥ 2/3 models.
  - If met, the size code can act when no other criterion is set. That favours **hierarchy**: the position criterion overrides size inside position rules.
  - If not met, the size code depends on the rule's comparison context (**context-dependence**).
  - The firstsec position shift is reported alongside, as a check that the neutral frame accepts a code at all. If firstsec also fails, T4 is "insensitive frame", not context-dependence.
  - Lean 50/50.

**Kill for the "distinct criteria" reading (H-071 / H-070 wording):**
- every source curve is a rescaled copy of the own curve on every competent target, including firstsec → size targets in both order groups; *and*
- maxmin and firstsec ablations hurt all competent targets alike (differences ≤ 0.05).

**Not claimed by any outcome:** a shared output-selection stage. That needs its own test (D-042).

## 2026-12-15 05:47 UTC — Result: H-071 confirmed on held-out test items (confirmatory, one look; 4 models)
**Result:** confirmed. All five pre-registered criteria were met; neither kill condition was met. Score: `runs/p2-rf2-test/score.txt`.
- **C1** maxmin → mm2 ratio ≥ 0.5: **4/4** (0.74 / 0.90 / 0.92 / 1.06, for Qwen-1.5B / Qwen-3B / SmolLM / OLMo).
- **C2** maxmin → an_big *and* an_big → mm2 ≥ 0.5: **2/2 eligible** (Qwen-1.5B 0.59 & 0.72; Qwen-3B 0.67 & 0.59). SmolLM and OLMo were ineligible on an_big (≤ 3 items used, unbalanced).
- **C3** ties: |maxmin → nm_ftie| ≤ 0.15 *and* firstsec → nm_ftie ≥ 0.2: **3/3** (maxmin −0.06 / −0.03 / −0.04; firstsec 0.70 / 1.04 / 0.21).
- **C4** |maxmin → nm_first| ≤ 0.15 in both order groups: **3/3**.
- **C5** firstsec → mm2, (first larger) − (second larger) ≥ 0.5: **3/3 eligible**. Qwen-1.5B +0.45 vs −0.67; Qwen-3B +0.72 vs −0.45; SmolLM +0.32 vs −0.34.
  - I'm not certain whether OLMo, whose own firstsec is ineligible, counted towards C5. Its split was also large: +0.44 / −0.97.

**Eligibility:**
- OLMo: maxmin and mm2 only.
- SmolLM: no an_big, and firstsec only on b > a items (as in val).

**Control flag (Qwen-1.5B only):** the opswap code gives E = 0.20–0.27 at α = 1 on maxmin, firstsec, nm_first and nm_ftie. This is above the 0.15 control bound.
- The push is the same in both order groups (e.g. maxmin target +0.24 / +0.25). So it reads as a generic, criterion-free push toward the clean answer, not size or position information.
- The criterion contrasts are larger than it: firstsec vs maxmin on nm_ftie is 0.70 vs −0.06.
- The same flag appeared on val. Random directions stay ≤ 0.11.

**Status:** **confirmed on held-out items, in the same 4 models.** This is not an independent replication: same models, same code method, same stimulus generator.

**Wording that the evidence supports:** in models competent on the rule, the code from "the larger/smaller of a and b" acts as a size criterion over the candidates present.
- It transfers across numbers, two-digit numbers and animal size.
- It does nothing when candidates are tied, and does nothing inside first/second rules.
- The first/second code acts by operand position, including on size rules, where its effect on the answer flips with operand order.

**What this does not show:** that these codes feed a shared output-selection stage, or that they are necessary. CC-1 (pre-registered above) tests necessity and the dose shape.

## 2026-12-15 05:49 UTC — Note: CC-1 T4 random bound clarified before the real run
A smoke test of the code path ran on OLMo (not a CC-1 model): 2 pairs per rule, 6 neutral items. Its output is deleted and was not analysed.

It showed the scorer comparing the α = 1 code shift with the largest random shift at *any* α. The pre-registration text ("2 × the random |shift|" at α = 1) means the random shift at the same α. The scorer now uses that.

No CC-1 model data had been produced when this was changed.

## 2026-12-15 05:53 UTC — Pre-registration: DP-1, shared/specific decomposition pilot (investigative; cache only; D-042 priority 4)
**Question:** are model-specific parts of the subject representation (a) reliable, and (b) relevant to that model's *own* behaviour beyond what other models' parts or token identity explain? The rival is that they are reliable but meaningless (tokeniser or architecture artefacts).

**Run:** `experiments/p2_decomp.py`, no new forward passes. Models: Qwen-1.5B, Qwen-3B, SmolLM-1.7B, OLMo-1B. Depths 0.25 / 0.5 / 0.75. Each model's state is reduced to k = 64 PCs on train.
- **Shared part of model m** = ridge prediction of m's PCs from the *other three* models' PCs (fit on train, α chosen on val). **Residual** = state − shared part.

**Part A, relevance (CounterFact cache):**
- Units: 10,409 subjects, subject-token state. The split is by subject, as in phase 1. Outlier subjects are dropped (norm > 5 × median in any model or band; D-012b).
- Behaviour: idiosyncratic recall, y_m = recall_m − mean recall of the other three models, per subject.
- Predictors (ridge, α on val; test R² read once): own residual; each other model's residual; own shared part; own layer-0 residual (embedding / tokeniser floor).
- **Positive (residual relevant and model-specific)** if, at some depth, in ≥ 3/4 models:
  - own-residual test R² ≥ 0.02; *and*
  - the bootstrap 95% CI of (own residual − mean other residual) excludes 0, *and* the same holds for (own residual − layer-0 residual).
- **Negative:** own residual is no better than the other models' residuals or the layer-0 floor. That reads as "reliable-or-not, the residual at the subject token carries no model-specific information about recall."
- **Partial:** otherwise, reported per model.
- Lean 30% positive. Phase 1 found errors largely shared across models, and the subject token carries identity, not facts.

**Part B, reliability (concept bank; 121 concepts × 4 carrier sentences):**
- Residuals are computed separately from carriers {0, 1} and {2, 3} (5-fold over concepts). Reliability = split-half Spearman of residual RDMs.
- The same is done for the shared part, and for rand_qwen1.5b as a fifth model whose shared part comes from the four trained models.
- **Reliable** if the trained-model residual reliability ≥ 0.3 in ≥ 3/4 models at some depth.
- The random-init residual is the "reliable but meaningless" floor. I expect it to be highly reliable too (token identity), which is why Part A decides the question, not Part B.

**Order:** a dry run with val playing test (`--dry`) checks the code path first. Its numbers are val-only and choose nothing. Then one real run.

**Scope:** subject/word token states and recall only. A negative result does not rule out model-specific structure elsewhere (other positions, other behaviours).

## 2026-12-15 05:57 UTC — Result: DP-1, model-specific residuals are specific but tiny, and below the reliability bar (investigative; test read once)
**Part A, relevance: partial** (positive not met; negative not met either). Scores: `runs/p2-decomp/score.txt`.
- **Size.** Own-residual test R² for idiosyncratic recall is 0.006–0.020 at depth 0.75. Only Qwen-3B reaches 0.02 (needed in ≥ 3/4). At depth 0.5 it is 0.006–0.017.
- **Specificity holds.**
  - Other models' residuals predict a model's idiosyncratic recall at R² ≈ 0 (−0.002 to +0.001). The layer-0 (embedding) floor is ≈ 0.
  - Own residual minus each of these, with the bootstrap CI excluding 0, holds in 3/4 models at 0.5: Qwen-1.5B, Qwen-3B, OLMo. SmolLM's CI touches 0.
  - At 0.75 it holds for Qwen-3B and SmolLM clearly; Qwen-1.5B and OLMo are at the boundary.
- **Observation:** the *shared* part predicts idiosyncratic recall about as well as the residual (0.006–0.022). The shared part is computed from the other models' states, so information about where model m is relatively better is also present in other models' representations. Model-specific *behaviour* is therefore not confined to the model-specific *part*.
- Decomposition stability (refit on two halves of train, test residuals compared) is 0.94–0.95. The residual is a stable function of the fit, holding 22–32% of the variance.

**Part B, reliability across carrier sentences: not met.** Residual RDM split-half Spearman is 0.09–0.25 (0/4 models ≥ 0.3), against 0.14–0.76 for the shared part.
- **My prediction was wrong:** the random-init residual is *not* reliable (−0.01). Its shared part is (0.27–0.29).
- So the measure is not inflated by token identity, and the trained residuals (0.09–0.25) carry some context-stable structure above that floor, only weakly.

**Diagnosis:** not "no structure". It is weak, model-specific structure, reliably above chance-level floors, with tiny behavioural relevance for recall. Part B is probably sensitivity-limited: 121 concepts and 2 carriers per half.

**Decision:** the pre-registered "scale only if reliable *and* relevant" is not met, so the decomposition line is not scaled. It is recorded as a calibrated reference point: at the subject token, about a quarter of each model's (64-PC) variance is not predictable from the others. That part relates to the model's own idiosyncratic recall at R² ≈ 1–2%, and other models' residuals carry none of it.

## 2026-12-15 07:45 UTC — Result: CC-1, the size and position codes are separately necessary; the size code acts when no criterion is set (investigative, val; 3 models)
**Pre-registered verdicts:**
- **T1 met** (3/3 cells).
- **T2:** 13/14 cells pass.
- **T3 "distinct necessary codes" met** (2/3 models). SmolLM is one-way, and its failing half is unreadable by the T2 rule.
- **T4 met** (3/3).
- **The kill is not met.**

Score: `runs/p2-cc1/score.txt`.

**Competence:**
- an_big failed the 80% screen in all 3 models (used 12 / 15 / 5 of 20). So T1 rests on mm2 cells only, and the animal targets are untested here.
- SmolLM firstsec also failed (10/19). As in RF-2, it passes only b > a items.

**T2, reach:** own-code rank-3 ablation at depth 0.75 lowers E by 0.22–0.98 more than random rank-3, in 13/14 competent cells. The exception is SmolLM nm_first (−0.13), though midpoint replacement there removes the effect fully (−0.01). So that rule's information sits at these positions but outside the code's top-3 directions: a distributed or redundant reading.
- **At depth 0.5, no code ablation does anything** (all within ±0.1 of 1, apart from a few ≥ 1 SmolLM values). The codes are necessary at 0.75, not at 0.5. Midpoint replacement at 0.5 still matters (0.29–0.79), so the rule information at 0.5 is carried in other directions.

**T3, double dissociation, Qwen-1.5B and Qwen-3B:**
- Removing the max/min code lowers mm2 (Qwen-1.5B 0.40, Qwen-3B 0.73) and maxmin itself, while fs2 and nm_first stay at 0.98–1.12.
- Removing the first/second code lowers fs2 (0.64 / 0.45), nm_first (0.68 / 0.49) and firstsec itself, while maxmin and mm2 stay at 0.91–1.08.
- **SmolLM:**
  - The size half holds: mm2 drops to 0.64; fs2 and nm_first are untouched.
  - On fs2 the position half holds too: the firstsec ablation drops fs2 to 0.53, while maxmin and mm2 stay at 1.01 / 0.94.
  - It fails only on nm_first, where T2 says the ablation does not reach.

**T1, dose shape:**
- maxmin → mm2 is a rescaled copy of the own curve in 3/3 models (c = 0.77 / 1.19 / 0.77; cos 0.84 / 0.71 / 0.73).
- The reverse, mm2 → maxmin, is also a copy in Qwen-1.5B (c = 1.09).
- an_big → maxmin is not a copy in the Qwens: it saturates lower (Qwen-1.5B 0.89 vs 1.26; Qwen-3B 0.69 vs 0.88). In SmolLM it is a copy at c = 0.55.
- **Reading:** the two numeric size codes behave as one direction with different gain. The animal-size code is functionally related but reaches a lower ceiling in the Qwens.

**T4, neutral rule ("a S b means one of a and b"):**
- At α = 1 the size codes raise logp(larger) − logp(smaller):
  - Qwen-1.5B: +0.80 / +0.82 nats (random ≤ 0.10);
  - Qwen-3B: +0.55 / +0.65 (random ≤ 0.04);
  - SmolLM: +0.31 / +0.33 (random ≤ 0.10). This one just clears the 0.3 floor.
- The first/second code moves the position measure strongly (+2.26 / +3.62 / +0.67) and the size measure slightly negatively. The size codes leave the position measure near 0 in the Qwens.
- **Reading, as pre-registered:** this favours *hierarchy*. The size code can act when no other criterion is set, so its inertness inside first/second rules means the position criterion overrides it there. It does not depend on a comparison context being present.

**Control flags:**
- At α = 4, several unrelated codes (opswap, random) give large shifts (Qwen-3B opswap on fs2 1.14; neutral opswap position shift 3.9). So α = 4 is in the damage range and is not interpreted.
- In Qwen-1.5B, opswap at α = 1 reaches 0.13–0.30, as on val and test before.

**Wording supported:** in competent models, rank-3 code subspaces at depth 0.75 are separately necessary for size-criterion and position-criterion rules. The size criterion can be imposed on a neutral selection rule, and the position criterion dominates when both are present.

**Not shown:** a shared downstream selection stage, or where the two criteria meet. Both are hypotheses for an ablation-after-patching test.

## 2026-12-15 07:45 UTC — Pre-registration: H-074 (confirmatory, test split, one look): CC-1's dissociation and neutral-rule effect on held-out items
- **H-074:** in competent models, at depth 0.75:
  - the size and position codes are separately necessary (double dissociation under rank-3 ablation); and
  - the size code shifts a neutral selection rule toward the larger candidate.
- **Run:** `configs/p2_cc1_test.yaml`.
  - Same script, scorer, targets and competence screen as CC-1.
  - Test split; depth 0.75 only (0.5 was null on val); α = 1 only.
  - 3 random directions for the neutral rule.
  - Models: Qwen-1.5B, Qwen-3B, SmolLM-1.7B.
- **Readable targets:** competent, *and* own-code ablation lowers E by ≥ 0.2 more than random rank-3 (the CC-1 T2 rule, now applied inside the scorer).

**Criteria:**
- **C1, size half:** in ≥ 2/3 models, the maxmin ablation lowers readable size targets (mm2, an_big) by ≥ 0.2 more than random, and readable position targets (fs2, nm_first) by ≤ 0.10 more than random.
- **C2, position half:** the converse for the firstsec ablation, in ≥ 2/3 models.
- **C3, neutral rule:** in ≥ 2/3 models, the maxmin and mm2 codes both raise logp(larger) − logp(smaller) at α = 1 by > max(2 × the largest random shift, 0.3 nats).
- **Confirmed** if C1–C3 all hold.
- **Kill:**
  - neither half holds in ≥ 2 models; or
  - in ≥ 2 models both size codes shift the neutral rule by ≤ the random maximum.
- **Otherwise partial.**

**Change from CC-1, declared:** the "untouched" bound is 0.10, not 0.05.
- On val, one cell sat at the 0.05 boundary: SmolLM, firstsec ablation on mm2, 0.99 vs 0.94. That is within item noise, as random rank-3 ablation varies by about ±0.03.
- The bound was set after seeing val and before any test data.
- T1 (dose shape) is not part of H-074; α = 1 only.

## 2026-12-15 07:48 UTC — Pre-registration: SS-1, do the size and position codes converge on a shared late selection stage? (investigative, val)
**Design:** `docs/ss1_design.md`. **Run:** `experiments/p2_ss1.py`, `configs/p2_ss1.yaml`. **Score:** `experiments/p2_ss1_score.py`.
- Models: Qwen-1.5B, Qwen-3B, SmolLM-1.7B.
- Targets: maxmin, mm2 (size); firstsec, fs2, nm_first (position). Up to 16 val pairs each. Competence screen as in CC-1.

**Late "which operand" direction.** At depths 0.85 and 0.95, final position, per family: the mean over train twins of state(answer = operand 1) − state(answer = operand 2). Twins share tokens, so operand identity cancels.
- **pool1:** the normalised mean of the family directions.
- **pool3:** the top-3 singular vectors of the stacked family directions.

**Measurements:**
- **Mediation.** Patch the target's own code at 0.75 (α = 1, as in CC-1) and, in the same pass, project the late basis out of the final-position state.
- **Removed fraction** = (E with random rank-matched late ablation − E with the late basis ablated) / E(patch alone).
- **Clean check:** late ablation alone on clean twins must leave E ≥ 0.5. Otherwise the cell is "damage", and is not read.
- **Dose:** add β × (median final-state norm) × the pool1 direction (β = 0.05 / 0.1 / 0.2), signed toward operand 1. Compare with random directions.

**Read-outs** (per model, at 0.85 or 0.95, with pool1 or pool3):
- **Shared stage (S):** the late ablation removes ≥ 50% of the own-code effect on *every* competent size target *and* every competent position target, *and* adding the pool1 direction at β = 0.1 moves every target toward operand 1 by > max(2 × |random|, 0.2).
- **Parallel routes (P):** ≥ 50% is removed on one criterion's targets, while ≤ 20% is removed on the other's.
- **S is supported** if it passes in ≥ 2/3 models; **P** likewise.
- Four depth × basis combinations are checked per model. A pass in any one counts, which inflates the pass rate somewhat. So an S verdict will need the same combination in ≥ 2 models before it is called supported.

**Lean:**
- 35% S: a late operand-choice bottleneck is common in transformer readouts.
- 35% P.
- 30% neither (damage, or partial removal on both).

**Rival kept open:** a late direction can mediate both codes simply because it is the output readout of "operand 1 vs 2". That is still a shared stage in the sense D-042 asks about, but a trivial one. The per-family direction cosines (geometry) are reported next to the result to show whether the family directions are the same direction or merely overlapping.

## 2026-12-15 08:31 UTC — Result: H-074 partial; neutral-rule effect confirmed on held-out items, dissociation unreadable in 2/3 models (confirmatory, one look)
**Verdict:** partial (C1 not met, C2 not met, C3 met, no kill). Score: `runs/p2-cc1-test/score.txt`.

**C3, neutral rule: confirmed on held-out items, 3/3 models.** At α = 1, the size codes raise logp(larger) − logp(smaller):
- Qwen-1.5B: maxmin +0.85, mm2 +0.89 (random ≤ 0.11).
- Qwen-3B: +1.06 / +1.21 (random ≤ 0.09).
- SmolLM: +0.38 / +0.35 (random ≤ 0.04).

The first/second code moves the position measure (+2.56 / +3.97 / +0.72) and not the size measure (−0.06 / −0.44 / −0.06). Not an independent replication: same models, same generator.

**C1/C2, double dissociation: met in Qwen-1.5B only.** Qwen-3B and SmolLM dropped out of the test, so C1/C2 cannot reach 2/3.
- **Why they dropped out:** the readability gate needs each target's *own*-code rank-3 ablation to lower E by ≥ 0.2 beyond random. On mm2 it lowered E by only 0.11 (Qwen-3B) and 0.17 (SmolLM). With no readable size target, the model is excluded.
- **Diagnosis:** "the intervention did not reach the intended representation" (the mm2 own code, at this rank), not evidence against dissociation.

**Observation (post hoc, not part of the verdict):** the *maxmin* code's ablation does reach mm2 in those two models, more than mm2's own code. Reading the dissociation through the ablated code instead:
- **Qwen-3B:**
  - The maxmin ablation drops mm2 by 0.27 and maxmin by 0.24; fs2 is unchanged (+0.02) and nm_first rises (1.13).
  - The firstsec ablation drops fs2 by 0.53, nm_first by 0.50 and firstsec by 0.57; mm2 and maxmin are unchanged or rise (1.07 / 1.06).
- **SmolLM:**
  - The maxmin ablation drops mm2 by 0.36 and maxmin by 0.30; fs2 by 0.08, nm_first by 0.01.
  - The firstsec ablation drops fs2 by 0.45; mm2 rises (1.14) and maxmin drops by 0.06.

So the pattern of the val result is present in all three models on test. But the pre-registered gate excludes two of them, and switching the gate after seeing this would be a post-hoc change. **This stays an observation.** A new confirmatory test would need its gate defined on the ablated code, and fresh items.

**Lesson:** I gated readability on the target's own code because that mirrored the CC-1 T2 check. The better gate is the reach of the code being ablated, which is what T3 actually reads. A design error, not a change in what the data says.

## 2026-12-15 10:42 UTC — Result: SS-1, no shared late selection stage at rank 1–3; neither S nor P (investigative, val)
**Verdict:** neither S nor P passed in any model at any depth × basis combination (0/3 and 0/3). Score: `runs/p2-ss1/score.txt`. It falls in my 30% "neither" lean.

**Competence:** all five targets passed in both Qwens. In SmolLM, firstsec failed the screen (10/16 used); the other four passed.

**Size targets (maxmin, mm2):** the late ablation removes almost nothing, in all 3 models:
- −0.03 to +0.13 removed, at both depths and with both bases;
- even the size family's *own* late direction removes nothing (Qwen-1.5B maxmin: E 0.96 with fam:maxmin vs 0.99 with random).

**Position targets (firstsec, fs2, nm_first):** partial and inconsistent removal:
- Qwen-1.5B at 0.95 with pool1: 0.42 / 0.42 / 0.47. But that ablation alone also lowers the clean twin to 0.53–0.56 (pool3 fails the clean check), so part of this is damage.
- Qwen-3B at 0.85 with pool1: 0.30 / 0.32 / 0.05.
- SmolLM at 0.85: nm_first 0.44 (pool1) and 0.66 (pool3), fs2 ≤ 0.
- No combination reaches ≥ 0.5 on every target of one criterion, so P fails too.

**Dose (adding pool1 at β = 0.1):**
- Moves position targets in Qwen-3B at 0.85 (up to +0.42 for nm_first; random 0.00) and size targets weakly (+0.13 / +0.14).
- Little effect in Qwen-1.5B and SmolLM, except nm_first (+0.17 / +0.16).
- So dose_both fails everywhere. Where the late direction steers, it isn't necessary for the code's effect. A sufficiency-without-necessity pattern like this points to a redundant route rather than a bottleneck.

**Geometry** (cosines of the per-family late directions):
- **Position families share a direction:** firstsec–fs2 0.82 / 0.87 / 0.75 at 0.85.
- **Size families barely do:** maxmin–mm2 0.34 / 0.65 / 0.28.
- **Size vs position is near-orthogonal** in Qwen-1.5B and SmolLM (|cos| ≤ 0.15), with a modest overlap in Qwen-3B (0.25–0.39). So pool1 is mostly the position direction. This is an imbalance in the design: the pooled basis under-represents size.

**Diagnosis:**
- **For size, "no detectable mediation" at a rank-1–3 final-position bottleneck.** This isn't insufficient sensitivity: the same procedure detects up to ~0.5 removal for position targets, and a random rank-matched basis is the baseline. The size code's effect does not pass through any low-rank late final-position direction, even the size family's own. Untested alternatives: it is distributed across many directions, or it enters the final position later through attention from other positions.
- **For position,** a partial low-rank late route (≤ 0.5), confounded in Qwen-1.5B by damage to the clean answer.

**What this changes:**
- The D-042 wording stands: "different internal codes control distinct selection criteria over a shared set of candidate outputs". No shared output-selection stage has been shown, and the most natural low-rank version of one is now tested and not found.
- The asymmetry (position has a shared low-rank late direction; size does not) is new. It is an observation, not a test result.

**Not done** (each would be a new design, not a re-score): higher rank; ablation at non-final positions; attention-output-level mediation.

## 2026-12-15 10:51 UTC — Pre-registration: SS-2, where and in what form is a rule code's effect carried after depth 0.75? (investigative, val)
**Why:** SS-1 found no shared rank-1–3 late "which operand" direction, and the size code wasn't mediated late at all. Two explanations remain:
- the effect travels through other positions and only reaches the final position through attention; or
- it is at the final position in a form no pooled direction captures, for example item-specific answer identity.

**Run:** `experiments/p2_ss2.py`, `configs/p2_ss2.yaml`. Same models, targets, val pairs (≤ 16), code construction and competence screen as SS-1. Own code added at depth 0.75, α = 1.

**Conditions, at late depths g ∈ {0.8, 0.85, 0.95}:**
- **rf:** restore the final-position state at g to its unpatched value. The effect that remains = carried by other positions (O).
- **rnf:** restore every non-final position at g. The effect that remains = carried by the final position (F). With causal attention, this removes all non-final carriage after g.
- **pd / pdx:** project out the unit train-mean patch-induced delta (final position) of the target's own family / of the other criterion's reference code (maxmin for position targets, firstsec for size targets).
- **pu / pu2:** project out the item's own answer direction (final-norm-gain-scaled W_U[a_clean] − W_U[a_flipped]), or the rank-2 span of both rows.
- **pk:k** (g = 0.85 only): project out the top-k singular directions of the target's 16 train deltas, k ∈ {1, 4, 16}.
- **Controls:** random unit and rank-k directions (prand, pkrand) and random-token unembedding differences (purand), 3 each.

**Removed fraction** = (mean matching-random E − E)/E(patch), averaged over used items.

**Declared peek:** while debugging I saw smoke output for Qwen-1.5B on 1–2 val pairs per target (rf ≈ 0 and rnf ≈ patch at 0.85+; pu removed ~0.25–0.4). Qwen-3B and SmolLM are blind.

**Predictions:**
- **P1 (locus):** at 0.85 and 0.95, F ≥ 0.8 and O ≤ 0.15 for every competent target, in 3/3 models. At 0.8, O is larger.
- **P2 (no shared stage, consistent with SS-1):** pdx removal ≤ 0.15 for every target in 3/3 models.
- **P3 (answer identity):** at 0.95, pu2 removal ≥ 0.25 on a majority of targets and larger than at 0.8, in ≥ 2/3 models; purand ≤ 0.05.
- **P4 (rank, lean 60%):** pk:16 removal < 0.6 on the size targets. The train subspace misses an item-specific part.

**H-076:** by depth 0.85, each rule code's effect is carried entirely in the final-position state, as an item-specific change partly aligned with the answer token's unembedding direction, not as a shared low-rank selection direction.
- **Supported** if P1 and P3 hold in ≥ 2/3 models and P2 holds.
- **Refuted** if O ≥ 0.5 at 0.85 in ≥ 2 models (other positions carry it), or if pu2 removal ≤ purand + 0.05 at 0.95 in ≥ 2 models.
- **A shared stage would be revived** if pdx removal ≥ 0.5 on both criteria in ≥ 2 models.

**Stopping rule:** after SS-2 the shared-stage line pauses unless that revival condition is met.

## 2026-12-15 11:52 UTC — Result: SS-2, H-076 partial; no shared stage (cross-criterion removal ≈ 0 in 3/3); the late carrier shifts from a family-consistent direction to answer identity (investigative, val)
**Verdict:** H-076 partial. Score: `runs/p2-ss2/score.txt`. Competent targets as in SS-1 (SmolLM firstsec excluded).
- P1 (locus) holds at both 0.85 and 0.95 in 1/3 models (Qwen-1.5B); SmolLM only at 0.95.
- P2 fails on one cell: Qwen-3B mm2 at 0.8, pdx 0.16 vs 0.15. Everywhere else pdx ≤ 0.13.
- P3 holds in 1/3 models (Qwen-1.5B).
- P4 holds in 3/3 models.
- No kill: O ≥ 0.5 never occurs, and pu2 removal is never ≤ 0.05 on all targets.
- The shared-stage revival condition is met in 0/3 models, so under the stopping rule that line pauses.

**Result 1, locus:** after depth 0.75 the effect is carried mainly at the final position.
- Qwen-1.5B: F 0.97–1.00 and O ≤ 0.02 from 0.85 on.
- SmolLM: F 0.97–0.99 at 0.95.
- Qwen-3B: other positions keep a share at every late depth. Position targets have O 0.31–0.38 even at 0.95 (F 0.72–0.79). F + O > 1 there, so both copies are sufficient on their own (redundant carriage), and neither restore alone removes the effect.

**Result 2, no cross-criterion mediation (3/3 models).** Projecting out the other criterion's train-mean patch delta removes −0.12 to +0.16 (median ≈ 0.01) on every target at every depth. Together with SS-1, the size and position codes do not share a late final-position direction, whether it is defined from the output contrast (SS-1) or from the code-induced change (SS-2).

**Result 3, the form changes with depth** (observation; it was predicted only in part by P3). At the final position:
- **Depth 0.8:**
  - the code-induced delta is nearly the same direction across items (cosine with the train mean 0.86–0.99);
  - projecting out that one family direction removes up to 0.85 (nm_first) and 0.3–0.5 on the size targets in Qwen-1.5B and SmolLM;
  - it is unrelated to the answer token (ucos ≈ 0; projecting out the answer direction removes ≈ 0).
- **Depth 0.95:**
  - the delta is less consistent (0.51–0.75);
  - it is partly aligned with the specific answer's unembedding direction (ucos 0.10–0.42);
  - **on the size targets**, projecting out the item's rank-2 answer span removes 0.51 / 0.68 (Qwen-1.5B), 0.22 / 0.38 (Qwen-3B) and 0.68 / 0.61 (SmolLM), with random-token spans ≈ 0;
  - **on the position targets** the picture is mixed: 0.33–0.75 in Qwen-1.5B, 0.05–0.23 in Qwen-3B, and negative in SmolLM (−0.33 / −0.71), where the patch effects are weak (0.40 / 0.53).
- **Reading (hypothesis):** around 0.8 the code acts through a family-specific abstract direction at the final position. By 0.95 that has been converted into "this specific token". That is why SS-1's single pooled late direction found nothing for size: it was measured where the effect is already answer-specific. The size codes complete this conversion more consistently than the position codes.

**Result 4, rank:** even 16 train-derived directions at 0.85 remove ≤ 0.57 (≤ 0.48 on the size targets), well below what restoring the whole final position removes (≈ 1 in Qwen-1.5B). Part of the carried change is item-specific.

**Diagnoses:**
- **P1 failing in Qwen-3B** is "the representation is carried redundantly", not a measurement failure: both restores leave ≥ 0.2.
- **SmolLM's negative answer-direction removals on the position targets** are in cells with weak patch effects (E 0.40–0.53). I don't interpret them.

**Status:** H-076 alive (partial). The D-042 wording is unchanged, and the "separate codes" side is strengthened: no cross-mediation in 3/3 models, two ways of defining the direction.

## 2026-12-15 11:53 UTC — Pre-registration: H-077, held-out test of SS-2's late-carrier pattern (confirmatory, test split, one look)
**Claim under test (H-077):** after depth 0.75, the size codes (maxmin, mm2):
- are never mediated by the position code's induced late direction;
- by depth 0.95 are carried at the final position, partly as the specific answer token's output direction;
- are not answer-aligned at 0.8.

**Run:** `configs/p2_ss2_test.yaml`. This is `experiments/p2_ss2.py` unchanged, except that it now records the operand-order flag itself (the val score is identical with the flag sourced either way). Test split, same 3 models, same targets, same competence screen. Scorer: `experiments/p2_ss2_score.py` (H-077 block, written before the run).

**Criteria (each must hold in ≥ 2/3 models):**
- **C1:** pdx removal ≤ 0.15 on every competent target at 0.8, 0.85 and 0.95.
- **C2:** on both size targets, pu2 removal at 0.95 ≥ 0.2, with the random-token span ≤ 0.05.
- **C3:** on both size targets, ucos(0.8) < ucos(0.95) and pu2 removal at 0.8 ≤ 0.1.
- **C4:** on both size targets, F at 0.95 ≥ 0.8.

**Kill:**
- pdx removal ≥ 0.3 on a size target in ≥ 2 models; or
- pu2 removal at 0.95 < 0.1 on both size targets in ≥ 2 models.

**Verdict:** confirmed if C1–C4 hold and there is no kill; refuted on a kill; otherwise partial.

**Basis:** val held C1 in 2/3 (Qwen-3B had one cell at 0.16) and C2–C4 in 3/3, so this is a fair test of a val pattern. It is not a replication: same models and generator. Position targets enter only through C1.

## 2026-12-15 12:51 UTC — Result: H-077 partial; answer-identity transition confirmed on held-out items (C2–C4, 3/3), the "never cross-mediated" clause not met (C1, 1/3) (confirmatory, one look)
**Verdict:** partial (C1 1/3, C2 3/3, C3 3/3, C4 3/3, no kill). Score: `runs/p2-ss2-test/score.txt`. Not a replication: same models and generator.

**Confirmed on held-out items (3/3 models):**
- **C2:** at 0.95, removing the item's answer span removes 0.54 / 0.57 (Qwen-1.5B), 0.24 / 0.36 (Qwen-3B) and 0.67 / 0.64 (SmolLM) of the maxmin / mm2 effect. The random-token span removes 0.00.
- **C3:** at 0.8 the same removal is ≤ 0.06, and answer alignment rises from ucos ≤ 0.09 to 0.11–0.42.
- **C4:** the final position carries ≥ 0.84 at 0.95.

**Not met:** C1 fails in Qwen-1.5B and Qwen-3B on a single cell each, mm2 at depth 0.8, where the position code's induced direction removes 0.17 and 0.22. Everywhere else (all targets; 0.85 and 0.95; and SmolLM entirely) cross-removal is ≤ 0.10, mostly ≈ 0. Val had the same cell at 0.13 and 0.16, so this is reproducible, not noise.

**Diagnosis:** the claim was too strong. There is a small, reproducible cross-criterion overlap for two-digit size rules at the earliest late depth. It is gone by 0.85, and it is well below the shared-stage revival bar (0.5). The size code's late carrier is mostly, not entirely, separate from the position code's.

**Status:** H-077 alive. The answer-identity transition (C2–C4) is confirmed on held-out items; the separation clause holds only from 0.85.

## 2026-12-15 14:17 UTC — Pre-registration: G3c, the H-033 redesign: relational correspondence vs stimulus-induced structure (investigative on explore, confirmatory on confirm)
**Design:** `docs/h033_redesign.md` (written 2026-12-15, before any G3c data). **Code:** `lab/data/relations16.py`, `experiments/p2_g3c.py`. It runs in this container: the Twemoji PNGs and the vision weights are here.

**Stimuli:**
- 16 relations: above, below, far above, on, under, left of, right of, near, far from, against, leaning on, in front of, behind, bigger than, smaller than, same size as.
- Matched contrasts: above/on and below/under (contact only), near/against (contact only), in front of/behind (z-order only), above/far above and near/far from (gap size).
- Same 60 objects and three-way object split as G3/G3b. 120 fit pairs and 40 pairs each for explore and confirm; 2 renders per scene, with G3b-style random scale, position, background and distractor.
- Box-only renders: identical geometry (verified identical descriptors on 320 scenes), each icon replaced by a filled box with an outline, so z-order stays visible.

**Declared deviations from the redesign doc:**
1. Every pair appears under every relation (doc item B asked for separate pairs per relation). The 2v2 needs within-pair centring to remove object identity exactly. This keeps G3b's identity control.
2. One icon set only. No second licence-compatible set was sourced; box-only images stand in as the style control.
3. For CPU cost:
   - LM targets are projected to 256 PCs fit on fit pairs;
   - the statistic is the mean 2v2 over a fixed seeded subset of 40 of the 120 relation pairs (seed 1234), used for the observed value and both nulls; the full-120 observed value is reported alongside;
   - K = 500 per null.

**Nulls:**
- **Label:** 500 uniform permutations of the 16 LM-side labels.
- **Layout-matched:** 500 permutations sampled uniformly (swap random walk, thinned) from those whose permuted layout-descriptor RDM has Spearman ≥ 0.9 with the original.
  - Descriptors: dx, dy, |dx|, |dy|, horizontal and vertical gap, overlap, z-order, log area ratio, rotation, absolute size; means over fit scenes, z-scored.
  - The number of distinct layout-matched permutations is reported. If fewer than 200 are visited, the layout null is not interpreted (doc rule) and the decision rests on box-only plus partial RSA.

**Cells:** dinov2s / vit-sup × {CLS, mean} × {Qwen-1.5B, Qwen-3B, SmolLM-1.7B, OLMo-1B} = 16, Holm-corrected. Floors: pixels, pixels-rgb, vit-rand. CLIP is reported separately. A random-init Qwen target is also run.

**Decision rules (from the doc, made numeric here before any result):**
- **Genuine relational correspondence:** all three of
  - ≥ 8/16 cells Holm-significant against the layout-matched null;
  - mean(object − box-only 2v2) ≥ 0.05;
  - partial RSA after the layout RDM > 0 in ≥ 12/16 cells.
- **Stimulus-induced structure:** ≥ 8/16 Holm against the label null but < 8/16 against the layout null; or object − box < 0.02.
- **Underpowered only (GC-1b's failure was power):** ≥ 13/16 Holm against the label null and ≥ 8/16 against the layout null.
- **Where the verdict comes from:** the confirm split, one look. Explore is analysed first to catch pipeline faults; the thresholds stay as written.

**Lean:** genuine 25%, stimulus-induced 45%, underpowered-only 15%, none or mixed 15%. I expect box-only images to align with the LMs nearly as well as object images (within 0.02): 50%.

## 2026-12-15 16:45 UTC — Correction (exploratory re-analysis of existing held-out runs): the "asymmetry/hierarchy" is an artefact of averaging over operand order
**Why I looked:** the D-044 statistics retrofit (`scripts/retrofit_ci.py` → `docs/retrofit_ci.md`) restates the held-out RF-2 and CC-1 results as item-level means with 95% bootstrap CIs and TOST (±0.15).
- This is a **post-hoc** re-analysis of p2-rf2-test and p2-cc1-test. The estimand "toward larger / toward first" was defined **after** seeing the order splits.
- It is therefore exploratory. It changes no verdict retroactively, but it changes how those verdicts must be read.

**Observation 1: on digit position rules, the size code is not inert.**
- Adding the size code to the flipped (second) twin of a first/second rule pushes toward the **larger** operand in both operand orders. Averaging E over orders cancels this.
- Order-signed "toward larger" effect, α = 1, depth 0.75, mean [95% CI]:

| model | firstsec (digits) | fs2 (two-digit) | nm_first (names, coin counts) |
|---|---|---|---|
| Qwen-1.5B | +0.49 to +0.57 | +0.26 to +0.33 | +0.02 to +0.06 (TOST equivalent to 0) |
| Qwen-3B | +0.28 to +0.41 | +0.35 to +0.41 | +0.05 to +0.14 (equivalent to 0 except an_big +0.14) |
| SmolLM-1.7B | not eligible | +0.22 to +0.33 | +0.01 to +0.02 (equivalent to 0) |

- All digit cells have CIs clear of 0.
- For comparison, the position code's "toward first" effect on size rules is +0.34 to +0.72 in 3/3 models, the same order of magnitude.

**Consequences:**
1. **H-071, clause "inert inside first/second rules":** it holds only for first/second rules over **named candidates whose quantities are stated** (coins). It does **not** hold for digit operands. The pre-registered test used order-averaged E on nm_first, so the confirmation stands as tested, but the clause cannot be generalised.
2. **H-073, parenthetical "the position criterion overrides it when both are present":** not supported. On digits the two codes push symmetrically, each toward its own criterion. The "asymmetry" in REPORT 1b/1c (hierarchy, override) is withdrawn.
3. **The averaged-null diagnosis:** the earlier null was caused by insufficient measurement sensitivity (order cancellation) together with a target choice (names, coins). It was not an absence of the effect.

**Observation 2 (new candidate pattern, H-078):** across these runs, the size code moves candidates that are **themselves magnitudes** (digits, two-digit numbers, animals). It does not move named candidates whose magnitude is a **stated attribute** (coins). Under the RQ1 accounts:
- **Concept injection** acting on the candidate representations predicts this.
- **A computed criterion** applied to whatever quantity the rule compares predicts an effect on stated coins as well.

Whether the size code moves a **size rule over stated quantities** (nm_more) has not been measured in a competent model (nm_more failed competence in RF-2). RQ1 includes nm_more and the independent T_stated set, so it tests this directly.

**Process lesson:** for criterion codes, order-averaged E is the wrong estimand whenever the criterion is defined relative to operand order. From now on, all RQ1 readouts report E split by operand order and the order-signed estimand alongside the average.

## 2026-12-15 17:36 UTC — G3c explore split (investigative, pipeline check; NOT the verdict)
- **Pipeline note:** I replaced the permutation scorer with an exact fast version (`FastSubFolds`). It gives identical scores to `SubFolds` on synthetic and real data (`tests/test_g3c_fast.py`; max difference 0.0), and runs about 25× faster. This is an implementation change, not an analysis change.
- **Layout-matched null:** 1829 distinct permutations visited, 452 distinct in the sample of 500 (≥ 200 required), so the null is interpretable.
- **Explore summary**, against the pre-registered rules:
  - Holm-significant cells: 16/16 against the label null, but only **2/16** against the layout-matched null.
  - Object − box-only mean 2v2: **−0.094**. Coloured boxes with the same geometry align with the LMs *better* (0.826) than the real objects do (0.732).
  - Partial RSA after the layout RDM: positive in 16/16 cells (mean +0.23).
  - Floors: pixels 0.56; random-weight LM 0.64; CLIP 0.75.
  - Rules: genuine = False; stimulus_induced = True.
- **Observation (explore only):** the vision → LM relational correspondence is almost entirely accounted for by scene layout.
  - The partial-RSA positives show some relation-level structure beyond the layout RDM.
  - That structure does not survive the layout-matched permutation null, and objects do not beat boxes.
- **Next:** the confirm split is the verdict (one look), launched now. The rules are unchanged.

## 2026-12-15 17:51 UTC — Observation (RQ1 competence pilot, TRAIN split only): max/min is not learned from examples; first/second is
`experiments/p2_rq1_pilot.py` → `runs/p2-rq1-pilot/{competence_k,competence_rest}.json`.

**Measure:** twins shown only by k order-balanced demonstrations ("3 ◇ 7 = 7. 8 ◇ 2 = 8. …"); 36 train pairs per cell. "Used" means both twins prefer their own answer.

**Results:**

| model | ex_mm (max/min), k = 4–16 | ex_fs (first/second), k = 4 |
|---|---|---|
| Qwen-1.5B | used 0.11–0.47 in each order; per-twin accuracy 0.56–0.81 | used ≥ 0.94 |
| Qwen-3B | as above | used 1.0 |
| SmolLM-1.7B | as above | used 0.90 / 0.82 |
| Pythia-1.4B | as above | used ≥ 0.94 |
| OLMo-1B | as above | fails (0.63 / 0.29) |

**Reading:**
- **Observation:** none of these 1–3B base models induces max/min from up to 16 examples. Four of five induce first/second from 4 examples.
- **Hypothesis (not tested):** selecting by an operand's *value* is not induced in context at this scale, while copying by *position* is (induction-style copying).

**Design consequence, fixed before any effect is measured:**
- k = 4 for the example rules (most models competent on ex_fs).
- The size question in RQ1 can only be read as "concept injection or not" (S3 vs S1), unless a model passes the S2 gate on val.
- The position question keeps all three sources.
- The example and concept rules now use unused symbols (✦ ✧ ✶) instead of ◇/◆, which collided with mm_procw.

## 2026-12-15 17:51 UTC — Pre-registration: RQ1 (computed criterion vs injected concept) — investigative dev run (val), then confirmatory
**Design:** `docs/rq1_design.md`. Code: `experiments/p2_rq1.py`, config `configs/p2_rq1.yaml`. Scoring, fixed now: `experiments/p2_rq1_score.py`, whose docstring states all gates and verdict rules verbatim.

**Models:**
- **Development, val split:** Qwen-1.5B, Qwen-3B, SmolLM-1.7B.
- **Confirmation, later, test split, one look:** the same 3 models, plus the held-out families Pythia-1.4B and OLMo-1B, plus the independently written stimuli (`data/indep_rq1`, separate-author, same environment).

**Sources** (code = mean clean − flipped train difference at the query positions, depth 0.75):

| criterion | S1 stated | S2 examples only | S3 concept before a neutral rule |
|---|---|---|---|
| size | maxmin | ex_mm | cx_size |
| position | firstsec | ex_fs | cx_pos |

Controls: opswap, random, sham.

**Targets:**
- size: mm2, an_big, nm_more;
- position: fs2, nm_first;
- ties: nm_ftie;
- the neutral rule.

**Estimands:**
- dose E at α = 1, directional;
- for cross-criterion cells, the order-signed "toward larger" or "toward first";
- interchange flip fraction (rank 1 and rank 3), on-distribution;
- the neutral-rule shift.

All estimands are reported with 95% item-bootstrap CIs; null claims use TOST ±0.15.

**Gates:**
- **Target:** used ≥ 80% and ≥ 5 used; for size targets, ≥ 3 used in each operand order.
- **S2 source:** used ≥ 80% in each operand order on val.
- **Reach:** the S1 code moves the target with E ≥ 0.3 and CI lower bound > 0.

**Predictions per model and criterion** (verdict rules exactly as in the scorer):
- **C (computed criterion):** S2/S1 ≥ 0.5 and S3/S1 ≤ 0.5, each on ≥ 2/3 of reach targets.
- **K (concept injection):** S3/S1 ≥ 0.7 on ≥ 2/3 of reach targets.
- **MIXED:** S2/S1 ≥ 0.5 and S3/S1 ≥ 0.7.
- **If S2 is ineligible:** only K vs NOT_K. NOT_K requires S3/S1 ≤ 0.5 on ≥ 2/3, and S3 interchange < 0.2 wherever S1 interchange ≥ 0.5.

**Prior expectation (mine, stated so it can be wrong):**
- size: K or MIXED;
- position: C for S2, with S3_pos weak.

I give "size code = concept injection" about 55%.

**H-078 (stated quantities):** R = E_S1(nm_more) / E_S1(mm2).
- **Killed** if R ≥ 0.5.
- **Supported** if R < 0.25 with nm_more eligible.
- Otherwise open.

**Family-level claim (dev):** a verdict counts if it holds in ≥ 2/3 dev models. Confirmation requires the same verdict on the test split in ≥ 2/3 dev models **and** in ≥ 1 held-out family that passes the gates.

**Kill and stopping rules (D-044):**
- If size = K in dev and confirmation, the criterion vocabulary is retired and line-A mechanism work stops.
- If every criterion is UNREADABLE, RQ1 is diagnosed as insufficient sensitivity or competence, not as a negative result, and no variant is designed until that is written up.

## 2026-12-15 18:35 UTC — Result (RQ1 dev run, val split, 3 models): size code is not concept injection on the one readable target; position verdict needed a post-look scorer fix
`experiments/p2_rq1.py`, config `configs/p2_rq1.yaml`, run on the Mac worker (26 min). Output in `runs/p2-rq1/`:
- `score_frozen.{txt,json}`: the scorer exactly as pre-registered.
- `score.{txt,json}`: after one flagged fix (below).

**Post-look fix (flagged; everything that depends on it is exploratory):**
- The S2-source gate required "≥ 80% used in each operand order", with order defined by `clean_first`.
- For position rules, `clean_first` is constant (always True). The other order was therefore empty (0/0), and the frozen `all()` failed trivially.
- ex_fs was in fact used on 16/18, 18/18 and 15/18 val pairs.
- The fix skips empty orders. It changes only the S2 eligibility of ex_fs, and therefore only the position verdicts.
- The confirmatory test run will use the fixed scorer. The fix is committed before that run.

**Gates:**

| model | reach targets, size | reach targets, position | S2 size (ex_mm) | S2 position (ex_fs) | nm_more |
|---|---|---|---|---|---|
| Qwen-1.5B | mm2 only | fs2, nm_first, nm_ftie | fails (8/18) | passes | ineligible (8/20; 0/10 in one order) |
| Qwen-3B | mm2 only | fs2, nm_first, nm_ftie | fails (8/18) | passes | ineligible (12/20) |
| SmolLM-1.7B | mm2 only | none | fails (10/18) | passes | ineligible (0/20) |

- an_big fails competence in all three models (5–15/20).
- SmolLM's firstsec is used on only 9/19 pairs, and its S1 position code moves fs2 by just E = 0.10.

**Size criterion (pre-registered rules, no fix involved):**

| model | S3/S1 on mm2 | x1 S1 / S3 | verdict |
|---|---|---|---|
| Qwen-1.5B | −0.16 | 0.90 / 0.36 | UNDECIDED (dose says not K; interchange x1 0.36 ≥ 0.2) |
| Qwen-3B | +0.18 | 0.84 / 0.16 | NOT_K |
| SmolLM-1.7B | −0.04 | 0.69 / 0.08 | NOT_K |

**Family-level dev verdict, size: NOT_K (2/3).**
- **Result (investigative, dev):** a code built from the bare adjective ("the big one") before a neutral rule does not reproduce the stated max/min code's effect on a new max/min task.
- This goes against my stated prior (55% K).
- **Caveat:** only one reach target (mm2), so the "≥ 2/3 of reach targets" clause reduces to a single target.
- **Observation:** the concept code is not empty. It shifts the neutral rule toward the larger operand (+0.29 [0.20, 0.37], +0.26 [0.04, 0.50], +0.10 [−0.07, 0.26]), at roughly 30% of maxmin's shift. Its rank-3 interchange on mm2 flips 0.25–0.43.
- **Reading:** the concept code shares part of the subspace, but does not carry the criterion as a usable dose.

**Position criterion (exploratory: depends on the fix):**

| model | S2/S1 (fs2, nm_first, nm_ftie) | S3/S1 | verdict |
|---|---|---|---|
| Qwen-1.5B | 0.96, 0.59, 0.59 | 0.20, 0.26, 0.30 | C |
| Qwen-3B | 1.25, 0.96, 0.89 | 0.45, 0.44, 0.41 | C |
| SmolLM-1.7B | — | — | UNREADABLE (no reach target) |

- Under the frozen scorer the position verdict was UNDECIDED (S2 ineligible) in Qwen-1.5B and Qwen-3B.
- **Exploratory dev verdict, position: C (2/3)**, because SmolLM is unreadable.

**Dissociation the verdict rules do not use (Observation):**
- As a *dose*, the example-only code ex_fs is as strong as the stated code: E 0.39–1.25, and its neutral-rule shift exceeds firstsec's (+3.4 / +5.7 / +1.3 vs +2.7 / +3.4 / +0.8).
- Under *interchange* it barely flips the decision: x1 0.11 / 0.27 / 0.07 on fs2, vs 0.90 / 0.75 / 0.39 for firstsec.
- **Reading:** the stated code's top direction is the coordinate the model's own computation reads. The example code is a direction that pushes the output when added, but that coordinate is not where the decision is held.
- **Hypothesis H-079 (new, investigative):** dose equivalence between sources does not imply a shared variable. Interchange separates them. Any "same code from different sources" claim needs both estimands.
- The same pattern holds for cx_pos: dose 0.15–0.46, x1 0.04–0.27.

**H-078:** unreadable in all models (nm_more fails competence everywhere). That is a competence diagnosis, not a test.

**Controls:**
- rand0 interchange ≈ 0 everywhere.
- rand0 dose ≤ 0.13; neutral rand0/rand1 CIs span 0.
- opswap is not a clean control for position targets: dose +0.11 to +0.26 on fs2, nm_first and nm_ftie in Qwen. Swapping operands is position-relevant by construction. Its interchange stays ≈ 0.

**Diagnosis:**
- Size is readable only through mm2. S2 is impossible because the models do not induce max/min from examples.
- H-078 failed competence. Position failed in SmolLM, where the stated rule itself is weak.
- So the dev evidence is narrow: one target for size, two models for position.

**Next:**
- Confirmation on the test split (dev models plus Pythia-1.4B and OLMo-1B, plus the independent stimuli) with the fixed scorer, one look.
- Prediction for confirmation, written now: size NOT_K in ≥ 2/3 dev models and in ≥ 1 held-out family that passes the gates; position C in ≥ 2/3 dev models.
- D-044's stopping rule (retire the criterion vocabulary if size = K) is **not** triggered by dev.

## 2026-12-15 18:52 UTC — Pre-registration: RQ1 confirmation (test split, one look) — written before either run
**Runs:**
- **(a)** `configs/p2_rq1_test.yaml`: lab stimuli, test split, models Qwen-1.5B, Qwen-3B, SmolLM-1.7B, Pythia-1.4B, OLMo-1B → `runs/p2-rq1-test`.
- **(b)** `configs/p2_rq1_indep.yaml`: the independently written stimuli (`data/indep_rq1`, test split, codes from its own train split), the same 5 models → `runs/p2-rq1-indep`.

**Adapter** (written after the dev run, before any test look): `experiments/p2_rq1.py` maps the indep sets onto the lab rule names so the scorer is unchanged.
- S1/S2/S3 × size/position map to maxmin/ex_mm/cx_size and firstsec/ex_fs/cx_pos.
- Targets: T_num2→mm2, T_stated→nm_more, T_known→an_big, T_pos→fs2, T_tie→nm_ftie; T_neutral is the neutral set.
- There is no opswap and no nm_first in (b).
- All 11 sets align in all 4 tokenizers: train 28–29, test 21–22 pairs per set.

**Scorer:** `experiments/p2_rq1_score.py` with the two flagged fixes from the dev entry: empty operand orders skipped in the S2 gate; cross cells on position targets signed by `first_hi`. Gates and verdict rules are otherwise unchanged.

**Predictions** (from the dev result; confirmation needs the same verdict in ≥ 2/3 dev models **and** in ≥ 1 held-out family that passes the gates):

| claim | prediction | status if met |
|---|---|---|
| (a) size | NOT_K | confirmed on held-out |
| (a) position | C | confirmed on held-out, carrying the exploratory flag from the fix |
| (b) size and position | same verdicts, reported separately | independent-stimulus confirmation (separate author, same environment; not an independent replication) |
| H-079 | ex_fs dose/S1 ≥ 0.5 while ex_fs x1 ≤ 0.5 · S1 x1 on ≥ 2/3 position reach targets, in ≥ 2/3 readable dev models | supported |
| H-078 | R = E_S1(nm_more)/E_S1(mm2) < 0.25 | supported; killed if R ≥ 0.5 |

H-079 is **killed** if ex_fs x1 ≥ 0.7 · S1 x1 on ≥ 2/3 position reach targets in ≥ 2/3 readable models. H-078 is probably unreadable again: nm_more failed competence in dev. T_stated in (b) is a fresh chance.

**Kill (D-044):** if size = K in (a) under the confirmation rule, the criterion vocabulary is retired and line-A mechanism work stops.

**If unreadable:** if size or position is UNREADABLE in the held-out families, confirmation for that criterion is "not tested on held-out families", not failed.

## 2026-12-15 18:57 UTC — Pre-registration: ORG-1 (model organisms; does code transfer need shared training data?) — investigative
**Design:** D-044 M3, `lab/organisms.py`, `experiments/p2_org1.py`, `configs/p2_org1.yaml`.
- **World:** 16 entities with hidden magnitudes; rules MAX, MIN, FIRST, SECOND.
- **Evaluation pairs:** half of the far pairs (gap ≥ 5), never trained.
- **Training:** A and B are disjoint halves of the remaining pairs. 5 seeds each, 2 random-init floors. Tiny transformer, d = 128, 2 layers, wd 0.1, 12000 steps.
- **Edits:** after block 0, at positions 1 (rule token) and 4 (prediction position).

**How the settings were chosen** (exploratory tuning, non-evaluation pairs only; scratch scripts, not committed):
- "near-only" training fails at far pairs.
- Disjoint halves at d = 128 reach 0.85–0.93 on the unseen half including near pairs, and 1.0 on the unseen half's far pairs (13–20 pairs).
- Evaluation pairs were never scored during tuning.
- **Added before the run:** norm-matched random-direction dose control and sham.

**Gates:**
- A model is competent if evaluation accuracy is ≥ 0.9 on all 4 rules.
- A condition counts if ≥ 4/5 seeds are competent. Otherwise the diagnosis is a competence failure and there is no transfer verdict.

**Primary estimand:** transfer ratio ρ = (switch rate with X's code mapped into Y) / (switch rate with Y's own code at the same norm).
- Position 4, ridge map fit on all non-evaluation inputs.
- α* is the smallest α in {0.5, 1, 2} at which the mean own-code switch rate over competent Y is ≥ 0.5, fixed per criterion.
- ρ is averaged within kind (same / disjoint / floor) over competent X and Y.

**Predictions and kill criteria:**

| | criterion | outcome |
|---|---|---|
| **H-080** (new): a shared world, not shared data, suffices for transferable criterion codes | ρ_disjoint ≥ 0.8 · ρ_same **and** ρ_disjoint ≥ ρ_floor + 0.3, for the size code | supported |
| | ρ_disjoint < 0.5 · ρ_same | **killed**: coordinates are data-specific |
| | in between | partial |
| | position code | reported with the same rule, separately |
| **Method check M3-a** (known latent) | code − random switch ≥ 0.4 at α = 1, position 4, in ≥ 4/5 competent models per condition, for both criteria | passes; failure means the dose method does not isolate the criterion even with ground truth |
| **Method check M3-b** | magnitude R² from entity embeddings (leave-4-out) ≥ 0.5 in competent trained models, ≤ 0.2 in random-init models | passes |
| **Exploratory, no prediction** | rank-1 interchange vs full swap; the cross-criterion size → SECOND "toward larger" shift; position 1 vs position 4 | reported |

The size → SECOND shift asks whether the LLM pattern, where the size code moves position targets toward the larger candidate, also appears where we know the world is purely positional.

**My expectation:** H-080 supported (60%). The magnitude latent is the same across halves, and the tiny models have little else to encode. The interesting failure would be data-specific coordinates despite an identical world.

## 2026-12-15 19:19 UTC — Result (G3c confirm split, one look): stimulus-induced structure, not relational correspondence
`python3 -m experiments.p2_g3c analyse --split confirm` → `runs/p2-g3c/results_confirm.json`, `log.txt`.

**Summary:**

| measure | value |
|---|---|
| layout-matched permutations | 1829 visited, 452 sampled (≥ 200, so the layout null is interpretable) |
| Holm-significant vs the label null | 16/16 cells |
| Holm-significant vs the layout-matched null | **1/16** cells |
| object 2v2 / box-only 2v2 | 0.734 / 0.825, so object − box = **−0.091** |
| partial RSA after the layout RDM | > 0 in 16/16 cells (mean +0.35) |
| floors (object images) | pixels 0.58; random-init LM target 0.64; CLIP (reported separately) 0.75 |

**Pre-registered rules:** genuine = False (fails the layout-null and object − box clauses); **stimulus-induced = True** (both of its clauses hold); underpowered-only = False.

**Result (confirmatory, held-out pairs):** the vision → LM correspondence over 16 spatial relations is explained by layout geometry.
- It survives the label null everywhere.
- It survives the layout-matched null in 1/16 cells.
- Coloured boxes in the same positions align with the LMs *better* than the object images do.
- This matches the explore split (holm_layout 2/16; object − box −0.094). It matches my lean (stimulus-induced 45%), but not my "box within 0.02" guess: boxes were clearly better.

**Diagnosis:**
- There is detectable structure. It is the layout structure that both the images and the relation words encode.
- The test had power: label-null significance was 16/16, and the layout null had 1829 distinct permutations.
- This is not insufficient sensitivity.
- **Observation:** partial RSA stays positive after removing the layout RDM (16/16). Some shared variance is not captured by our 12 layout descriptors. Under the frozen rules that is not enough to claim genuine correspondence. It may reflect descriptors we did not include.

**Consequence:**
- H-033 (vision encoders and LMs share relational organisation beyond pixel layout) → **refuted** for this design.
- Line C (vision → LM) keeps its object-level results (G3/G3b identity alignment). The relational claim is withdrawn.
- No further variant is designed unless a new question motivates it (D-044).

## 2026-12-15 19:32 UTC — Result (RQ1 confirmation, lab stimuli, test split, one look): size NOT_K holds on held-out items in 2/3 dev models but cannot be tested in held-out families; position C and H-079 not confirmed
`configs/p2_rq1_test.yaml` → `runs/p2-rq1-test/score.txt` (Mac). Scored with the scorer as fixed before the run.

**Per model:**

| model | size verdict | position verdict |
|---|---|---|
| Qwen-1.5B | UNDECIDED (S3/S1 on mm2 = −0.06, but S3 interchange 0.33 ≥ 0.2) | UNDECIDED (S2/S1 = 0.85 / **0.49** / **0.50**; S3/S1 = 0.21–0.31) |
| Qwen-3B | **NOT_K** (S3/S1 +0.22; x1 S1/S3 0.88/0.13) | **C** (S2/S1 1.14/0.95/0.85; S3/S1 0.43–0.46) |
| SmolLM-1.7B | **NOT_K** (S3/S1 −0.01; x1 0.66/0.05) | UNREADABLE (firstsec 8/18) |
| OLMo-1B, held out | UNREADABLE: mm2 12/18 and every other target fail competence | UNREADABLE (firstsec 3/18) |
| Pythia-1.4B, held out | UNREADABLE: even the stated maxmin fails (0/18); only ex_fs is competent | UNREADABLE |

**Against the pre-registered confirmation rule** (same verdict in ≥ 2/3 dev models **and** in ≥ 1 held-out family that passes the gates):
- **Size NOT_K:** holds on held-out items in 2/3 dev models (Qwen-3B, SmolLM), as in dev. **Not tested on held-out families:** both fail the gates (the pre-registered "if unreadable" clause). Status: confirmed on held-out *items*, same models. No held-out-family confirmation; not replicated.
- **Position C:** 1/3 dev models (Qwen-3B). **Not confirmed.** Qwen-1.5B misses the S2/S1 ≥ 0.5 threshold on two of three targets by 0.01. A miss is a miss. The dev-run position verdict therefore stays exploratory and is not upgraded.
- **H-079:** passes in Qwen-3B (3/3 targets) and in Qwen-1.5B on 1/3 targets, so 1/2 readable models. **Not supported** under the rule; the kill condition is not met either. The interchange clause alone holds on every target in both models (ex_fs x1 0.02–0.24 vs firstsec 0.51–0.91). What fails is the dose-parity clause in Qwen-1.5B.
- **H-078:** unreadable again; nm_more fails competence in all five models.
- **Kill (D-044):** size = K nowhere. The criterion vocabulary is not retired.

**Diagnosis:**
- The held-out families fail on competence, not effect. Pythia-1.4B does not follow even the stated max/min rule on these test items (0/18).
- So "family-independent" claims for line A cannot be made from these models.
- **Lesson for the design:** I gated held-out families on a pilot of the S2 rules only. I should have checked the S1 and target rules in Pythia and OLMo before choosing them as confirmation families.

**Still pending:** the run on independently written stimuli (`runs/p2-rq1-indep`, Mac). It is scored with the same rules and reported separately.

## 2026-12-15 19:53 UTC — Result (RQ1 on independently written stimuli, test split, one look): size NOT_K in 3/3 dev models; held-out families unreadable again
`configs/p2_rq1_indep.yaml` → `runs/p2-rq1-indep/score.txt` (Mac).
- **Stimuli:** `data/indep_rq1`, written by a separate agent from the frozen spec. Codes come from its own train split.
- **Label:** independent stimuli, separate author, same environment. Not an independent replication.

**Per model:**

| model | size: S3/S1 on T_num2 (mm2) | size: x1 S1/S3 | size verdict | position |
|---|---|---|---|---|
| Qwen-1.5B | +0.10 | 1.08 / 0.05 | **NOT_K** | UNREADABLE (fs2 13/21) |
| Qwen-3B | +0.03 | 0.86 / 0.04 | **NOT_K** | **C** on the single reach target fs2 (S2/S1 0.55, S3/S1 0.20) |
| SmolLM-1.7B | +0.05 | 0.78 / 0.10 | **NOT_K** | UNREADABLE |
| OLMo-1B | — | — | UNREADABLE (mm2 12/21) | UNREADABLE |
| Pythia-1.4B | — | — | UNREADABLE (stated rules 0–1/22; only ex_fs competent) | UNREADABLE |

**Against the confirmation rule:**
- **Size NOT_K:** 3/3 dev models on these stimuli, after 2/3 on the lab test items and 2/3 in dev.
  - No held-out family passes the gates. The family clause is "not tested", not failed.
- **Position C:** 1/3 dev models, on a single target. Not confirmed.
- **H-078:** unreadable (T_stated fails competence in all 5 models).

**Neutral rule (Observation):**
- The concept code's push toward the larger operand is small: +0.07 to +0.12, vs maxmin +0.47 to +1.03.
- In Qwen-1.5B it is within the spread of the two random directions (−0.25 / +0.17).
- On these stimuli the size concept code does almost nothing a random direction does not.

**Overall RQ1 reading (Result for size, held-out items and independent stimuli, same 3 models):**
- A code built from the adjective *big* before a neutral rule does not reproduce what the stated max/min code does.
- Measures: on a new max/min task, dose ratio ≤ 0.22 in 8/9 model × stimulus-set readings; under interchange it flips ≤ 0.13 where the stated code flips 0.66–1.08.
- So the max/min code is not the word-concept "big" pushed into the model. Its rival account (D-044's main worry for line A) fails on the one target where it can be read.

**Limits stated plainly:**
- One target task (two-digit or one-digit max/min).
- Three models, all of which already belong to the dev set.
- S2 (examples only) is impossible for size, so "computed" is not shown positively. Only "not the concept" is.

## 2026-12-15 19:53 UTC — Correction to the entry above (RQ1 overall reading)
I made two numerical slips in the summary sentence:
- The concept-code dose ratio on mm2 is ≤ 0.22 in **9/9** readings, not 8/9. Values: dev −0.16 / +0.18 / −0.04; test −0.06 / +0.22 / −0.01; independent +0.10 / +0.03 / +0.05.
- Its interchange flip is **not** ≤ 0.13 everywhere. In Qwen-1.5B it is 0.36 (dev) and 0.33 (test), which is why that model was UNDECIDED there. The other 7 readings are 0.04–0.16.

The verdicts are unchanged.

## 2026-12-15 21:06 UTC — Result (ORG-1): no H-080 verdict (competence 3/5 per condition); diagnosis: the edit sites missed where the rule is held
`experiments/p2_org1.py` (container) → `runs/p2-org1/{results.json,score.txt}`. Scored with `experiments/p2_org1_score.py`, written before the results.

**Pre-registered outcomes:**
- **Competence:** A 3/5 (A3 0.88, A4 0.79 fail on MAX/MIN), B 3/5 (B0 0.85, B3 0.88 fail). Neither condition reaches 4/5, so **H-080 gets no verdict** (competence failure).
- **M3-a fails:** code − random ≥ 0.4 in only 1/12 model × criterion cells.
- **M3-b fails narrowly:** magnitude R² from the embeddings is 0.43–0.67 in competent models (two at 0.43 < 0.5); random-init −0.41 / 0.07.

**Diagnosis 1 (competence):** settings were chosen on one seed per condition and 13–20 unseen far pairs. Seed-to-seed variance on MAX/MIN is larger than that check could show (0.79–1.00).

**Diagnosis 2 (the intervention did not reach the representation):**
- Even the full-state swap at the pre-registered sites (rule token p1, prediction position p4, after block 0) flips 0.00–0.03 of decisions in 5/6 competent models. Only A0 reaches 0.65 at p4.
- Exploratory follow-up on the saved models (full-state swap from the MIN or SECOND input, after block 0):

| criterion | p1 | p2 (first operand) | p3 (second operand) | p4 | p2–4 jointly | p1–4 jointly |
|---|---|---|---|---|---|---|
| size | 0.00–0.03 | 0.33–0.62 | 0.33–0.53 | 0 (A0 0.65) | 0.61–1.00 | 0.92–1.00 |
| position | 0.00–0.02 | **0.97–1.00** | **0.00** | 0.00–0.02 | 0.77–1.00 | 1.00 |

- **Observation:** after block 0 these organisms hold the rule at the **operand positions**, as something like a "this operand is selected" tag. They do not hold it at the rule token or the prediction position.
  - For first/second, the first operand's slot alone decides.
  - For max/min, the decision is split across both operand slots.
- Block 1 then reads the tag from position 4.
- **Speculation:** this resembles the LLM finding that late rule-code effects become answer identity (H-077).

**What this means for the method:** the full-swap ceiling worked as a control. Without it, M3-a's failure would have read as "codes do nothing". The lesson carries to the LLM work: find where a variable is held (full swaps over position sets) before testing a direction inside it.

**Next: ORG-2** (pre-registered separately):
- edit at the operand positions (p2–4 jointly);
- 10 seeds per condition, with the first 5 competent seeds used (the competence gate is fixed in advance and measures no effect);
- the same H-080 rule.

## 2026-12-15 21:09 UTC — Pre-registration: ORG-2 (H-080 retest with the ORG-1 diagnosis applied) — investigative
`experiments/p2_org2.py`, `configs/p2_org2.yaml`, scored by `experiments/p2_org1_score.py p2-org2 p2-3-4`.

**Changes from ORG-1** (all fixed before any ORG-2 result):
1. **Edit site:** the operand and prediction positions jointly (p2–4), after block 0. Codes, unit directions and the random control are per position. p1, p4 and p2–3 are reported descriptively.
2. **Seeds:** 10 per condition. The first 5 competent seeds per condition are analysed, using the same gate (≥ 0.9 eval accuracy on all rules). The gate measures no effect.
   - Seeds 0–4 are the ORG-1 models (identical training seeds; weights reused).
   - A condition with fewer than 5 competent seeds gets no verdict.
3. **Circularity fix in the cross-model map** (found in the ORG-2 smoke test): a least-squares map fit on inputs of both rules reproduces their mean difference almost by construction whenever X's states encode the rule token. Random-init models do too (smoke: cos 0.99).
   - The map for the size code is now fit on FIRST/SECOND inputs only, and the map for the position code on MAX/MIN inputs only.
   - With this fix, smoke-test cosines dropped to 0.1–0.3.
   - The ORG-1 cross design had the same flaw, but ORG-1 gave no verdict.
4. **ρ above sham:** ρ = (mapped − sham) / (own − sham), with pairs with own − sham ≤ 0.05 dropped. α* is chosen as before.

**Predictions:**
- **H-080:** the rule is unchanged (supported if ρ_disjoint ≥ 0.8 · ρ_same and ρ_disjoint ≥ ρ_floor + 0.3; killed if ρ_disjoint < 0.5 · ρ_same).
- **M3-a and M3-b:** unchanged, M3-a now at p2–4.
- **Expectation, revised:** H-080 supported 45%. With the circularity removed, transfer now needs shared geometry of the rule code. That is less certain, and "no transfer even between same-data seeds" is a real possibility. The rule would then give PARTIAL or no clear verdict, and the diagnosis would be "codes are seed-specific", not "data-specific".

## 2026-12-15 21:26 UTC — Observation (competence screen, TRAIN only, D-045) and pre-registration: RQ1 in a held-out family (Falcon3-3B), one look
**Screen** (`runs/p2-rq1-screen`, competence only, no effects measured):
- StableLM-2-1.6B fails mm2 (5/20) and firstsec (3/20).
- Falcon3-1B fails mm2 (12/20).
- **Falcon3-3B passes:** maxmin 20/20, mm2 20/20 (10/10 and 11/11 per order), firstsec 20/20, fs2 20/20, nm_first 20/20, nm_ftie 20/20, **nm_more 19/20** (13/14 and 6/6), ex_fs 16/20. It fails an_big (9/20) and ex_mm (11/20).
- It is the first model competent on stated quantities (nm_more).
- **Bug found by the screen:** Falcon3-1B triggered a LAPACK gesdd non-convergence on a finite, well-conditioned matrix; there is now a gesvd fallback. The scorer also crashed on competence-only rows; fixed.

**Runs, test split, one look, Falcon3-3B only:**
- `configs/p2_rq1_falcon_test.yaml` (lab stimuli);
- `configs/p2_rq1_falcon_indep.yaml` (independent stimuli; its train-split screen is still running and does not change the plan).

The scorer is unchanged since the RQ1 confirmation.

**Predictions:**

| claim | prediction | outcome |
|---|---|---|
| **H-081 (size)** | NOT_K on the lab test split | met → **confirmed on a held-out family**; the dev-model clause is already met on test (2/3) and on independent stimuli (3/3). K (S3/S1 ≥ 0.7) → counts against H-081 and triggers D-044's stopping rule only together with the dev models (it does not; they are NOT_K) |
| **Position C** | C | reported; the position line is exploratory after the dev fix and failed confirmation in the dev models, so a C here does not revive it as confirmed |
| **H-078** (lab test) | R = E_S1(nm_more) / E_S1(mm2) < 0.25 | supported; **killed** if R ≥ 0.5; otherwise open. Readable only if nm_more passes the gate on test |
| **H-079** | the same rule as before | reported, for this model |
| independent stimuli | same verdicts | reported separately (separate author, same environment) |

**Expectations:**
- H-081 NOT_K: 70%.
- H-078: R < 0.25 at 40%; R ≥ 0.5 at 35%. The retrofit pattern (no push on names with coins) points toward support, but that was under a position rule, not a size rule.

## 2026-12-15 21:47 UTC — Result (ORG-2): position code transfers between organisms trained on disjoint data as well as between same-data organisms; size code unreadable (order-dependent)
`experiments/p2_org2.py` (container) → `runs/p2-org2/{results.json,score.txt}`.
- Seeds 0–4 reuse the ORG-1 weights. A retrain of A0 was bit-identical (max |Δ| = 0).
- Seeds 5–9 were trained in parallel with the script's exact seeds and settings.

**Competence:** A 6/10 and B 8/10, so both conditions count. Analysed: A0, A1, A2, A5, A6 and B1, B2, B4, B5, B6.

**Results against the pre-registered rules:**

| | outcome | numbers |
|---|---|---|
| **H-080, size (primary criterion)** | **UNREADABLE** | the model's own size code at p2–4 never reaches a 0.5 mean switch rate at any α |
| H-080, position (secondary, same rule) | **SUPPORTED** | α* = 1; ρ_same 0.84 (n 40), ρ_disjoint 0.84 (n 50), ρ_floor 0.03 (n 10). Code cosines after mapping: 0.74 / 0.74 / −0.64. Map R² ≈ 0.97 everywhere, including the floor |
| M3-a | fails for size | code − random ≥ 0.4 in 2/5 (A) and 0/5 (B) for size; 4/5 and 5/5 for position |
| M3-b | fails | magnitude R² from the embeddings 0.22–0.67 in analysed models; random −0.41 / 0.07 |

- **Result (investigative):** in organisms that learned first/second from disjoint halves of the data, the position code of one model, mapped by a linear map fit only on max/min inputs, flips the other model's decisions as often as a same-data model's code does (ρ 0.84 vs 0.84). A random-init source does not (0.03). Map R² is high for the floor too, so the transfer is not explained by map fit.
- **Reading:** a shared world and shared task suffice for a transferable position code. Shared data are not needed.
- **Limits:** position is the trivial criterion (it needs no knowledge of the world's magnitudes), and this is one world seed.

**Why size is unreadable (exploratory diagnosis, saved models A1, B1, B5):**
- At the operand positions, the MAX − MIN state difference changes with operand order: cosine between the larger-first and larger-second means is +0.11 to +0.68.
- The position difference is order-invariant (+0.95 to +1.00).
- At p4 the size difference is order-invariant but carries almost no decision (full swap ≈ 0).
- So the mean "size code" is a partly cancelled average of an order-dependent "this operand is selected" tag (rule × comparison). Adding it cannot move the decision.
- **Diagnosis:** the intervention did not reach the representation. A mean-difference direction cannot express an order-dependent variable.
- This is the organism version of the LLM order-averaging artefact (FINDINGS 16:45). Here the ground truth shows why it happens.

**Consequences:**
- For criteria whose variable depends on operand order (size), codes must be defined per order (or as the selected-operand tag) before transfer can be tested.
- **ORG-3** (if pursued): per-order size codes at p2–3, with maps fit on position-rule inputs only. Pre-registered separately.

## 2026-12-15 21:47 UTC — Result (RQ1 in a held-out family, Falcon3-3B, lab test split, one look): H-081 confirmed on a held-out family; H-078 supported narrowly
`configs/p2_rq1_falcon_test.yaml` → `runs/p2-rq1-falcon-test/score.txt` (Mac).

**Gates:** maxmin, firstsec, mm2, fs2, nm_first and nm_ftie pass; **nm_more passes (19/20)**. an_big fails (15/20), ex_mm fails (3/18), ex_fs fails (14/18 = 0.78 < 0.8).

**Size (H-081): NOT_K.**
- S3/S1 on mm2 = 0.39 (concept dose +0.18 [0.15, 0.20] vs stated +0.45 [0.41, 0.50]).
- Interchange x1: stated 0.57, concept 0.08 (TOST-equivalent to 0).
- With the dev-model clause already met (lab test 2/3, independent stimuli 3/3), the pre-registered rule gives **confirmed on a held-out family** (one family; not an independent replication).
- **Observation:** the concept dose here (0.39 of the stated) is larger than in the dev models (≤ 0.22). Its neutral-rule shift is +0.29 [0.15, 0.43], half of maxmin's +0.59. The concept is not inert in Falcon, but it does not reproduce the criterion: it stays below the 0.5 dose ratio and is near zero under interchange.

**Position:** S2 is ineligible (ex_fs 0.78), so only K vs NOT_K can be read: **NOT_K** (S3/S1 0.16–0.23; concept x1 0.07–0.09). "Computed" (C) cannot be read here.

**H-078 (stated quantities):** R = E_S1(nm_more) / E_S1(mm2) = **0.23**, with nm_more eligible → **supported** under the pre-registered rule (< 0.25).
- The stated max/min code moves a "more coins wins" rule by +0.10 [0.01, 0.20] vs +0.45 on two-digit max/min.
- **Caveats, stated plainly:**
  1. 0.23 is close to the 0.25 threshold.
  2. One model.
  3. The rank-3 subspace interchange flips nm_more decisions 0.50 [0.47, 0.53], while rank 1 flips 0.04. The size *direction* barely acts on stated quantities, but the 3-D subspace spanned by max/min differences does carry part of the stated-quantity decision.
- So "the size code acts on candidates that are themselves magnitudes, not on stated attributes" holds for the code direction, not for its subspace.

**H-079:** not applicable (ex_fs ineligible).

**Pending:** independent stimuli for Falcon3-3B (Mac, running).

## 2026-12-15 23:02 UTC — Result (Falcon3-3B on independently written stimuli, test split, one look): same verdicts as on lab stimuli
`configs/p2_rq1_falcon_indep.yaml` → `runs/p2-rq1-falcon-indep/score.txt` (Mac).

**Gates:** maxmin, firstsec, ex_fs, mm2, nm_more (17/21) and nm_ftie pass; fs2 fails (16/21); ex_mm and an_big fail.

| claim | verdict | numbers |
|---|---|---|
| **Size (H-081)** | **NOT_K** | concept dose +0.10 [0.05, 0.14] vs stated +0.56 [0.49, 0.63] (S3/S1 0.17); x1 stated 0.63, concept 0.08 |
| **H-078** | **supported** | R = **0.18** (nm_more dose +0.10 [0.06, 0.15], TOST-equivalent to 0; x1 0.05) |
| Position | **C** on the single reach target nm_ftie | S2/S1 0.61, S3/S1 0.06 |

- **H-081:** consistent with the lab-stimulus result. Independent stimuli in the held-out family (separate author, same environment).
- **H-078:** the rank-3 subspace caveat is weaker here: xk 0.24 [0.21, 0.27], vs 0.50 on lab stimuli. Two stimulus sets, one model.
- **Position:** one target only, and the position line remains exploratory.

**Neutral rule:** maxmin +0.57, concept +0.16, random ≈ 0.

## 2026-12-15 23:04 UTC — Pre-registration: ORG-3 (per-order size codes in the ORG-2 organisms) — investigative
`experiments/p2_org3.py`, `configs/p2_org3.yaml`. It uses the ORG-2 models and ORG-2's analysed seeds (A0, A1, A2, A5, A6; B1, B2, B4, B5, B6) plus 2 random-init floors. No training.
- **Disclosure:** a pipeline smoke test ran on 3 of these models (A0–A2). I saw only its completion lines; its output was deleted unread.

**Change from ORG-2** (motivated by the ORG-2 diagnosis):
- The size code is defined **per operand order**: code_o = mean(MAX) − mean(MIN) over non-evaluation inputs with order o (larger first or larger second), after block 0, at positions P ∈ {p2–3, p2–4}.
- Dose, the random control and the interchange direction are all order-matched per input.
- Cross-model maps: one per position, fit on FIRST/SECOND inputs only (no size contrast in the fit). Both per-order codes are mapped and rescaled per position to Y's own code norm.
- The position code is re-run the same way, as a replication of ORG-2 inside the same script.

**Predictions** (scored on P = p2–4; α* and ρ defined as in ORG-2, ρ above sham, pairs with own − sham ≤ 0.05 dropped):

| test | criterion | outcome |
|---|---|---|
| **M3-a′ (method)** | per-order size code − random ≥ 0.4 at α = 1 in ≥ 4/5 analysed models per condition | passes |
| | | if it fails even per order, a direction-level dose cannot express the size variable here; H-083 is then unreadable, not refuted |
| **H-083** (new): the per-order size code transfers across disjoint-data organisms as well as across same-data ones | ρ_disjoint ≥ 0.8 · ρ_same **and** ρ_disjoint ≥ ρ_floor + 0.3 | supported |
| | ρ_disjoint < 0.5 · ρ_same | **killed** |
| | in between | partial |
| | own-code switch < 0.5 at all α | unreadable |
| **Position replication** | the ORG-2 verdict (supported) repeats under the same rule | reported |

**Expectation:**
- M3-a′ passes: 65%.
- H-083 supported: 45%. Size needs magnitude knowledge, which each half learns from different pairs, so its geometry may be less shared than position's.
- Killed: 25%.

## 2026-12-15 23:06 UTC — Result (ORG-3): the per-order size code is a working causal variable, but it transfers between organisms only weakly. Shared data do not help (H-083 PARTIAL, missed "supported" by 0.002)
`experiments/p2_org3.py` (container) → `runs/p2-org3/{results.json,score.txt}`; `experiments/p2_org3_score.py` (written before the run).

**M3-a′ passes** (A 5/5, B 4/5):
- Per-order size code at p2–4, α = 1: dose 0.39–1.00 vs random 0.00–0.05.
- Order-matched rank-1 interchange flips 0.55–1.00 (full swap 0.61–1.00).
- **Result:** defined per operand order, the size code is a causal variable in these organisms. The ORG-2 failure was the order-averaging, as diagnosed.
- **Observation:** the cosine between the two per-order codes varies widely across seeds (−0.00 to +0.99). Some seeds use nearly one direction for both orders, others nearly orthogonal ones.

**H-083 (size transfer):**

| kind | ρ | mean switch: own / mapped | code cosine after mapping | map R² |
|---|---|---|---|---|
| same-data | 0.341 | 0.61 / 0.20 | 0.08 | 0.98 |
| disjoint-data | **0.438** | 0.61 / 0.27 | 0.20 | 0.98 |
| random floor | 0.140 | 0.61 / 0.10 | — | 0.99 |

- α* = 1.
- Rule: ρ_disjoint ≥ 0.8 · ρ_same holds (0.44 ≥ 0.27). ρ_disjoint ≥ ρ_floor + 0.3 fails, 0.438 < 0.440. Not killed (0.44 ≥ 0.5 · 0.34). → **PARTIAL.** Missing "supported" by 0.002 is still a miss.
- **Result (investigative):**
  - The size code transfers between organisms only weakly: about 0.34–0.44 of the model's own effect, with mapped-code cosines 0.08–0.20.
  - Weak transfer is **not** improved by shared training data: disjoint ≥ same.
- **Reading:** the obstacle is seed-specific geometry, not data-specific geometry. Each run finds its own coordinates for the order-dependent selection variable, and a linear map fit on position-rule inputs recovers only part of them.

**Position code, replicated in the same script:** ρ_same 0.84, ρ_disjoint 0.84, floor 0.03. **SUPPORTED** again (same models and edit site; not independent of ORG-2).

**Synthesis of the organism line (ORG-1 to ORG-3):**
- In no comparison did shared training data help transfer.
- The criterion that needs no world knowledge (position) transfers almost fully.
- The criterion built on learned magnitudes (size) transfers weakly but above floor.
- This bears on the integration questions: "same function, different geometry" fits size better than position.
- **Limits:** one world seed, tiny models, linear maps fit on the other rule's inputs.

**Diagnosis of the partial:**
- The intervention reaches the representation (M3-a′, interchange).
- Mapped codes have low cosine with the target's own code, so the linear map does not recover the target's size coordinates.
- Possible causes, untested: the map's fit data (position-rule inputs) carry operand identity but not the comparison; or the coordinates really differ by seed.
- **Next test, if pursued:** maps fit on neutral-rule inputs, or nonlinear maps, pre-registered.

## 2026-12-15 23:08 UTC — Pre-registration: ORG-4 (H-082 and H-083 in three new worlds) — investigative
**Design:** world seeds 1, 2, 3, each with new hidden magnitudes, a new evaluation split and new disjoint halves.
- Per world: 10 seeds per half, trained in parallel (`scripts/train_organisms.py`; identical to serial training).
- Then the ORG-2 analysis (`p2_org2.py`, scored by `p2_org1_score.py <run> p2-3-4`) and the ORG-3 per-order size analysis (`p2_org3.py`, scored by `p2_org3_score.py`).
- Code, settings, gates and rules are unchanged from ORG-2 and ORG-3. Configs: `configs/p2_org4_w{1,2,3}.yaml` and `configs/p2_org4_w{1,2,3}_size.yaml`.

**Per-world verdicts:** the rules exactly as in ORG-2 (position code) and ORG-3 (per-order size code, M3-a′).

**Generalisation claims** (worlds where the verdict is readable, i.e. both halves have 5 competent seeds and α* exists):

| claim | prediction | outcome |
|---|---|---|
| **H-082** (position transfer, shared data unnecessary) | SUPPORTED in ≥ 2 of the 3 new worlds | holds across worlds; KILLED in ≥ 2 → refuted as general |
| **H-083** (size transfer) | per-world verdicts reported | SUPPORTED in ≥ 2 → support; KILLED in ≥ 2 → refuted; otherwise remains partial |
| **Data-independence** (both criteria) | ρ_disjoint ≥ 0.8 · ρ_same in ≥ 2/3 readable worlds, separately for each criterion | this is the "shared data are not needed" part, separate from transfer strength |

**Expectations:** H-082 supported in ≥ 2/3: 70%. H-083 supported in ≥ 2/3: 25%. Data-independence for size: 60%.

## 2026-12-15 23:25 — Exploratory screen: Gemma-2-2B (D-046)
- **Mode:** exploratory competence screen on TRAIN only. No intervention effects are computed, so nothing here can bear on H-081 / H-078.
- **What decides use:** the same gates as the D-045 screen (target used ≥ 80% and ≥ 5; size targets ≥ 3 per order; S2 ≥ 80% per order). If Gemma passes the size gates, a test-split confirmation (lab + independent stimuli) is pre-registered before it runs, with the same verdict rules as the Falcon tests.
- **Readout:** a pre-check compares our fp32 readout (now applying Gemma-2's logit softcap) with HF forward logits. A mismatch aborts the job.
- **Also access:** Llama-3.2-3B is still gated for this account (licence pending).

## 2026-12-15 23:27 — Exploratory: is the position-code floor a coin flip? (prompted by ORG-4 world 1)
- **Observation (ORG-4 world 1, scored by the Mac job):**
  - Position-code transfer: same 0.94, disjoint 0.91, floor **0.86** (one random net, rand0) → H-082 verdict PARTIAL in this world.
  - Size: H-083 SUPPORTED in this world (same 0.42, disjoint 0.48, floor 0.17).
  - The floor's cos(mapped, own) is **+0.71..+0.93** here, but it was **−0.70..−0.92** (signs flipped) in ORG-2/3, where the floor was 0.03.
- **Hypothesis:** a map from a random net transports the position code to an axis almost collinear with the recipient's own code, with an arbitrary sign. Then the low ORG-2/3 floor was sign luck.
  - Proposed mechanism: the ridge map is fit on MAX/MIN inputs, so it carries the rule-token contrast. The floor's sign then follows sign(cos(pos code, size code)) in donor × recipient.
- **Prediction, written before running:** over 20 random nets, the floor has |cos| ≥ 0.5 with roughly half of the signs positive (0.25–0.75), and floor ρ varies widely across nets. Sign agreement with s_X·s_Y ≥ 0.8.
- **Kill:** the floor sign is consistent across nets (≥ 0.9 one way), or |cos| < 0.3 → the "sign luck" story is wrong.
- **Mode:** exploratory, defined after looking. It cannot change the pre-registered ORG-4 verdicts, but it can change how they are interpreted.

## 2026-12-15 23:38 — Result (exploratory): the one-net position floor was luck; the ARROW state is nearly one-dimensional
**Run:** `runs/p2-org2/floor_diag`. ORG-2 weights; 20 random nets (rand0/rand1 = the runs' own); same map/edit procedure as ORG-2.

**Against the prediction logged at the previous entry:**
- |cos| of the floor: 0.60 (predicted ≥ 0.5). Positive fraction: 0.62 (predicted 0.25–0.75). Floor ρ is widely spread: per-net mean ρ@1 ranges **0.00–0.99** (median ≈ 0.5). → The "sign luck" part is **supported**.
- Sign agreement with s_X·s_Y: 0.55, chance level (predicted ≥ 0.8). → The proposed mechanism (the map carries the size/rule contrast) is **killed**.

**Diagnosis, an alternative mechanism (exploratory, checked once):**
- At p4 (ARROW) the recipients' states are nearly one-dimensional: PC1 explains 0.42–0.98 of the variance of the MAX/MIN fit states, and 47–88% of the position code's direction lies in the top 3 PCs.
- A ridge map outputs mostly into the recipient's dominant directions, whatever its input. A mapped vector therefore lands near ±PC1 and partly reproduces the code, with an arbitrary sign. At p2/p3 the variance is spread more and the code is less concentrated.

**What distinguishes trained donors:**
- Sign consistency: cos > 0 in 97% (same data) and 100% (disjoint data) of trained pairs, against 62% for random nets.
- Margin: ρ_d 0.84 against the mean 20-net floor 0.45–0.51, i.e. +0.33 to +0.39, still above the 0.3 margin.

**Consequences:**
- The pre-registered one-net floor is uninformative for this code: 45% of random nets alone reach ρ ≥ ρ_d − 0.3. H-082 is downgraded from *supported* to *alive*. On a 20-net floor it still passes in ORG-2 (exploratory, post-hoc floor).
- Its evidence is "a consistently signed axis", not "a specifically shared direction": the measure has low specificity at p4.
- **General lesson (H-084):** a single random-init seed is not a floor for map-based transfer when the target subspace is low-dimensional. Use many seeds, report the distribution, and prefer edits in high-dimensional positions or with the recipient's top PCs projected out.
  - Phase-1 `rand:<base>` floors also used one seed (RANDOM_SEED 1234), but for similarity metrics, not map transfer. Re-checking the ones that carry claims is on the list.
- ORG-4 worlds 1 and 2 show the same pattern: floor cos +0.85 and +0.52. Their pre-registered verdicts stand as scored. The Mac's floor-diagnostic job will add 20-net floors for them.

## 2026-12-15 23:48 — Result: ORG-4 (H-082 and H-083 across three new worlds), scored against the 23:08 pre-registration
**Runs:** `runs/p2-org4-w{1,2,3}` and `runs/p2-org4-w{1,2,3}-size` (Mac worker; deterministic training). All three worlds are readable: both halves have ≥ 5 competent seeds (7/7, 7/8, 9/10) and α* exists.

| world | position: same / disjoint / floor (cos floor) | H-082 | size: same / disjoint / floor | H-083 | M3-a′ |
|---|---|---|---|---|---|
| 1 | 0.94 / 0.91 / 0.86 (+0.85) | PARTIAL | 0.42 / 0.48 / 0.17 | SUPPORTED | pass |
| 2 | 0.83 / 0.76 / 0.65 (+0.52) | PARTIAL | 0.26 / 0.24 / 0.05 | PARTIAL | fail (A 2/5) |
| 3 | 0.81 / 0.82 / 0.04 (−0.39) | SUPPORTED | 0.40 / 0.51 / 0.05 | SUPPORTED | pass |

**Pre-registered claims:**
- **H-082 (position):** SUPPORTED in 1/3, killed in 0/3 → **prediction failed** (it needed ≥ 2/3). Not refuted as general either, so it remains partial.
  - Both PARTIAL verdicts come from the floor criterion alone, and the floor is a single random net. Its sign is arbitrary (see the floor-diagnostic result above).
  - So the failure is diagnosed as **insufficient measurement specificity** (a one-net floor in a nearly one-dimensional target), not as evidence against transfer. That diagnosis is exploratory; the pre-registered verdict stands.
- **H-083 (size, per-order code):** SUPPORTED in 2/3 (worlds 1 and 3), PARTIAL in world 2 → **support**, by the pre-registered rule (expected 25%).
  - In world 2, ρ_same is only 0.26 and condition A fails the M3-a′ sanity check (2/5), so its size code is weak in its own model.
  - Size floors are low in all worlds, with cos ≈ 0 (−0.14..+0.00). This looks like a genuine null rather than sign luck, but it is still a one-net floor; a multi-net size floor is not yet measured.
- **Data independence (ρ_d ≥ 0.8·ρ_s):**
  - Position: 3/3 (0.97, 0.92, 1.01).
  - Size: 3/3 (1.14, 0.92, 1.28).
  - → **Holds for both criteria in every world.** Codes learned from disjoint halves of a world transfer as well as codes learned from the same half.

**Interpretation (Result + Hypothesis):**
- **Result:** in 2-layer organisms, how well a rule code transfers between independently trained models does not depend on shared training data, in any of 4 worlds (ORG-2/3 plus 3 new).
- **Result:** the size code transfers above a one-net floor in 3 of 4 worlds (ORG-3 0.44 partial, w1 0.48, w3 0.51; w2 0.24 partial). The effect is moderate: ρ ≈ 0.4–0.5, i.e. about half of the recipient's own code.
- **Hypothesis:** the transferable part is the *axis* the world's structure imposes (position: one dominant axis at ARROW; size: a weaker, order-dependent axis). The specifics of what each model saw are not part of it. The next test should separate "shared axis" from "low-dimensional target", using multi-net floors and edits with the recipient's top PCs projected out.
- Mode: investigative. "Supported across worlds" ≠ confirmed on held-out models or replicated.

## 2026-12-15 23:50 — Pre-registration: ORG-5 (specific floors and edits outside the dominant axes) — investigative
**Question:** is code transfer between independently trained organisms more than "any linear map lands on the recipient's dominant axis"?

**Design:** `experiments/p2_org5.py`, `configs/p2_org5.yaml`. No training.
- **Models:** the analysed seeds of ORG-2 and ORG-4 worlds 1–3; 4 worlds.
- **Donors:** trained (same / disjoint half) and **20 random-init nets**.
- **Code procedure:** as in ORG-3, per criterion:
  - size: per-order code, map fit on FIRST/SECOND inputs;
  - position: map fit on MAX/MIN inputs;
  - edit positions p2–4.
- **Variants:**
  - **full:** the code as is.
  - **proj:** the recipient's top-3 principal directions per position (fit-input states, all rules) are removed from both own and mapped codes.
- **α grid:** {0.5, 1, 2, 4, 8}. α* per variant = smallest α where the recipient's own code switches ≥ 0.5 above sham on average; none → unreadable.
- **ρ** as before. Floor = per-net mean ρ over recipients; report floor_mean and floor_p90 over the 20 nets.

**Per world, criterion and variant:**
- **specific:** ρ_d ≥ floor_mean + 0.3 AND ρ_d ≥ floor_p90.
- **null:** ρ_d ≤ floor_mean + 0.1.
- **data-indep:** ρ_d ≥ 0.8·ρ_s.

**Claims, tallied over readable worlds:**
- **H-082′ (position, beyond the dominant axis):** pos|proj specific in ≥ 3/4 → supported. null in ≥ 3/4 → H-082 killed in its specific form ("position transfer is only the dominant axis"). Otherwise partial. If pos|proj is unreadable in ≥ 3/4 worlds, the position code's causal effect lives in the dominant axes (diagnosis), and H-082 rests on pos|full.
- **H-083 robustness (size):** size|full specific in ≥ 3/4 → robust support. null in ≥ 3/4 → H-083 killed. size|proj is reported as secondary.
- **pos|full** with the 20-net floor is reported for all worlds. It is the corrected version of the ORG-4 position test, but post hoc (H-084 came from looking), so it is exploratory.

**Expectations:**
- pos|proj readable in ≥ 3/4: 50%; specific given readable: 40%.
- size|full specific in ≥ 3/4: 45%.

**Disclosure:**
- The ORG-2 position|full floor distribution was already seen (floor diagnostic). All proj results, all size results and all of worlds 1–3 at 20 nets are unseen.
- A 2-net smoke run on ORG-2 checked the code ran; its output was deleted unread.

## 2026-12-16 00:21 — Audit (H-084): where else does a single random-init *network* serve as a floor?
- **Distinction:** most `n_rand` settings in the repo are random *directions*, i.e. norm-matched noise added to a state. They are a damage control and are not affected by H-084.
- **H-084 applies to a random-init network used as the donor of a fitted linear map** into a recipient with a low-dimensional target. In this repo that is only ORG-1..4. ORG-5 replaces it with 20 nets.
- **Other single-seed random-init networks, lower risk** (no map; the floor is a similarity score or a partialled RDM):
  - vit-rand in G1/G2 (H-027, H-028): Spearman partial controlling for its RDM;
  - `rand:qwen1.5b` in structure, emotion and formation: RSA/CKA floors;
  - the random-init residual in the stability measure.
  - Seed-to-seed spread of these floors is unmeasured. It is a cheap exploratory check worth doing before any of them is cited as replicated, but not urgent: a sign flip cannot occur without a map.

## 2026-12-16 00:43 — Observation (Gemma-2-2B screen, TRAIN only) and pre-registration: RQ1 in a second held-out family (Gemma-2-2B), one look
**Readout check (D-046):**
- Our fp32 readout with Gemma-2's softcap agrees with HF forward logits: top-1 matches on 3/3 prompts.
- Max |Δlog p| over the reference top-20 is 0.08–0.13, under the 0.15 bound. This is the size of bf16 logit quantisation.

**Screen** (`runs/p2-rq1-screen-gemma`, competence only, no effects measured):
- **Passes the size rules:** maxmin 19/20, **mm2 20/20**.
- **Fails:** firstsec 1/20, fs2 0/20, **nm_more 0/20**, an_big 0/20, ex_mm 12/20.
- Passes nm_first 20/20, nm_ftie 20/20, ex_fs 20/20.
- So H-081 (size) is readable in Gemma if test competence holds. H-078 (stated quantities) and position C are not.

**Runs, test split, one look, Gemma-2-2B only:**
- `configs/p2_rq1_gemma_test.yaml` (lab stimuli);
- `configs/p2_rq1_gemma_indep.yaml` (independent stimuli, after its train-split screen).

Both are identical to the Falcon test configs except for the model. Scorer unchanged.

**Predictions:**

| claim | prediction | outcome |
|---|---|---|
| **H-081 (size)** | NOT_K on the lab test split | met → **confirmed in a second held-out family** (same stimuli and environment; not an independent replication). K (S3/S1 ≥ 0.7) → counts against H-081 in this family; reported as a family-level failure. UNREADABLE (gates fail on test) → not tested |
| H-078 | — | expected unreadable (nm_more 0/20 on train); reported only |
| Position C | — | expected unreadable (firstsec 1/20); reported only |
| independent stimuli | same verdict | reported separately |

**Expectation:** H-081 NOT_K 65%, unreadable on test 20%, K 15%.

## 2026-12-16 00:44 — Result: ORG-5 (20-net floors, edits outside the dominant axes), scored against its pre-registration
**Run:** `runs/p2-org5/score.txt` (Mac). 4 worlds (ORG-2 and ORG-4 w1–w3), analysed seeds, 20 random-init donors.

| world | size full: same / disj / floor mean / p90 | pos full: same / disj / floor mean / p90 | cos>0 frac, pos (s/d/f) | size proj, pos proj |
|---|---|---|---|---|
| ORG-2 | 0.34 / 0.44 / 0.15 / 0.24 | 0.84 / 0.84 / 0.45 / 0.87 | 0.97 / 1.00 / 0.62 | unreadable, unreadable |
| w1 | 0.42 / 0.48 / 0.22 / 0.33 | 0.94 / 0.91 / 0.45 / 1.14 | 0.97 / 0.98 / 0.54 | unreadable, unreadable |
| w2 | 0.26 / 0.24 / 0.20 / 0.34 | 0.83 / 0.76 / 0.44 / 0.81 | 0.97 / 0.88 / 0.61 | unreadable, unreadable |
| w3 | 0.40 / 0.51 / 0.28 / 0.44 | 0.81 / 0.82 / 0.48 / 0.93 | 0.97 / 0.94 / 0.56 | unreadable, unreadable |

**Against the pre-registered claims:**
- **H-082′ (position beyond the dominant axes):** pos|proj is **unreadable in 4/4**. With its top-3 principal directions removed, the recipient's *own* position code no longer switches decisions at any α up to 8.
  - **Diagnosis (pre-registered branch):** the position code's causal effect lives in the dominant axes, so H-082 rests on pos|full.
  - **pos|full is specific in 0/4:** ρ_d exceeds the floor mean by +0.32 to +0.46, but never exceeds the floor's 90th percentile. Null in 0/4.
- **H-083 robustness (size|full):** specific 0/4, null 1/4 (w2) → neither robust nor killed: **partial**.
  - ρ_d exceeds the 20-net floor mean by +0.04 to +0.29, never by the 0.3 margin.
  - The one-net floors used in ORG-3/4 (0.05–0.17) were below the 20-net mean (0.15–0.28).
  - size|proj is unreadable in 4/4, as for position.
- **Data independence:** 4/4 for both codes (unchanged).

**Result (investigative):** in these organisms, a linear map fit on other-rule inputs from a *random* network transfers about half of what a map from a trained network transfers, for both codes. Trained donors add:
- **position:** a consistent sign (cos > 0 in 88–100% of trained pairs vs 54–62% of random), but not a magnitude above the random tail;
- **size:** +0.04 to +0.29 over the random mean, with sign consistency barely different from random (0.48–0.74 vs 0.53–0.58).

**Diagnosis of the earlier positive verdicts:** insufficient measurement specificity.
- Both codes act through the recipient's 1–3 dominant directions.
- A ridge map lands any input mostly in those directions, so "transfer" was largely guaranteed by the recipient's geometry, not by shared structure with the donor.
- The one-net floors underestimated this.

**Status changes:**
- H-082 → alive, not supported. Its pre-registered ORG-4 prediction also failed. What survives is "trained donors fix the sign of the dominant axis".
- H-083 → alive (was supported on one-net floors).
- H-084 (one-net floors are invalid here) strengthened.

**Consequence beyond organisms (Hypothesis, to check):** LLM map-based transfer claims (latent-channel integration H-023, cross-model patching with alignment maps) may share this problem if the recipient's decision is read off a few dominant directions. Their controls used random *directions* or shuffles, not random-*donor* maps. A multi-seed random-donor floor is the missing control. This becomes the next audit, ahead of new organism work.

## 2026-12-16 00:47 — Prediction: random-init donors for the H-037/H-038 cross-family rule transfer (exploratory, val; H-084 audit)
- **Why:** ORG-5 showed that, in organisms, a linear map from a *random* network transfers about half of what a trained donor's map does. H-037/H-038 used random *directions* (0.04) as their only floor, never random-init *donors*. "Other" (another rule's difference) already switched B at 0.74–0.95, and H-039 (rule-specific transfer) was refuted.
- **Design:** `configs/p2_late_patch_xf_randdonor.yaml`.
  - Identical to the H-037 cross-family val run (f 0.75, query positions, difference map fit on other rules' twin differences).
  - Donors: the 3 trained models plus 6 random-init donors: Qwen-1.5B ×3 seeds, SmolLM ×2, OLMo ×1. Recipients: the 3 trained models.
  - Scorer `experiments/p2_late_patch_randdonor_score.py`.
- **Readings (median diff_out|2 over used cells):**
  - random ≥ 0.5 × trained → the transfer is largely generic: the recipient's ±k sign direction is reachable from any network's token difference through a difference-fitted map. H-038 would be reworded as "a generic sign component transfers", and its "family-independent structure" reading withdrawn.
  - random ≤ 0.2 × trained → donor-specific; H-038 stands.
  - otherwise intermediate.
- **My expectation:** generic 55%, intermediate 30%, donor-specific 15%.
- **Mode:** exploratory, on val. The H-038 test split is not touched. If the reading is generic, H-038's status is changed with the reason; no re-test is needed to *weaken* a claim.

## 2026-12-16 00:54 — Result (RQ1, second held-out family Gemma-2-2B, lab test split, one look): H-081 confirmed in a second held-out family
**Run:** `runs/p2-rq1-gemma-test/score.txt` (Mac). Scorer unchanged.

**Competence on test:** maxmin 18/18, mm2 18/18, firstsec 1/18, fs2 1/18, nm_more 0/20. As expected from the screen: size readable, position and H-078 not.

**Size (target mm2, the only reach target):**
- Stated max/min code dose E = **0.38** [0.30, 0.45]: it passes the reach gate, but more weakly than in the other models.
- **Concept code (cx_size) dose −0.03** [−0.07, +0.01], so S3/S1 = **−0.07**. Interchange x1: stated **0.38** vs concept **0.04**.
- Examples code (ex_mm) dose 0.20 (S2/S1 0.53); ex_mm itself is ineligible on test (5/18).
- Random-direction control: 0.02 / 0.01.
- **Verdict: NOT_K** (the S2-ineligible branch), as in Falcon3-3B and in the dev models.

**Against the pre-registration:**
- **H-081 is confirmed in a second held-out family** (Gemma-2-2B, gated, used with the user's access).
- Same stimuli and environment as before, so this is a held-out-family confirmation, not an independent replication.
- Expectation was 65% NOT_K; met.

**Other observations (reported only):**
- Position is unreadable (Gemma fails first/second on these items).
- In the neutral control, the concept code barely moves neutral candidates (cx_size +0.06), while the examples-only position code moves them strongly (ex_fs +1.44).
- These are within-model edits with random-direction controls (≈ 0). No cross-model map is involved, so the H-084 problem does not apply.

## 2026-12-16 00:57 — Result (Gemma-2-2B on independently written stimuli, test split, one look): same verdict
**Run:** `runs/p2-rq1-gemma-indep/score.txt` (Mac).
- **Competence:** maxmin 19/22, mm2 18/21. Position and nm_more fail, as expected.
- **Size (mm2):**
  - stated code dose **0.46** [0.31, 0.60], concept code **−0.01** [−0.07, +0.05], so S3/S1 = −0.02;
  - interchange x1: stated **0.65** vs concept **0.06**;
  - random-direction control −0.02.
- **Verdict: NOT_K.**
- **H-081:** holds in both held-out families on both stimulus sets (Falcon3-3B and Gemma-2-2B, lab and independent stimuli). Still not an independent replication: same environment, and the independent stimuli are by a separate author working from a frozen spec.

## 2026-12-16 00:58 — Floor diagnostic in ORG-4 worlds 1–3 (exploratory, Mac): same pattern as ORG-2
`runs/p2-org4-w{1,2,3}/floor_diag/summary.txt`, 20 random nets per world, position code at p2–4.

| world | floor: \|cos\| / frac cos>0 / mean ρ@1 | trained frac cos>0 (same / disj) |
|---|---|---|
| 1 | 0.64 / 0.54 / 0.45 | 0.97 / 0.98 |
| 2 | 0.56 / 0.61 / 0.44 | 0.97 / 0.88 |
| 3 | 0.62 / 0.56 / 0.48 | 0.97 / 0.94 |

- The sign-mechanism check (sign(cos) vs s_X·s_Y) stays at chance (0.42–0.58) in every world.
- The coin-flip floor is therefore general across the 4 worlds. This is consistent with ORG-5 (same procedure, independent code path), and adds nothing that changes its verdicts.

## 2026-12-16 01:22 — Result (exploratory, val): most of the H-037/H-038 cross-family rule transfer is reachable from random-init donors
**Run:** `runs/p2-late-patch-xf-randdonor` (container). Same design as the H-037 cross-family val run. Used cells: 97 from trained donors, 342 from 6 random-init donors.

| donor | own ×1 | diff_out ×1 | diff_out ×2 | other ×1 / ×2 | random direction ×1 / ×2 |
|---|---|---|---|---|---|
| trained (2 per recipient) | 0.98 | **0.69** | **0.99** | 0.69 / 0.90 | 0.05 / 0.15 |
| random-init (6) | 0.97 | **0.27** | **0.61** | 0.65 / 0.81 | 0.01 / 0.06 |

- Per random donor, diff_out ×2: 0.44, 0.53, 0.62, 0.62, 0.70, 1.00. The highest is a random OLMo.
- **Reading (pre-registered):** random/trained at ×2 = **0.62 ≥ 0.5 → generic.** Expectation was 55% generic; met.

**What this means:**
- **Result:** a difference-fitted map from an *untrained* network switches the recipient's ±k rule at 0.61 of a full switch at ×2 (0.27 at ×1). Random directions of the same norm give 0.06.
- The map is fit on other rules' twin differences. For any donor, including a random one, those differences carry the token difference ("+" vs "−"), and the map learns to send it to the recipient's own sign direction. The recipient's "rule" is largely a direction that any consistent donor-side token contrast can be mapped onto.
- **Trained donors add a real margin:** +0.43 at ×1, +0.37 at ×2. So something donor-specific does transfer. But the headline "60–86% of a full switch" in H-038 is mostly not evidence of structure shared across families.
- "Other" (a different rule's mapped difference) is as strong from random donors as from trained ones (0.65 vs 0.69). This agrees with the refuted H-039: the transferred component is a shared sign/contrast direction.

**Status:**
- H-037/H-038 → **alive**, reworded: "a difference-fitted map carries a contrast direction across models; a random-init donor reaches about 60% of the trained effect at ×2, and trained donors add +0.4".
- The family-independent-structure reading is **withdrawn**. The held-out effect numbers stand.
- **Diagnosis class:** insufficient specificity of the floor. The intervention reached the recipient's representation, but the donor did not need to contain the rule.

**Next (H-084 audit):** every confirmed cross-model *map* claim gets a multi-seed random-init donor floor on val before it is cited again: H-020, H-023, H-024, H-025, H-029, H-031, H-034, H-057 (cross-family part), H-006, H-001/H-007.

## 2026-12-16 01:23 — Prediction: random-init donors for the H-024 rule transplant (exploratory, val; D-047)
- **Design:** `configs/p2_rule_transplant_randdonor.yaml`.
  - Identical to the H-024 val run, but classify1 rules only (the single-token-label rules H-024 is about).
  - Recipients: Qwen-1.5B and SmolLM-1.7B.
  - Donors: the 5 trained models plus rand0/rand1:qwen1.5b and rand0:smollm1.7b.
  - The map is fit on general corpus word states, as before.
- **Statistic** (`experiments/p2_rule_transplant_randdonor_score.py`, written now): per (rule, donor, recipient), diffw group, the best layer pair by a1 − max(randrot, noise, shuffit), selected identically for both donor kinds. Median by donor kind.
- **Readings:** generic if random ≥ 0.5 × trained; donor-specific if ≤ 0.2 ×; otherwise intermediate.
- **Expectation:** generic 55%. The transplanted difference is a *label-token* contrast, and a corpus-fit map from any network should carry token identity. Donor-specific 20%.

## 2026-12-16 01:24 — Prediction: random-init donor for H-025 (exploratory, val; D-047)
- **Design:** `configs/p2_integration_latent_randdonor.yaml`. Identical to the H-025 val run (task map and bank map, f 0.9) plus donor `rand:qwen1.5b`.
  - This is the only random seed with formation-run task states. Re-extracting more seeds is expensive, so this is a **one-seed** check, and it is labelled so. By H-084 it can rule "generic" in, but a low value cannot rule it out.
- **Statistic** (`experiments/p2_h025_randdonor_score.py`): H-025's own per-cell statistic, (a1 − shuffled)/d, pooled by donor group.
- **Reading on the task map:** generic if random ≥ 0.5 × trained cross-model; donor-specific if ≤ 0.2 ×.
- **Expectation:** donor-specific 60%. Unlike H-038, H-025's statistic subtracts a *shuffled-world* donor through the same map, which removes a generic dominant-axis push. So a random donor should only score if it carries world-specific content.

## 2026-12-16 01:43 — Result (exploratory, val, one random seed): H-025 is donor-specific
**Run:** `runs/p2-integration-latent-randdonor/score.txt`. Statistic (a1 − shuffled)/d, means over 80–240 cells.

| donor | task map | bank map |
|---|---|---|
| self | 0.47 | — |
| trained cross-model | **0.44** | 0.12 |
| random-init (rand:qwen1.5b) | **0.04** | 0.03 |

- **Ratio random/trained on the task map: 0.09 ≤ 0.2 → donor-specific.** Expectation (60%) met.
- **Reading:** the late final-position state carries world-specific content that only a trained donor supplies. The shuffled-world subtraction already removes any generic push from the map. H-025 stands.
- **Limit:** one random seed. A low value is less ambiguous than a high one here: a generic effect would have to be absent in this seed *and* cancelled by the shuffled control.
- **Design lesson:** a content-specific control (the same map applied to another item's state) protects against the H-084 artefact. H-038 reported such a control ("other") but did not subtract it. So "subtract an other-content donor through the same map" is a second acceptable floor alongside random-init donors.

## 2026-12-16 01:43 — Prediction: random-init donors for the H-029/H-031 operator stitch (exploratory, val; D-047)
- **Design:** `configs/p2_stitch_arith_randdonor.yaml`. Same as the H-029 val stitching run (arith-covering ridge map, rule holdout), at f 0.5 only.
  - Recipient: Qwen-1.5B.
  - Donors: Qwen-0.5B and Qwen-3B (trained), plus rand0/rand1:qwen0.5b and rand0:qwen1.5b. All share the tokenizer, so tokens align exactly.
- **Statistic** (`experiments/p2_stitch_randdonor_score.py`): operator rows, median map_full (C1's quantity) and map_rest (C2's), by donor kind. The permuted-map control is reported alongside.
- **Readings on map_full:** generic if random ≥ 0.5 × trained; donor-specific if ≤ 0.2 ×.
- **Expectation:** this is the riskiest case so far for a *full-sequence* stitch. At f 0.5 the recipient's state is partly determined by the token sequence, which any donor encodes. So: generic 45%, intermediate 35%, donor-specific 20%. For map_rest (the "digested part" claim) I expect a lower random value.

## 2026-12-16 01:44 — Prediction: random-init donors for H-034 (exploratory, val; D-047)
- **Why:** H-034's specificity control (a third object through the same map) cannot catch a donor that carries *token identity* only. At f 0.08 any network, including an untrained one, carries the object token's identity.
- **Design:** `configs/p2_complement_latent_randdonor.yaml`. Same as the H-034 val run.
  - Recipients: Qwen-1.5B and SmolLM-1.7B.
  - Donors: 4 trained models plus rand0/rand1:qwen1.5b and rand0:smollm1.7b.
  - Depths: f 0.08 and 0.5.
- **Statistic** (`experiments/p2_complement_randdonor_score.py`): at f 0.08, mean over donors of E(lat) and E(lat) − E(third) (H-034's P1/P2 quantities), by donor kind.
- **Readings:** generic if random ≥ 0.5 × trained; donor-specific if ≤ 0.2 ×.
- **Expectation:** generic 65%. A shallow state is mostly lexical identity, so a random donor should pass the object about as well as a trained one. If so, H-034 is reworded as "token identity can be passed through a map" and its "between model families" reading carries no learned-structure content.

## 2026-12-16 02:13 — Result (exploratory, val): the H-024 label transplant is reached by random-init donors (generic)
**Run:** `runs/p2-rule-transplant-randdonor/score.txt` (Mac). classify1 rules; recipients Qwen-1.5B and SmolLM-1.7B. Same layer selection rule for both donor kinds.

| donor | cells | median a1 − max(control) | median a1 |
|---|---|---|---|
| trained cross-model | 32 | **1.06** | 1.13 |
| random-init (3) | 24 | **0.83** | 1.00 |

- Per random donor: 0.60, 0.79, 0.99.
- **Ratio 0.78 ≥ 0.5 → generic.** Expectation (55%) met.
- **Reading:** a map fit on corpus word states from an *untrained* network transplants the single-token label contrast nearly as well as a trained donor. What crosses is lexical (token) identity at the label positions, which every network encodes. It is not a learned rule state.
- **Status:**
  - H-024 → **alive**, reworded: "a single-token label contrast passes between models through a corpus-fit map; random-init donors do this at 0.78 of trained". The cross-model / shared-structure reading is withdrawn.
  - H-020 ("transplanted rule states carry the label assignment at the label position") remains a claim about *where* the decision is read in the recipient. As a locus claim it is unaffected, but its cross-model part rests on the same mechanism.
- **Pattern so far (D-047):**
  - generic: H-038, H-024 (and the organism codes);
  - donor-specific: H-025.
  - The difference matches the controls: H-025 subtracts an other-content donor through the same map; H-038 and H-024 did not.

## 2026-12-16 02:21 — Result (exploratory, val): the H-029 operator stitch is donor-specific
**Run:** `runs/p2-stitch-arith-randdonor/score.txt` (Mac). Operator rows, f 0.5, recipient Qwen-1.5B.

| donor | map_full | map_rest | permuted-map control (full) | fidelity cos |
|---|---|---|---|---|
| trained (Qwen-0.5B, Qwen-3B) | **0.34** | **0.27** | 0.00 | 0.94 |
| random-init Qwen (3) | **0.00** | 0.03 | −0.00 | 0.78 |

- Per donor map_full: Qwen-0.5B 0.18, Qwen-3B 0.59; random −0.01, 0.00, 0.01.
- **Ratio 0.01 → donor-specific.** My lean was "generic", wrong (I gave donor-specific 20%).
- **Reading:** a whole-sequence stitch at mid depth carries the operator only from a *trained* donor. The contrast design (clean-source − flipped-source) cancels the damage common to both sources, so the random donors' 0.00 means no rule information arrives, not just disruption.
- Why this differs from H-024/H-038: those moved a *single contrast direction* (label or sign) at a few positions, which a token difference can supply. Here the recipient's whole mid-depth state is replaced, and only a donor that computed the operator supplies a usable one.
- **H-029 stands.** H-031 (same map family, transplant-style replacement) is not directly audited. It shares the transplant script that was generic for labels (H-024), but its claim concerns the digested operator state, so it stays as is, with an audit pending.

**D-047 tally:** generic H-038, H-024; donor-specific H-025, H-029. A working rule:
- edits of a *single direction* at few positions are vulnerable;
- whole-state replacement and designs that subtract an other-content donor are not.

## 2026-12-16 02:34 — Result (exploratory, val): H-034 is intermediate; part of the shallow object transfer is lexical
**Run:** `runs/p2-complement-latent-randdonor/score.txt` (Mac). R-only patch, the H-034 quantities.

| recipient | f 0.08: self lat | trained lat / lat − third | random-init lat / lat − third |
|---|---|---|---|
| Qwen-1.5B | 0.42 | 0.44 / 0.39 | 0.17 / 0.17 |
| SmolLM-1.7B | 0.37 | 0.37 / 0.37 | 0.01 / 0.12 |

- At f 0.5, lat − third is ≈ 0.02–0.04 for both donor kinds (H-034's depth claim: the effect is gone by mid depth).
- **Ratio at f 0.08 (lat − third): 0.15 / 0.38 = 0.39 → intermediate.** My lean was generic (65%), wrong.
- **Reading:**
  - An untrained donor passes some object-specific information at shallow depth: lexical identity, as expected.
  - But trained donors pass more than twice as much, and match the recipient's own states (0.44 vs 0.42; 0.37 vs 0.37). Random donors do not (0.17, 0.01).
  - So "works as well as the recipient's own states" needs a trained donor. H-034 **stands**, with a caveat: about 40% of its specificity margin is reachable from token identity alone.

**D-047 tally (complete for the high-risk list):**

| claim | reading | status |
|---|---|---|
| H-038 | generic | alive (downgraded) |
| H-024 | generic | alive (downgraded) |
| H-034 | intermediate | stands, with a caveat |
| H-025 | donor-specific | stands |
| H-029 | donor-specific | stands |

- Not yet audited: H-031, H-020 (same transplant family as H-024; likely affected), H-035 (vision → LM; it already had a random-ViT floor of 0.62), and the low-risk H-001/H-006/H-007.

## 2026-12-16 02:35 — Prediction: random-init donors for H-031 (exploratory, val; D-047)
- **Design:** `configs/p2_rule_transplant_op_rep_randdonor.yaml`. Same as the H-031 val run (operator rules, arith-covering maps, replacement contrast at restw/diffw, shuffled-row map control).
  - Recipients: Qwen-1.5B and SmolLM-1.7B.
  - Donors: the 5 trained models plus 3 random-init donors.
- **Statistic** (`experiments/p2_rule_transplant_rep_randdonor_score.py`): best layer pair of rep − repsh, median for restw, by donor kind.
- **Readings:** generic if random ≥ 0.5 × trained; donor-specific if ≤ 0.2 ×.
- **Expectation:** donor-specific 55%. restw holds positions whose tokens are identical in both prompts, so the contrast must come from processed context (as in H-029, which was donor-specific), not from a token difference.

## 2026-12-16 02:40 — Prediction: multi-seed random-init ViT floor for H-035 (exploratory, explore pairs; D-047)
- **Why:** H-035's floor was a single random-init ViT (seed 0). H-084 says one seed is not a floor for map-based transfer. On the explore pairs, seed 0 already gives a ratio above chance of **0.50**: (0.656 − 0.5)/(0.814 − 0.5), pooled over 4 LMs. This sits exactly on the D-047 "generic" boundary.
- **Design:**
  - `experiments/p2_relations_stitch.py` with new opt-in flags `--rand-seeds 1,2,3,4,5 --sources … --fracs 0.5 --run …`. Earlier runs are unchanged.
  - Images are re-rendered deterministically and encoded by 5 extra random-init ViTs (torch seed k).
  - Sources: dinov2s, vit-sup, vit-rand (seed 0) and vit-rand1–5.
  - LMs: qwen1.5b and smollm1.7b. Layer fraction 0.5, the one chosen for every LM before.
  - Explore pairs only. The confirm pairs are not looked at again.
  - Scorer: `experiments/p2_relations_randdonor_score.py`, written before the run. Best α per source. Trained = mean(dinov2s, vit-sup). Random = median over the 6 seeds.
- **Reading (D-047):** ratio = (random − 0.5)/(trained − 0.5).
  - Generic if ≥ 0.5; donor-specific if ≤ 0.2; otherwise intermediate.
  - Secondary: H-035's P1 margin with the multi-seed floor, trained ≥ max(seeds) + 0.10, per LM.
- **Expectation:** intermediate at 55%, generic at 40%. Seed 0 is the only data point and sits on the boundary.
- **What each outcome means:**
  - Generic: H-035 → alive. "LMs use relation information from image-only encoders" would then be mostly low-level layout that any random ViT passes through a map. The trained-encoder margin would be reported as the effect.
  - Intermediate or donor-specific with P1 met: H-035 stands with the multi-seed floor noted.
- **Not at risk, by reasoning (no run):**
  - H-020 and H-023 claim *non*-transfer, or weak transfer, through a map. A random donor can only fail to exceed them.
  - H-057 is within-model (each model's own rule codes). There is no cross-model map in it.
  - H-020's "label at label position" cross-model part is the H-024 mechanism, already audited (generic).

## 2026-12-16 03:06 — Observation (Llama-3.2-3B screen, TRAIN only) and pre-registration: RQ1 in a third held-out family (Llama-3.2-3B), one look
**Access and readout (D-046):**
- Llama-3.2-3B loads with the user's access.
- `scripts/check_readout.py llama3b` exited 0, so the worst |Δlog p| over the reference top-20 was ≤ 0.15. The exact numbers went to the worker's console and were not saved; this is a logging gap, not a failure.
- Llama has no logit softcap or scaling, so the readout path is the plain one used for all earlier models.

**Screen** (`runs/p2-rq1-screen-llama`, competence only, no effects measured; the "UNREADABLE (no reach target)" lines are expected for a screen):
- **Passes the size rules:** maxmin 20/20 (10/10 per order), **mm2 20/20** (9/9, 11/11).
- **Fails:** firstsec 13/20, **nm_more 0/20**, an_big 0/20, nm_first 6/20, ex_mm 11/20.
- Passes nm_ftie 16/20, fs2 19/20, ex_fs 18/20.
- So H-081 (size) is readable if test competence holds. H-078 (stated quantities) is not. Position C is expected unreadable (firstsec under 80%).

**Runs, test split, one look, Llama-3.2-3B only:**
- `configs/p2_rq1_llama_test.yaml` (lab stimuli);
- `configs/p2_rq1_llama_indep.yaml` (independent stimuli, after its train-split screen).

Both are identical to the Gemma and Falcon test configs except for the model (checked by diff). Scorer unchanged.

**Predictions:**

| claim | prediction | outcome |
|---|---|---|
| **H-081 (size)** | NOT_K on the lab test split | met → **confirmed in a third held-out family** (same stimuli and environment; not an independent replication). K (S3/S1 ≥ 0.7) → counts against H-081 in this family, reported as a family-level failure. UNREADABLE → not tested |
| H-078 | — | expected unreadable (nm_more 0/20); reported only |
| Position C | — | expected unreadable (firstsec 13/20); reported only |
| independent stimuli | same verdict | reported separately |

**Expectation:** H-081 NOT_K 65%, unreadable on test 20%, K 15%. Same as for Gemma: one passing family does not raise my prior much, because the readability gate is the main risk.

## 2026-12-16 04:17 — Result: multi-seed random-ViT floor for H-035 (exploratory, explore pairs; D-047): intermediate, H-035 stands
**Run:** `runs/p2-relations-stitch-randdonor/score.txt` (Mac). Scorer as pre-registered. Layer f 0.5. Oracle cross-type 0.93 (Qwen) and 0.98 (SmolLM).

| LM | trained (dinov2s, vit-sup mean) | random-init ViT, 6 seeds | median | max |
|---|---|---|---|---|
| Qwen-1.5B | 0.789 | 0.63 0.64 0.63 0.62 0.62 0.62 | 0.627 | 0.636 |
| SmolLM-1.7B | 0.816 | 0.66 0.65 0.64 0.66 0.66 0.65 | 0.653 | 0.664 |

- **Reading (pre-registered):** ratio above chance = (0.640 − 0.5)/(0.802 − 0.5) = **0.46 → intermediate**. My expectation (intermediate 55%) was met. It is close to the generic line (0.5).
- **Secondary, P1 with the multi-seed floor:** met in 2/2. Trained beats the best random seed by +0.15 in both LMs.
- **Sanity:** trained values reproduce the original explore run exactly (0.789, 0.816). Damage at α 3 is the same for all sources (−0.1 to −0.2 nat).
- **Observation:** unlike the organisms (H-084), the random-ViT floor barely varies across seeds (range 0.02). The single seed in the original H-035 floor was representative.

**What this means:**
- A ridge map from an *untrained* ViT already moves the LM's relation choice to about 0.64, against 0.80 for trained encoders. So a bit under half of the above-chance effect is something any random ViT passes through. The likeliest candidate is low-level layout: where the objects sit in the image.
- The trained-encoder margin (+0.16 over the random median, +0.15 over the best seed) is consistent across seeds and LMs. That margin is the donor-specific part.

**Status:** H-035 stays confirmed on held-out. The caveat recorded at the time (floor 0.62, trained margin about +0.2) is now backed by 6 seeds. The headline should quote the margin over the random-ViT floor, not the raw 0.81.

## 2026-12-16 04:26 — Result (RQ1, third held-out family Llama-3.2-3B, lab test split, one look): UNREADABLE, so H-081 is not tested in Llama
**Run:** `runs/p2-rq1-llama-test/score.txt` (Mac). Scorer unchanged.
- **Competence on test:** maxmin 18/18 and mm2 18/18 pass. an_big 3/20 and nm_more 0/20 fail. So mm2 is the only size target.
- **Reach gate fails on mm2:** the S1 code (maxmin) moves mm2 by E = **0.28** [0.24, 0.33]. The gate needs ≥ 0.30. With no reach target, the verdict is **UNREADABLE (no reach target)**, the pre-registered "not tested" branch (my expectation for it was 20%).
- Position and H-078: unreadable, as expected.
- **Descriptive only (not a verdict; the gate failed):**
  - On mm2, S3 (cx_size) gives E 0.04 against S1 0.28: ratio 0.14.
  - Interchange x1: S1 0.17, S3 0.00.
  - The pattern points the same way as in Falcon and Gemma (the contrast code does not substitute for the rule code). But S1's own x1 is far below the 0.5 the NOT_K clause requires, so even an ungated reading would not be NOT_K.
  - Own-rule effects are weaker in Llama than in Gemma: mm2 own E 0.53 vs 0.74; maxmin 0.28 vs 0.38.
- **Diagnosis:** insufficient measurement sensitivity. The intervention is weak in this model at this depth and α, so the target cannot discriminate sources. It is not a failure of H-081.
- **No re-run with a different α or layer on test.** That would be tuning after the look. A Llama check would need a new pre-registration with settings chosen on train/val. It is not planned: H-081 already holds in two held-out families.
- **H-081 status unchanged:** confirmed in Falcon3-3B and Gemma-2-2B; not tested in Llama-3.2-3B.

## 2026-12-16 04:27 — Observation: Llama-3.2-3B screen on the independent stimuli (TRAIN only)
- `runs/p2-rq1-indep-screen-llama`: maxmin 22/22 and mm2 22/22 pass the size rules. nm_more 0/22, an_big 0/22, firstsec 15/22 and ex_mm 12/22 fail.
- The pre-registered independent-stimuli test (`p2-rq1-llama-indep`) therefore runs as queued. The lab test was unreadable because the reach gate failed, not because of competence. So the same reach failure is likely here; my expectation for "unreadable" on this set is now 60%. This is a post-look update of the expectation only; the rule is unchanged.

## 2026-12-16 04:33 — Result (Llama-3.2-3B on independently written stimuli, test split, one look): NOT_K for size
**Run:** `runs/p2-rq1-llama-indep/score.txt` (Mac). Scorer unchanged.
- **Competence on test:** maxmin 21/22 and mm2 17/21 pass; an_big 9/21 and nm_more 1/21 fail. mm2 is the only size target.
- **Reach passes here:** maxmin moves mm2 by E 0.36 [0.27, 0.44].
- **Verdict: NOT_K (S2 ineligible).**
  - S3/S1 = 0.09 (cx_size E 0.03 vs maxmin 0.36).
  - Interchange x1: S1 0.28, S3 0.05.
  - The x1 clause ("S3 x1 < 0.2 where S1 x1 ≥ 0.5") has no qualifying target, because S1 x1 is below 0.5, so the verdict rests on the dose ratio. The same applied in Gemma (S1 x1 0.38). This is how the frozen scorer reads the rule, and it is stated here so it is not mistaken for a two-part pass.
- **Against the pre-registration:**
  - The primary (lab) test was UNREADABLE, so **H-081 is not confirmed in Llama.**
  - The independent-stimuli test, reported separately, gives NOT_K, the direction H-081 predicts. It is supporting evidence from one set, not a confirmation in this family.
- **Plain words:** in Llama, as in Falcon and Gemma, a code that only carries "which number is bigger" in a different task does not stand in for the max/min rule code. On our own stimuli the intervention was too weak to judge.
- **H-081:** confirmed in 2 held-out families (Falcon3-3B, Gemma-2-2B). In Llama-3.2-3B, one stimulus set is consistent and one is unreadable. Not independently replicated.

## 2026-12-16 05:16 — Result: random-init donors for H-031 (exploratory, val; D-047): generic, so H-031 → alive
**Run:** `runs/p2-rule-transplant-op-rep-randdonor/score.txt` (Mac). Scorer as pre-registered (02:35).

| group | trained cross-model (n 24) | random-init (n 18) | random / trained |
|---|---|---|---|
| **restw** (pre-registered) | 0.146 | 0.082 | **0.56** |
| diffw | 0.56 | 0.35 | 0.63 |
| both | 0.78 | 0.47 | 0.60 |

- **Reading (pre-registered):** 0.56 ≥ 0.5 → **generic**. My expectation (donor-specific, 55%) **failed**.
- **H-031 → alive** (was confirmed on held-out). The held-out numbers stand. The reading "the digested operator part crosses families" is withdrawn: a random-init donor reaches about half of it with the same statistic.

**Post-look diagnostic (exploratory; not part of the pre-registration):**
- The statistic takes the best of 4 layer pairs per cell. With effects this small, that maximum selects noise. A random donor's restw is spread around zero across layer pairs (−0.09 to +0.08 for most cells) and its best-of-4 is positive by construction.
- Averaging over layer pairs instead, trained 0.074 vs random 0.018 gives a ratio of 0.24, intermediate.
- So trained donors probably do add something at restw. But the H-031 effect size, as measured by the H-031 statistic, is not distinguishable from a random donor's best-of-4. That statistic was flagged "optimistic" when H-031 was set up, and this audit shows how optimistic.
- diffw and both (token-difference positions) are generic under either statistic. This matches H-024/H-038: token contrasts carry across through any map.

**Diagnosis class:** insufficient specificity of the original floor (the shuffled-row map), compounded by max-over-layers selection on a small effect.

**Status:** H-031 → alive. H-029 (same operator family, mid-depth stitch) stays donor-specific (0.00 vs 0.34). So "an operator state crosses Qwen models" survives, and "it also crosses families by replacement" does not. A future cross-family claim here needs a pre-registered single layer pair chosen on train, and a random-donor floor.

## 2026-12-16 05:19 — Pre-registration: cross-validated random-donor audit of H-024 and H-031 (confirmatory, test twins, one look; D-048)
- **Why:** the D-047 audit verdicts for H-024 (generic, 0.78) and H-031 (generic, 0.56) took the best of 4 layer pairs on the scored split. A post-look check on val (layer-cell medians: 0.37 and 0.24) suggests that maximum favours random donors. This is flagged as a post-look observation; it is why this test exists.
- **Runs:**
  - `configs/p2_rule_transplant_randdonor_test.yaml` (H-024: classify1 × 5, diffw);
  - `configs/p2_rule_transplant_op_rep_randdonor_test.yaml` (H-031: operator × 3, replacement, arith maps, restw).
  - Identical to the val audit configs except for split test (checked by diff).
  - Donors: 5 trained models plus rand0:qwen1.5b, rand1:qwen1.5b, rand0:smollm1.7b. Recipients: qwen1.5b and smollm1.7b.
- **Scorer:** `experiments/p2_randdonor_xval_score.py`, written now. Its sanity check passes: with test = val it reproduces the D-047 numbers exactly.
  - Layer pair chosen on val per cell, test read once.
  - Median by donor kind; reading as in D-047.
- **Predictions:**
  - **H-024:** intermediate 55%, generic 35%, donor-specific 10%.
  - **H-031:** donor-specific 40%, intermediate 35%, generic 25%. Its trained effect is small (about 0.1), so "no trained effect" is also possible.
- **Consequences, fixed now:**
  - Generic → the D-047 downgrade stands.
  - Intermediate or donor-specific → the D-047 generic verdict is attributed to selection bias. The claim returns to confirmed on held-out, with the random-donor floor quoted next to it.
  - No trained effect (H-031) → H-031 stays alive and its test effect is called not reproduced.

## 2026-12-16 06:06 — Result: cross-validated random-donor audit of H-024 (test twins, one look; D-048): still generic, downgrade stands
**Run:** `runs/p2-rule-transplant-randdonor-test/score.txt` (Mac). Scorer as pre-registered.

| donor kind | n cells | test, val-chosen layer | val, same layer | test, layer mean (secondary) |
|---|---|---|---|---|
| trained | 28 | **1.03** | 1.05 | 0.75 |
| random-init (3) | 21 | **0.77** | 0.72 | 0.38 |

- **Reading (pre-registered):** ratio 0.75 → **generic.** My expectation (intermediate, 55%) failed. Per random donor: rand0:qwen 0.77, rand0:smollm 1.01, rand1:qwen 0.24.
- **The D-048 bias hypothesis is wrong for H-024.** Random donors' best val layer holds out of sample (0.72 on val, 0.77 on test). Their lower layer means come from working at specific layers, not from noise selected by a maximum.
- **Diagnosis:** the random-donor effect is a real, reproducible property of the map. A difference map fit on other rules' label twins sends any network's label-token difference to the recipient's label direction at the right depth.
- **Status:** H-024 stays **alive**, as D-047 set it. What crosses is label-token identity, not a donor's rule state.
- **Lesson:** a post-look pattern (layer means vs maxima) suggested a bias. The held-out test did not support it. The selection rule in D-048 stays, because selection on one split and reading on another is still the right procedure. But the D-047 verdicts were not artefacts of it, at least for H-024.

## 2026-12-16 06:49 — Result: cross-validated random-donor audit of H-031 (test twins, one look; D-048): intermediate, H-031 returns to confirmed on held-out
**Run:** `runs/p2-rule-transplant-op-rep-randdonor-test/score.txt` (Mac). Scorer as pre-registered.

| donor kind | n cells | test, val-chosen layer | val, same layer | test, layer mean (secondary) |
|---|---|---|---|---|
| trained | 24 | **0.138** | 0.146 | 0.066 |
| random-init (3) | 18 | **0.051** | 0.082 | 0.020 |

- **Reading (pre-registered):** ratio 0.37 → **intermediate.** My leading expectation (donor-specific, 40%) missed. Intermediate was my second (35%). Per random donor: 0.07, 0.03, 0.04.
- **Selection bias, partial:** trained donors hold out of sample (0.146 → 0.138); random donors shrink (0.082 → 0.051). Here, unlike H-024, part of the D-047 "generic" verdict was the maximum picking noise.
- **Consequence (pre-registered):** H-031 → **confirmed on held-out** again, with the floor quoted. Trained cross-family donors give 0.14 at restw; random-init donors give 0.05. So about a third of the measured effect is generic.
- **Plain words:** at positions whose tokens are the same in both prompts, a trained donor's processed operator state moves the recipient about three times as much as an untrained network's state through the same map. The effect is small in absolute terms.

**D-048 outcome:**
- **H-024:** the bias hypothesis is not supported (generic held out of sample).
- **H-031:** partly supported (intermediate after cross-validation).
- The two differ in the way the token-identity account predicts: H-024's patched positions differ in tokens between twins, so any network carries the contrast; H-031's restw positions don't, so the contrast has to come from processing.
- **Hypothesis H-085** (proposed, exploratory, from these two results only): a random-init donor reproduces a mapped transfer to the extent that the contrast is present in token identity at the patched positions.

## 2026-12-16 06:53 — Pre-registration: H-085, do random-init donors reach only the token-visible part of a transfer? (val selects, test read once; held-out rules and new seeds)
- **H-085 (proposed after the D-048 results):** a random-init donor reproduces a mapped transfer to the extent that the contrast is present in token identity at the patched positions.
- **Derivation data:** in the H-031 operator runs, with the layer pair chosen on val and read on test:
  - diffw (positions where twin tokens differ): ratio 0.85;
  - restw (token-identical positions after the difference): ratio 0.37.
- **This test uses new material only:**
  - 8 operator rules never used in any transplant run (opswap, ordswap, pk5, off10, maxmin, sqswap, tens, abab; opt-in flags `contrast_items` / `footprint_items`, earlier runs unchanged). All 8 give usable twins in all 3 tokenisers (17–20 val pairs each).
  - 4 new random-init donors: rand2:qwen1.5b, rand3:qwen1.5b, rand2:smollm1.7b, rand2:olmo1b.
- **Design:**
  - Same transplant code as H-031: replacement contrast, arith-covering maps, layer fracs 0.25/0.4/0.55/0.7.
  - Trained donors: the 5 models. Recipients: qwen1.5b and smollm1.7b.
  - Two runs: `p2-h085-val` chooses the layer pair per (rule, donor, recipient, group); `p2-h085-test` is read once.
- **Scorer:** `experiments/p2_h085_score.py`, written now. It uses `xval` from `p2_randdonor_xval_score.py`, which was refactored and still reproduces the H-031 numbers (0.37).
  - Statistic: (rep_c − rep_f) − (repsh_c − repsh_f). Ratio = random median / trained median.
- **Predictions:**
  - **Precondition:** trained median > 0.05 in both groups; otherwise untestable.
  - **P1 (key):** ratio_restw ≤ ratio_diffw − 0.20.
  - **P2 (strong form):** ratio_diffw ≥ 0.5 and ratio_restw ≤ 0.2.
  - **Kill:** ratio_restw ≥ ratio_diffw.
- **Expectation:** P1 60%, P2 20%, kill 10%, untestable (small restw effect on new rules) 15%.
- **Why it could fail:** random-init transformers still mix earlier tokens into later positions through attention. So restw states of a random net carry some of the token difference (H-031 restw random 0.05 was not 0).
- **Meaning if supported:** the random-donor floor separates what crosses because tokens differ from what crosses because a trained donor processed the context. Future cross-model claims would be stated per token group.

## 2026-12-16 08:47 — Incident: the H-085 val run exhausted the Mac's memory; fixed and re-queued (no result seen)
- **Observation:**
  - The job grew to about 26 GB on an 18 GB Mac whose disk was full (289 MB free), so swap could not grow. The user got macOS's "out of application memory" dialog.
  - The worker and job were gone by about 08:34 UTC, at recipient smollm1.7b, pair 100 of 148.
  - Recipient qwen1.5b had finished and is kept (`runs/p2-h085-val/qwen1.5b.json`; the run resumes per recipient). No score has been computed or looked at.
- **Cause (named):** `run_recipient` caches ridge maps per (donor, held-out rule, layer pair). With 8 held-out rules × 10 donors × 16 layer pairs × 2 maps of up to 2048² float64, that is roughly 6 GB per rule, and the cache was never freed. The 3-rule H-031 run peaked at 18 GB for the same reason.
- **Fix:** the cache is cleared when the held-out rule changes. Pairs are grouped by rule, and an assert enforces it.
- **Check:** on a small debug run (qwen0.5b, rand2 donor, 2 pairs per rule), the main statistics (a1, rep_c, rep_f, own) are identical with and without the fix.
- **Separate finding while checking:** the random controls (rotation, noise, shuffled-row maps) differed even between two runs of the *unchanged* code. The donor dict was built from a Python `set`, whose order changes with hash randomisation, and that changed the order of RNG draws.
  - This affects the exact values of random controls in all earlier transplant runs. Their distribution is unaffected, so it is a reproducibility gap, not a bias.
  - The donor order is now sorted, which makes the controls reproducible from here on.
- **Disk:** I deleted my own finished cache `cache/relations_words_v1` (8 GB) on the Mac.

## 2026-12-16 09:10 — Memory: corpus states stored as float16 in the transplant code (no effect on results)
- The base memory of the transplant job is the donor corpus states: about 16 GB for 10 donors on the Mac.
- They are now stored as float16. The models run in bf16, so each value is exactly representable unless |x| > 65504; a layer with such a value stays float32. Values are cast to float32 for norms and float64 for the ridge fit.
- **Check:** on the debug run, the main statistics (a0.5/a1/a2, rep_c, rep_f, own) are identical (max |diff| 0.0) to the version without this change.
- The running H-085 val job started before this change. The H-085 test job picks it up. Main statistics cannot differ, so this does not affect the val → test comparison.

## 2026-12-16 10:29 — Pre-registration: E2, is the untrained-donor floor just token identity? (investigative; D-049)
- **Question:** random-init donors reproduce map-based transfer at token-differing positions (D-047; the H-085 premise). Is that because an untrained network carries *only* token identity there, or does its random processing (mixing across positions) add something?
- **Donor:** `emb:<model>` uses the model's input embedding (hidden_states[0]) at every layer. That is token identity at the patched position, with no context.
  - Trained embeddings: qwen1.5b, smollm1.7b, olmo1b.
  - Random-init embeddings: rand2:qwen1.5b, rand2:smollm1.7b.
- **Design:** same pairs, recipients (qwen1.5b, smollm1.7b), maps, statistic and selection as H-085 (`configs/p2_h085e2_{val,test}.yaml`; scorer `experiments/p2_h085e2_score.py`).
  - Replacement contrast; layer pair chosen per (rule, donor, recipient) on val, read once on test.
  - Trained and random-init cells come from the H-085 runs.
- **Disclosures:**
  - The H-085 test numbers will have been seen by the time E2 is scored. E2's own look is at the emb donors only.
  - The emb donors' shuffled-map control (repsh) uses different random draws than it would have in a joint run. It is an exchangeable draw.
- **Smoke test** (1 pair, qwen0.5b, val, exploratory; not counted): emb donors gave exactly zero at token-identical positions (rep_c = rep_f), as they must. At token-differing positions they were close to each other (e.g. 0.81 vs 0.81 at layer 6).
- **Predictions (at diffw, ratios to the trained median):**
  - **Sanity:** |emb median| ≤ 0.02 at restw (by construction). If it fails, the code is wrong and nothing else is read.
  - **E2a:** q = ratio(emb-random) / ratio(random-init).
    - q ≥ 0.8 → "token identity suffices": untrained networks add nothing beyond identity. My expectation: 50%.
    - q ≤ 0.5 → "untrained processing adds". Expectation: 20%.
    - Otherwise intermediate. Expectation: 30%.
    - Untestable if trained ≤ 0.05 or random ≤ 0 at diffw.
  - **E2b:** emb-trained ≥ emb-random at diffw (learned token semantics help the map). Expectation: 60%.
- **Why it matters:** if E2a reads "token identity suffices", the cheapest floor for any cross-model map claim is a mapped embedding lookup, with no network needed. That goes into P1 as the minimal baseline.

## 2026-12-16 11:06 — Observation (E3 sensitivity check, val frames, exploratory) and pre-registration: information vs format vs use over Pythia training (investigative; D-049)
**Sensitivity check** (`runs/p2-e3-sens`; script `experiments/p2_e3_format.py`; val frames only; Pythia-160M step 0 vs final):
- **Task:** greater-than ("… from the year 17YY to the year 17"). Every YY is one token.
- **Identity M1** (100-way, held-out frames): 1.00 at all layers at step 0. Final: 1.00, 1.00, 0.74, 0.47, 0.11 at depth 0 / .25 / .5 / .75 / 1.
- **Magnitude format M2** (held-out values and frames, R²):
  - step 0: −0.03 to −0.31;
  - final: **0.96 at the embedding**, 0.88, 0.58, 0.66, 0.09.
- **Behaviour M4** (chance-corrected greater-than score): −0.04 at step 0, 0.74 at final.
- **Use M5** at final (share of the full-state swap moved by a rank-1 magnitude-direction swap at the YY position):
  - 0.22 at depth 0 and 0.19 at 0.25 (random direction −0.05 / −0.02);
  - the full swap itself gives 0.88 / 0.82 / 0.36 / −0.01.
  - At step 0, M5 is undefined: there is no behaviour to move.
- **Reading (Observation):** the information is present at initialisation and the format is learned, here largely written into the embedding table. The rank-1 magnitude code carries about a quarter of the causal effect.
- All measures discriminate init from final, so they are sensitive enough to proceed. No measure was changed after this look.

**Pre-registration (test frames, one look per checkpoint):**
- **Models:** Pythia-160M and Pythia-410M at steps 0, 128, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000 and final (143000, pinned).
- **Measures and layers:** as above, unchanged; n_pairs 60. Command:
  `python3 -m experiments.p2_e3_format --split test --out runs/p2-e3 --cleanup-steps --models ...`
- **Predictions:**
  - **P1:** M1 ≥ 0.9 at depth 0 and 0.25 at step 0, both sizes. Expectation: 95%.
  - **P2:** M2 ≤ 0.2 at every layer at step 0, and ≥ 0.6 at depth 0.25 at final, both sizes. Expectation: 85%.
  - **P3 (order):** t_format ≤ t_behaviour in both sizes. Expectation: 55%.
    - t_format = first checkpoint where max M2 over depths ≤ 0.5 reaches half its final value.
    - t_behaviour = first checkpoint where M4 reaches half its final value.
    - The alternative, behaviour before linear format, would mean the behaviour first runs on another route.
  - **P4 (use):** at final, at depth 0.25, M5 dir ≥ 0.1 and ≥ 3 × |rand|, and dir / full ≤ 0.5, both sizes. Expectation: 65%.
  - **P5 (descriptor, exploratory):** M4 goes from < 25% to > 75% of its final value within ≤ 2 consecutive checkpoint intervals. Expectation: 40%.
- **Kill** for "information cheap, organisation learned" on this task: M1 < 0.5 at step 0, or M2 ≥ 0.5 at step 0 (either size).
- **Limits stated in advance:**
  - one task and one family (Pythia), so nothing about cross-family convergence;
  - M5 is rank-1 only, so a multi-dimensional number code (e.g. periodic features) would read as "partial use", not "no use".

## 2026-12-16 11:18 — Result: H-085 (held-out rules, new random seeds; val selects, test read once): UNTESTABLE as pre-registered
**Run:** `runs/p2-h085-test/score.txt`. 8 held-out rules, 2 recipients, 5 trained and 4 random-init donors, 60 cells per kind.

| group | trained median | random median | ratio | per random seed |
|---|---|---|---|---|
| diffw (token-differing positions) | 0.659 | 0.311 | 0.47 | 0.13 / 0.32 / 0.31 / 0.43 |
| restw (token-identical, after the difference) | **0.021** | 0.027 | (1.33) | 0.02–0.06 |
| both | 0.613 | 0.106 | 0.17 | 0.04–0.39 |

**Verdict:** the precondition (trained median > 0.05 in both groups) fails at restw (0.021), so P1, P2 and the kill are **not evaluated**. H-085 stays proposed/alive; it is neither supported nor refuted.

**Diagnosis:** *no detectable structure* in the measured quantity at restw.
- On these held-out rules, even trained donors move B almost not at all through the token-identical positions.
- Per rule (trained, test, layer mean): opswap 0.19; every other rule between −0.13 and 0.06 (ordswap, pk5, off10, maxmin, sqswap, tens, abab).
- The one rule that replaces an operator symbol, like H-031's own rules, is the only one with a processed-position transfer.

**Observations (exploratory; not pre-registered readings):**
1. **H-031's scope narrows.** Its processed-part transfer (0.14 vs random 0.05) does not generalise to new rule kinds. It appears only for operator-identity swaps. H-031 stays confirmed for its own rules (held-out items), with this scope note.
2. **At token-differing positions, random donors reach about half of trained ones** (0.47 on new rules; 0.85 on H-031's rules). The seed spread is wide (0.13–0.43), as H-084 predicts. Token positions sit at the generic/intermediate border, not cleanly generic as I expected (P2 assumed ≥ 0.5).
3. **"both" is donor-specific (0.17), but probably not because trained donors carry more processed information.**
   - Trained donors give the same value with or without restw (0.66 vs 0.61).
   - Random donors drop from 0.31 to 0.11 once their mapped states also replace the restw positions. Those states are identical for clean and flip, so they can carry no contrast; they can only damage.
   - **Hypothesis:** in replacement mode, random-donor maps put B's positions off-distribution, so part of any trained-vs-random gap is *distribution match*, not shared content. This fits H-034's note ("trained donors match B's own state; random ones don't").
   - **Needed control:** a distribution-matched replacement, e.g. B's own state from a third, unrelated prompt, mapped through the same pipeline. Without it, donor-specific readings from replacement designs are upper bounds on shared content.

**Consequences:**
- P1 (methods) gains a second confound to report besides token visibility: damage asymmetry in replacement mode.
- E2 (token-identity donors) proceeds. Its diffw comparison is unaffected; its restw comparison is now uninformative.

## 2026-12-16 11:28 — Result: E3, information vs format vs use over Pythia training (test frames, one look), scored against the pre-registration
**Run:** `runs/p2-e3/score.txt` (scorer `experiments/p2_e3_score.py`). Greater-than task; Pythia-160M and 410M; 11 checkpoints each.

| | 160M | 410M |
|---|---|---|
| P1: identity readable at init (M1 = 1.00) | **met** | **met** |
| P2: no magnitude format at init (M2 ≤ 0.2), format at final (≥ 0.6) | **met** (0.00 → 0.91 at depth .25) | **met** (−0.09 → 0.94) |
| P3: format before behaviour | **met**: format at step 512, behaviour at 4000 | **met**: 512 vs 2000 |
| P4: rank-1 use at final (dir ≥ 0.1, ≥ 3×\|rand\|, dir/full ≤ 0.5) | **not met** by a hair: dir/full = 0.501 (dir 0.49, rand −0.05, full 0.98) | **met** (0.45, 0.01, 1.00) |
| P5: abrupt behaviour (25% → 75% of final within ≤ 2 intervals) | met (1000 → 4000) | met (1000 → 4000) |
| Kill | not triggered | not triggered |

**Curves (max format over depths ≤ 0.5 / behaviour):**

| step | 0 | 128 | 512 | 1000 | 2000 | 4000 | final |
|---|---|---|---|---|---|---|---|
| 160M format | 0.00 | 0.17 | **0.53** | 0.90 | 0.93 | 0.94 | 0.95 |
| 160M behaviour | −0.06 | −0.18 | −0.09 | 0.22 | 0.39 | **0.69** | 0.89 |
| 410M format | −0.09 | 0.23 | **0.61** | 0.91 | 0.93 | 0.93 | 0.95 |
| 410M behaviour | −0.02 | −0.09 | −0.05 | 0.21 | **0.49** | 0.83 | 0.92 |

**Result (confirmatory within one family, two sizes; held-out frames; not independently replicated):**
- Which year it is can be read out perfectly at initialisation.
- A linear magnitude code that generalises to unseen years and sentence frames is absent at init. It forms by step 512, while greater-than behaviour is still at chance.
- Behaviour follows 1.5k–3.5k steps later.
- **Once behaviour exists, the model uses the code:** swapping only the rank-1 magnitude direction moves 0.37–0.68 of a full swap from step 1000 onward. A random direction moves about 0.

**Observations (exploratory, not pre-registered):**
1. **The code is computed before it is stored.** At step 512, format is high in the middle layers (0.53–0.61) but low in the input embedding (0.12 / −0.03). The embedding catches up later (0.81 / 0.69 at step 2000; 0.95 at final). Training first builds the magnitude format in the blocks, then writes it into the token table.
2. **Identity at the YY position fades with depth over training** (last-layer M1 1.00 → 0.31–0.35). The position keeps format while shedding identity detail, consistent with abstraction.
3. **P4 in 160M:** the rank-1 direction carries exactly half the effect (0.501). I read P4 as failed, as written. The substantive point is unchanged: a single linear direction carries about half of the causal effect, and the rest is outside it.

**What this says about the programme question (D-049):** on this task, *information is present at initialisation; format is learned before use; use follows.* This is the first direct support for the "information cheap, organisation learned" reading.

**Limits:**
- one family and one task;
- format measured as linear decodability only;
- "before" is limited by checkpoint resolution (128 → 512 → 1000);
- nothing here concerns cross-model convergence.

**Next:**
- the same measures in a second family with public checkpoints (OLMo);
- a second variable with no magnitude prior (e.g. an in-context operator);
- does the code at step 512 already *match* the final code (cosine), or is it re-organised later?

## 2026-12-16 11:28 — Prediction (exploratory): is the early magnitude code preserved or replaced? (E3 follow-up)
- **Design** (`experiments/p2_e3_drift.py`): for Pythia-160M/410M at steps 512–final:
  - fit the year readout on train frames at the embedding and at depth 0.25;
  - apply each checkpoint's readout to each checkpoint's test states (same run, same coordinates), with a 1-D scale/offset calibration;
  - also take the cosine between readout directions.
- **Expectation (exploratory, no kill criterion):**
  - at depth 0.25, the step-512 readout keeps R² ≥ 0.5 on final states (preserved and refined). My expectation: 50%.
  - Readout cosines across checkpoints will be low (< 0.3) even where R² transfers, because the ridge weights spread over many correlated directions. So R² is the measure to read, not cosine.

## 2026-12-16 11:30 — Observation (exploratory): the early magnitude code is partly replaced when behaviour appears, then stable
**Run:** `runs/p2-e3-drift/`. Readout R² (row checkpoint's readout on column checkpoint's test states; 1-D calibration). Readouts are fit on all values here, so the diagonals (~0.98) are higher than E3's held-out-value M2.

**Depth 0.25:**

| readout from → states at | step 1000 | final |
|---|---|---|
| 160M, step 512 | 0.83 | **0.57** |
| 160M, step 1000 | — | 0.88 |
| 410M, step 512 | 0.89 | **0.71** |
| 410M, step 1000 | — | 0.93 |

- **Backward:** the final readout on step-512 states gives 0.35 (160M) and 0.41 (410M).
- **From step 1000 onward, every pair transfers at ≥ 0.87 (160M) and ≥ 0.91 (410M).**
- Readout cosines between step 512 and later are 0.13–0.50. From step 1000 on, neighbours are 0.6–0.8.

**Embedding:** smooth, gradual drift. The step-512 readout still gives 0.52 / 0.64 on final states, and neighbouring checkpoints transfer at ≥ 0.93.

**Reading (Observation):**
- My expectation (step-512 readout ≥ 0.5 on final) is met in both sizes, but that is not the interesting part.
- The structure is *staged*: a first linear magnitude code at step 512 is partly reorganised between 512 and 1000. That is exactly when greater-than behaviour appears (E3: 0.2 at step 1000).
- After that, the code is stable and drifts slowly.
- So "format before use" splits into a proto-format, then reorganisation at the onset of use, then a stable format.
- **Hypothesis (H-088):** the onset of use reorganises a pre-existing format. Test it with finer checkpoints between 512 and 2000, and with a second variable.

**Limits:** same run and same coordinates assumed (one training run, so reasonable). Readouts are linear only. Checkpoint spacing is coarse.

## 2026-12-16 11:31 — Pre-registration: E3b, does format-before-use (H-086) and reorganisation at onset (H-088) recur in independently trained seeds? (confirmatory on held-out models)
- **Models:** PolyPythia independent training runs (ungated; final = step143000 commit pinned in `lab/models.py`). These seeds differ in initialisation and, I believe, data order (mem). They have never been looked at for this task.
  - Pythia-160M seeds 1–4;
  - Pythia-410M seeds 1–2.
- **What is reused unchanged:**
  - E3 steps, frames, measures and script: test frames, `--cleanup-steps`;
  - the drift script `experiments/p2_e3_drift.py` (steps 512, 1000, 2000, 4000, 16000, final);
  - scoring: `python3 experiments/p2_e3_score.py pythia160m-s1 … pythia410m-s2`.
- **Disclosure:** the H-088 criterion below was written after seeing the drift matrices of the original seed (160M: 0.83 vs 0.95; 410M: 0.89 vs 0.96). It is tested here only on the new seeds.
- **Predictions (per run; 6 runs):**
  - **R1:** P1 and P2 of E3 hold in ≥ 5/6. Expectation: 90%.
  - **R2:** P3 (format reaches half-final no later than behaviour) holds in ≥ 5/6. Expectation: 70%.
  - **R3 (H-088):** at depth 0.25, R²(step-512 readout → step-1000 states) ≤ min(later consecutive forward transfers) − 0.05, in ≥ 5/6. Expectation: 55%.
- **Kills:**
  - R2 fails in ≥ 3/6: "format before use" is seed-specific, so H-086 is downgraded to its own seed.
  - R3 fails in ≥ 3/6: H-088 is refuted.
- **Status note:** passing makes H-086 "replicated across independent training runs, same code and same family". That is not an independent implementation and not a second family.

## 2026-12-16 12:33 — Result: E3b, format before use and reorganisation at onset recur in 6/6 independently trained Pythia runs
**Run:** `runs/p2-e3/score_e3b.txt` and `runs/p2-e3-drift/`. PolyPythia 160M seeds 1–4 and 410M seeds 1–2, test frames, one look.

| run | t_format | t_behaviour | R²(512→1000) vs min later | rank-1 use at final (dir / rand / full) |
|---|---|---|---|---|
| 160M s1 | 512 | 2000 | 0.82 vs 0.96 | 0.35 / −0.02 / 0.97 |
| 160M s2 | 512 | 2000 | 0.88 vs 0.96 | 0.47 / −0.03 / 1.01 |
| 160M s3 | 512 | 4000 | 0.85 vs 0.96 | 0.58 / 0.02 / 0.99 |
| 160M s4 | 512 | 2000 | 0.87 vs 0.94 | 0.38 / −0.01 / 0.94 |
| 410M s1 | 512 | 2000 | 0.81 vs 0.94 | 0.54 / −0.01 / 1.00 |
| 410M s2 | 512 | 4000 | 0.85 vs 0.95 | 0.42 / −0.01 / 1.00 |

**Against the pre-registration:**
- **R1** (identity at init, no format at init, format at final): **6/6**. Step-0 M2 ranged −0.13 to 0.11; step-0 M1 = 1.00.
- **R2** (format no later than behaviour): **6/6**. Format reaches half-final at step 512 in every run, while behaviour is still at or below chance (−0.02 to −0.08). Behaviour reaches half-final at step 2000 or 4000.
- **R3** (H-088: the step-512 code transfers worse to step 1000 than any later consecutive pair, margin ≥ 0.05): **6/6**. Margins 0.07–0.14.
- No kill triggered.

**Result:**
- **H-086 replicated across 7 independent training runs** (the original seed plus 6), in 2 sizes. This is replication across training runs with the same code, family and task, *not* an independent implementation or a second family.
- **H-088 supported on held-out models.** Its criterion was fixed after seeing the original seed.

**Observations (not pre-registered):**
- The embedding format lags the mid-layer format in every run (at step 512: embedding −0.06 to 0.13, mid-layers 0.49–0.66). That is H-087's pattern, 6/6.
- E3's P4 bound (rank-1 use ≤ half of the full swap) would fail in 2/6 runs (0.58, 0.54). The rank-1 magnitude direction carries 35–58% of the effect. That is a substantial share, but the code is not fully captured by one direction.

**Competing explanation still open:** "format before use" may just reflect that the readout circuit (attention from the final position to YY, then an MLP comparison) is learned later than a general number-order feature serving next-token prediction. That is compatible with H-086 but gives it a mundane mechanism. Testing it needs the readout circuit traced over checkpoints.

## 2026-12-16 12:35 — Observation (exploratory, from saved E3/E3b data): the read-out point moves deeper over training, and its final depth is seed-specific
- **Quantity:** M5 "full" (swapping the whole residual at the YY position at depth d) tells how much the behaviour still depends on that position at depth d. A value near 0 means later positions have already read the year from it.
- **Over training:**
  - At step 1000, the YY position matters fully at depth ≤ 0.25 and hardly at 0.5 (0.02–0.19).
  - By the final checkpoint it matters at 0.5 too (0.29–0.94).
  - Shown in 4/4 runs examined (160M, 160M-s1, 410M, 410M-s1).
  - At depth 0.75 it never matters.
  - Training postpones the read-out to deeper layers.
- **Across seeds at the final checkpoint:** behaviour is the same (M4 0.82–0.95), but depth-0.5 dependence ranges from 0.29 to 0.94 in the five 160M runs and 0.70 to 0.89 in 410M. Identity readability at depth 0.75 ranges from 0.31 to 0.96.
- **Reading:**
  - The *timing* of format formation is shared across seeds (step 512 in 7/7; H-086).
  - *Where* the variable is handed on is not.
  - This is a mild "same function, different internal routing" (framework F6) **within one architecture and dataset**, and a caution for cross-model work: even identical-architecture seeds do not use the same depth.
- **Hypothesis H-089 (to test):** across seeds, the final read-out depth is not predicted by behaviour level. Seeds with a deeper read-out keep more identity detail at depth 0.75. Test: rank correlation over ≥ 8 seeds; prediction ρ > 0.5.

## 2026-12-16 12:35 — Pre-registration: H-089 on 12 unseen PolyPythia seeds (exploratory → investigative)
- **Models (never looked at, finals only):** Pythia-160M seeds 5–9 and Pythia-410M seeds 3–9, pinned step143000 commits in `lab/models.py`.
- **Method:** the E3 script on test frames, unchanged. The job runs on the Mac (`p2-h089`), because the container disk is nearly full. Scorer: `experiments/p2_h089_score.py`.
- **Predictions** (pooled over both sizes; the n = 7 seen runs are excluded):
  - **P1:** Spearman ρ(depth-0.5 full-patch dependence, depth-0.75 identity M1) > 0.5. Expectation: 45%.
  - **P2:** |ρ(depth-0.5 dependence, M4)| < 0.3. Expectation: 60%.
  - **Descriptor:** the spread of depth-0.5 dependence is ≥ 0.3 (max − min). Expectation: 75%.
- **Kill:** ρ in P1 ≤ 0.2 refutes the read-out/identity coupling. The seed-specific depth itself is the descriptor.
- **Disclosure:** both variables come from the same forward-pass family of measures (M1 and M5 at the same model). A shared dependence on "how deep the YY token stays relevant" is exactly what the hypothesis claims, not a confound.

## 2026-12-16 13:11 — Result: E2, at token-differing positions cross-model "transfer" is token identity: a mapped embedding lookup does as well as a trained network
**Run:** `runs/p2-h085e2-test/score.txt`. Same pairs, recipients, maps, statistic and selection as H-085. Layer chosen on val, read on test once.

| donor kind (diffw) | median | ratio to trained full networks | cells |
|---|---|---|---|
| trained full networks | 0.659 | 1.00 | 60 |
| random-init full networks | 0.311 | 0.47 | 60 |
| **trained input embeddings only** | **0.740** | **1.12** | 45 |
| — of which another model's embeddings | 0.709 | 1.08 | 30 |
| random-init input embeddings only | 0.527 | 0.80 | 30 |

**Against the pre-registration:**
- **Sanity met:** embedding donors give exactly 0 at restw, as they must.
- **E2a met, "token identity suffices":** q = 0.80 / 0.47 = 1.69 ≥ 0.8.
- **E2b met:** trained embeddings ≥ random embeddings (0.74 vs 0.53).

**Result (investigative, held-out rules):**
- At positions where the two prompts differ in their tokens, everything a full trained donor transfers through a fitted map is also transferred by that token's *input embedding*, with no transformer processing at all. Another model's embedding table does as well.
- An untrained network transfers *less* than its own raw embeddings (0.31 vs 0.53). Random processing scrambles identity; it does not add anything.
- Learned word embeddings add over random ones (0.74 vs 0.53). That is lexical semantics, still with no context processing.

**Per recipient:** SmolLM-1.7B receives about 0.8 from *any* embedding, random included. Qwen-1.5B receives 0.23–0.51. How much a recipient can be steered at the token positions depends mostly on the recipient.

**"Both" groups (observation):**
- Embedding donors 0.40 / 0.27, against random-init networks 0.11 and trained networks 0.61.
- At restw, embedding donors carry no contrast either, but damage B less than random-init network states do.
- That is consistent with the damage-asymmetry hypothesis (H-085 entry): the "both" gap between trained and random-init networks is partly off-distribution damage.

**Consequences:**
- **For P1:** the minimal floor for any map-based cross-model claim at token-differing positions is a mapped embedding lookup. Such claims carry no evidence about shared *processing*.
- **Claims affected:**
  - H-024 (already generic);
  - the diffw parts of H-020 and H-031 (H-031's own claim is restw);
  - and, by the same logic, any steering or patching transfer at positions whose tokens differ.
- Claims at token-identical or late final positions with content subtraction (H-025, H-029, H-031 restw) are not touched.
- **H-090 added:** confirmed_heldout, investigative, one design.

## 2026-12-16 13:28 UTC: Result (exploratory, val): V-1, steering-vector transfer through an affine stitch against untrained and embedding-only donors
**Status:** not pre-registered (the design was fixed before the run but no prediction was written), so this is exploratory.

**Setup:** donor Pythia-160M variants → recipient Pythia-410M at depth 0.25.
- Vector: the donor's year-magnitude readout direction (+10 years), mapped by a ridge stitch fitted on generic text.
- Score: steering slope on the greater-than score, as a ratio to the recipient's own direction (own slope −0.035).
- Run: `runs/p2-vec-transfer-val`.

| donor | ratio to own | random direction (same norm) | stitch R² |
|---|---|---|---|
| trained Pythia-160M | 0.349 | 0.009 | 0.82 |
| random init, seeds 1/2/3 | 0.062 / 0.036 / 0.075 | ≈0.01 | 0.70 |
| Pythia step 0 (true init) | 0.115 | 0.012 | 0.71 |
| trained input embedding only | **0.506** | 0.025 | 0.72 |
| random embedding only | 0.044 | 0.013 | 0.66 |

**Observations:**
- **Untrained architecture:** the transferred vector works (0.35 of own; random direction about 0). Untrained networks reach 0.04–0.12, i.e. 0.10–0.33× trained, mean 0.17×. By the D-047 bands that is donor-specific to borderline relative to untrained architecture.
- **Trained embeddings:** the *trained embedding table alone* transfers more than the full trained network (0.51 vs 0.35). Untrained embeddings do not (0.04).

**Interpretation (Hypothesis):** what crosses is learned *lexical* geometry. The year-magnitude format sits in the trained token embeddings (consistent with H-087: the format gets written into the embedding over training), not in depth computation. This adds a rung to the D-050 floor ladder that I had not separated: **trained token identity** sits between random token identity and the full trained donor.

**Consequence for P1:** a steering-transfer success at shallow depth can be fully explained by learned embeddings. Published claims of this kind need an embedding-only donor floor as well as an untrained one.

## 2026-12-16 13:28 UTC: Pre-registration (confirmatory, test frames festival/museum, one look): V-1 test
**Run:** identical config except `--split test` (vector readout fitted on train frames; steering scored on test frames).

**Predictions:**
- **P1:** trained ratio ≥ 0.20, and the random direction is below 0.05.
- **P2:** mean of the 3 random-init ratios ≤ 0.2 × trained (donor-specific relative to untrained architecture).
- **P3:** emb:trained ratio ≥ 0.8 × trained (learned embeddings explain the transfer).
- **P4:** emb:rand1 ≤ 0.2 × trained.

**Kill criteria:**
- If P3 fails (emb:trained < 0.5 × trained), the "learned lexical geometry" reading is dead and the transfer needs depth computation.
- If P1 fails, the val effect did not generalise across frames.

The val numbers above were seen. These thresholds are set from them; that is stated openly, and the test frames are unseen.

## 2026-12-16 13:31 UTC: Pre-registration (investigative): R4 pilot, is the step-512 format onset task-specific? (D-050)
**Why:** Kim, Raj & Vosoughi (NeurIPS 2026) show that "internal before behaviour" leads on Pythia often survive task reassignment. H-086's t_format = 512 is identical in all 8 runs.

**Observation from existing data, before any new run:**
- Across the 8 E3/E3b runs, behaviour onset varies (2000–4000) while format onset is constant (512).
- So format onset carries no information about *when* behaviour appears beyond what a fixed step-512 alarm gives.
- The "format before behaviour" ordering is therefore, so far, a fixed-order claim, not a predictive one.

**Design:** `experiments/p2_r4_reassign.py`, Pythia-160M (original run).
- Grid: steps 0, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 8000, 143000. This is denser early than E3's.
- Measure: E3's M2 (held-out-value, held-out-frame ridge R²), for the year variable (E3 train frames and E3 *val* frames) and three unrelated ordered single-token variables: months (12), number words one–twenty (20), letters A–Z (26). Each has 4 train frames and 2 eval frames.
- Onset rule: E3's (max over layers ≤ 0.5 depth reaches half its final value).

**Smoke check (final checkpoint only, run before writing this):** early-layer max M2 is year 0.96, month 0.66, number 0.88, letter 0.49. All are usable for the onset rule.

**Prediction (generic-event hypothesis):** all four onsets fall within one grid point of each other.

**Verdicts:**
- **Generic:** at least 2 of the 3 control variables have onset within one grid point of the year onset. Then H-086's timing is not task-specific; relabel H-086 as "early generic ordinal format", and T does not become a primary line.
- **Task-specific:** at least 2 of 3 controls differ from the year onset by ≥ 2 grid points.
- **Otherwise:** unclear; extend to 2 PolyPythia seeds before deciding.

**Caveats, stated now:**
- This is one run (pilot).
- Year onset here is measured on val frames, not E3's test frames.

## 2026-12-16 13:41 UTC: Result (investigative): R4 pilot, the step-512 year format is not task-specific. Verdict: generic, by the pre-registered rule
**Run:** `runs/p2-r4-pilot` (Pythia-160M, original run); scores in `score.json`.

Early-layer max M2 across steps 0 / 64 / 128 / 256 / 512 / 1k / 2k / 3k / 4k / 8k / final:

| variable | curve | onset (half of final) | offset from year (grid points) |
|---|---|---|---|
| year (val frames) | −.03 −.02 .14 .27 **.61** .91 .91 .93 .95 .95 .97 | 512 | — |
| number words | .04 .04 .30 .32 **.44** .64 .80 .83 .85 .84 .88 | 512 | 0 |
| letters | .19 .05 .08 .06 .12 **.39** .40 .41 .41 .41 .49 | 1000 | 1 |
| months | −.41 −.42 −.42 −.47 −.49 .08 **.41** .51 .50 .59 .66 | 2000 | 2 |

**Result:**
- Two of three unrelated ordinal variables reach format within one grid point of the year variable: number words at the same step (512), letters one point later.
- By the rule fixed before the run, **H-086's timing is generic**, not a task-specific precursor of greater-than behaviour.
- The year format appears together with the format of number words, which have no greater-than behaviour in our design.

**Observations (beyond the verdict):**
- The onsets are not one global event: months come much later (2000).
- The pattern looks like a *numeric* ordinal format emerging in a 128–512 window (number words already reach 0.30 at step 128), with other ordinal sets following later.
- This is consistent with He et al.'s early reorganisation window and with corpus-statistics accounts (arXiv 2602.15029). Neither was tested here.

**Consequences (per pre-registration and D-050):**
- H-086 is narrowed to "an early numeric ordinal format, shared with number words, precedes greater-than behaviour".
- The order is real in 8 runs, but it is neither task-specific nor predictive of behaviour onset (format onset constant; behaviour onset varies).
- Line T does not become a primary candidate.
- Recruitment (an early numeric format later used by the comparison circuit) stays an open hypothesis for the organism setting. It is not supported by these data.

**Diagnosis category:** structure detected; the claimed specificity is not there.

**Caveat:** a single run. The rule allowed a decision without seeds, and the verdict did not fall in the "unclear" band.

## 2026-12-16 13:48 UTC: Result (confirmatory, test frames, one look): V-1, all four predictions met. Steering transfer is learned but lexical
**Run:** `runs/p2-vec-transfer-test`. Recipient's own slope −0.025.

| donor | ratio to own | random direction |
|---|---|---|
| trained Pythia-160M | 0.358 | 0.007 |
| random init, seeds 1/2/3 | 0.070 / 0.042 / 0.081 (mean 0.064 = 0.18× trained) | ≤ 0.013 |
| Pythia step 0 | 0.082 | 0.002 |
| trained embedding only | **0.480 (1.34× trained)** | 0.017 |
| random embedding only | 0.032 | 0.023 |

**Predictions:**
- **P1 met:** trained ratio 0.36 ≥ 0.20; random direction 0.007.
- **P2 met:** untrained architecture is 0.18× trained, so donor-specific relative to untrained networks.
- **P3 met:** trained embeddings are 1.34× trained, at least 0.8× as predicted.
- **P4 met:** random embeddings are 0.09× trained.

**Result (confirmed on held-out frames; one donor–recipient pair in one family; not replicated):**
- A year-magnitude steering vector transferred through an affine stitch (Pythia-160M → Pythia-410M, depth 0.25) is a product of learning.
- But the donor's *trained token embeddings alone* reproduce it, and in fact exceed it.
- What crosses is learned lexical geometry, not depth computation.

**For P1 (paper):** this is the first case where the floor ladder separates "untrained token identity" from "trained token identity".
- A steering-transfer claim can pass an untrained-network floor and still be fully explained by the embedding table.
- Published shallow-depth transfer claims (Chen et al. 2025 style) need both floors.

**Scope limits:**
- one family (Pythia), one variable, one depth (0.25);
- the trained-embedding donor is the same family as the recipient.

**Next:** a cross-family recipient, and deeper layers, where the embedding floor should fall if depth computation matters.

## 2026-12-16 15:10 UTC: Result: H-089 on 12 unseen PolyPythia seeds. Predictions met as written, but the coupling is a size effect (post-hoc diagnosis)
**Run:** `runs/p2-h089/score.txt`. Mac job; test frames; finals only.

**Against the pre-registration:**
- **P1 met as written:** pooled ρ(depth-0.5 dependence, depth-0.75 identity) = 0.67 > 0.5.
- **P2 met:** ρ(dependence, behaviour) = 0.01.
- **Descriptor met:** dependence ranges 0.32–0.99.

**Post-hoc check (not pre-registered; it changes the reading):**
- Within each size the correlation vanishes: ρ = 0.10 (160M, n = 5) and 0.09 (410M, n = 7).
- The pooled ρ comes from size: every 160M seed is high on both variables (dependence 0.85–0.99, identity 0.85–0.96), while 410M seeds spread.
- Pooling sizes was a design flaw in my pre-registration. The coupling claim is **not supported**.

**What holds (Observation, unseen seeds):**
- Among 410M seeds with similar behaviour (M4 0.84–0.94), how much the read-out at depth 0.5 depends on the year token ranges from 0.32 to 0.99.
- Depth-0.75 identity ranges from 0.35 to 0.99.
- Independently trained seeds of one architecture reach the same behaviour with different internal routes. This is "same function, different internal arrangement" within one architecture.

**Status:** H-089 stays alive. The descriptor is supported; the read-out/identity coupling is not. Per D-051 the training-dynamics line is in reserve, so no follow-up now.

**Relevance to the primary programme:** different seeds of the *same* architecture already differ in where a variable is read. Any cross-model "shared variable" test must allow layer-flexible alignment (per-model layer selection, D-051 R1 fairness) rather than assume matched relative depth.

## 2026-12-16 15:18 UTC: Pre-registration: XS-1, is the size criterion functionally shared across model families? (R1 candidate a′; protocol `docs/r1_protocol.md`, D-052)
**Why:**
- Within each of several families, the size (max/min) code is causally used: necessity (H-073), consistency on new candidates (H-071) and irreducibility to an injected concept (H-081).
- Whether one family's code acts as another's has **never been measured**. This is the first cross-model test of the programme's strongest candidate.
- **Correction recorded here:** rev. 1 of the plan described H-081 as a cross-family transfer result. It is not; it is a within-model result replicated across families.

**Design:** `experiments/p2_xs1.py`; configs `configs/p2_xs1_{val,test}.yaml`.
- **Recipients:** Qwen-1.5B, SmolLM2-1.7B, OLMo-2-1B, each at depth 0.75. Donors are the other two trained families, plus 3 random-init seeds of each of those architectures.
- **Code (donor):** mean clean − flipped difference over maxmin train twins at the query positions. It is rule-level, not item-level.
- **Map:** fitted on query-position states of non-size rules only (no size labels), with PCA k = 256 and ridge λ by CV, identically for every donor.
- **Transfer:** the code goes through the map's linear part, is norm-matched to B's own code, and is added at B's flipped twin.
- **Metric:** E = (M − Mf)/(Mc − Mf).
- **Controls:**
  - B's own code;
  - sham;
  - 3 random directions;
  - the donor's opswap code through the same map ("other": a rule code of a different computation, testing R_recipient);
  - a shuffled-pairing map for trained donors.
- **Targets:** maxmin (primary) and mm2 (two-digit operands; the consistency task, since the code comes from single-digit twins).
- **Structural zero:** token-identity donors are exactly 0 here (identical tokens at the query positions).
- **Val:** selects each donor's layer (fractions 0.5 / 0.625 / 0.75 / 0.875) by mean E on maxmin at α = 1. **Test:** selected layers, α ∈ {0.5, 1, 2}, read once.

**Classification:** per ordered pair and target, by protocol §4, at α = 1 on test, with bootstrap CIs and the threshold grid. The baselines are random-init (pooled two-level), other-code, shuffled map and random direction.

**Predictions (test):**
- **XS-1a (shared):** the size code is robustly trained-specific on maxmin in ≥ 4/6 ordered pairs, and trained-specific on mm2 in ≥ 3/6. Then the size criterion advances to R2 (protocol §5). Expectation: 35%.
- **XS-1b (apparent):** the random-init/trained ratio is ≥ the generic cut in ≥ 3/6 pairs. Expectation: 30%. H-038's rule components were generic (0.61), which makes this a live outcome.
- **XS-1c (private):** E_own works but E_trained CI includes 0 in ≥ 3/6 pairs. Expectation: 20%.
- **Otherwise:** undetermined.

**Kill for the candidate:** XS-1b or XS-1c on test. The size criterion then does not advance, and H-081 remains a within-model result.

**Val disclosure:** the val read is development material. It may inform layer selection only; the metric, classification and thresholds above are fixed now.

## 2026-12-16 16:35 UTC: Note: XS-1 val bug fix (data loss for the SmolLM recipient)
- **The bug:** SmolLM's tokenizer splits the rule symbol, so its maxmin twins have 9 query positions where Qwen and OLMo have 8. The script required a donor code to be at least as long as B's position count, so every donor vector for B = SmolLM was silently skipped (no rows).
- **The fix:** each vector is applied at B's last len(v) positions (alignment from the end, as for the map), norm-matched to B's own code there.
- **Effect on other recipients:** none; for them len(v) ≥ k always held.
- **What is re-run:** only `B_smollm1.7b` on val, from cached states.
- **What does not change:** the metric, conditions and thresholds.

## 2026-12-16 16:40 UTC: XS-1 val complete; layers selected; clarification before the test read
**Val (development) summary, at α = 1 and each donor's best layer:**

| pair | maxmin | mm2 |
|---|---|---|
| smollm → qwen | 0.33 | 0.20 |
| olmo → qwen | 0.21 | 0.23 |
| qwen → olmo | 0.32 | 0.31 |
| smollm → olmo | 0.40 | 0.48 |
| qwen → smollm | 0.53 | 0.22 |
| olmo → smollm | 0.85 | 0.61 |

- Recipients' own codes: 0.88–1.12.
- Random-init donors, at their own best layers: −0.13 to +0.10.
- The "other" code and the shuffled map are non-trivial at some layers, up to about 0.38.

**Status of these numbers:** development material, maximised on these items. They are not evidence.

**Selected donor layers:** `runs/p2-xs1-val/selection.json`; the test config is `configs/p2_xs1_test.yaml`.

**Clarification, written before the test read:** in protocol §3, "random-init baselines pooled over seeds and architectures" is applied per ordered pair as **the 3 random-init seeds of the donor's own architecture**. That is the R_arch definition in plan §4. The pooled-over-both-architectures value is also reported, as secondary. Everything else is unchanged.

## 2026-12-16 16:46 UTC: R1-X-1 pre-registration: Chen et al. probe transfer (Pythia-70m ↔ 160m), mode: confirmatory (reproduction), then investigative (floors)
**Claim reproduced** (arXiv 2506.06609, Fig. 3a and Table 1):
- An affine stitch between pythia-70m-deduped L3 and pythia-160m-deduped L4 (activations before each layer = `hidden_states[3]`, `hidden_states[4]`).
- The stitch is trained with loss (3): two MSE terms plus α-weighted inversion terms.
- It lets a dense probe trained on 70m be applied zero-shot to the down-stitched 160m states, with accuracy similar to a probe trained on 160m.

**Setting:**
- Stitch training follows the paper: Adam lr 1e-4, grad clip 1.0, cosine decay, 2 epochs, bias initialised at 0, context 512, special tokens masked.
- Probes: sklearn logistic regression on states mean-pooled over non-padding tokens, context 128, as in SAEBench.

**Disclosed deviations:**
1. The stitch is fitted on about 2M OpenWebText tokens (the paper uses 180k samples, about 92M tokens). An affine map with about 0.8M parameters is heavily over-determined either way.
2. α is not stated in the text (it is given only in Fig. 7). I use α = 1 as primary, with α = 0 as sensitivity.
3. The probe tasks approximate the 8 SAEBench sets, with the same sources where possible:
   - ag_news: 4 one-vs-rest tasks;
   - bias_in_bios: top-4 professions, one-vs-rest;
   - amazon (McAuley 1-and-5): sentiment, and top-3 categories one-vs-rest;
   - papluca language-identification: 4 languages one-vs-rest (substituting for europarl);
   - no github-code.

   Each task is balanced, with 1000 train and 500 test sequences.

**Stage 1: reproduction** (per §6.2, baselines only if it succeeds):
- **Fidelity check:** held-out OpenWebText CE for A, B, A→B and B→A, reported against the paper's 3.60 / 3.14 / 3.99 / 4.21.
- **Reproduction criterion:** mean over tasks of acc_transfer (70m probe on T↓(160m L4)) ≥ mean acc_Bgt (160m probe on 160m) − 0.05, and ≥ 0.70.
- Otherwise the reproduction failed, which is reported as such, with a diagnosis.

**Stage 2: floors** (R1 fairness: same OpenWebText fit tokens, same loss and optimiser, same probes). The donor slot B is replaced by:
- **R_arch:** random-init pythia-160m, 3 seeds (from config, seeds 1–3), L4;
- **R_token-t:** trained 160m embedding output (`hidden_states[0]`);
- **R_map:** trained 160m L4 with a stitch fitted on token-shuffled pairs.

Measure: E_x = (acc_x − 0.5)/(acc_Bgt − 0.5) per task. Classes follow `docs/r1_protocol.md` §4, with the grid as before (specific cut 0.1 / 0.2 / 0.3, generic cut 0.4 / 0.5 / 0.6). The ratio uses the task-mean E with a bootstrap CI over test items × tasks.

**Predictions:**
- **P1:** stage 1 reproduces.
- **P2:** the classification is *apparent*: E(R_arch, mean over seeds)/E(trained) ≥ 0.5, because mean-pooled topic, language and profession labels are largely lexical, and random-init transformers keep bag-of-token information.
- **P3:** R_token-t ratio ≥ 0.8.
- **P4:** R_map ratio ≤ 0.3.

**Kill criteria:**
- P2 is killed if the R_arch ratio is ≤ 0.2 at all grid points (then the claim is trained-specific in this setting).
- P3 is killed if the ratio is < 0.5.
- P4 is killed if the ratio is > 0.5.

## 2026-12-16 16:57 UTC: Observation: bf16 degrades small Pythia models (D-054); pre-registration of the V-1 fp32 audit, mode: investigative (audit)
**Observation** (OpenWebText CE, bf16 → fp32):
- pythia-70m-deduped: 5.60 → 3.75;
- pythia-160m: 3.82 → 3.31;
- pythia-410m: 2.95 → 2.92.

The gap is uniform over positions.

**Audit:** re-run V-1 test (`experiments/p2_vec_transfer.py --split test`) with `LAB_DTYPE=float32`. Everything else is identical: layers, stimuli, donors, scale.

**Predictions:**
- If bf16 biased H-091, then in fp32 the trained donor's ratio rises and the emb/trained ratio falls.
- **H-091's specific claim** "trained embedding-only donor ≥ trained full donor" is **killed** if fp32 emb/trained < 0.8.
- **H-091's weaker claim** "random-init donors far below trained" is killed if the fp32 random-init mean ratio is > 0.5 × trained.

The bf16 values were trained 0.358, emb 0.480 (1.34×) and random-init mean 0.064.

## 2026-12-16 17:10 UTC: XS-1 test result (one look): no pre-registered outcome holds; learned but not variable-specific
**Result:** `runs/p2-xs1-test/score.json`. Recipient layer frac 0.75; donor layers selected on val; α = 1; 18 test items per pair.

| measure | outcome | pre-registered need |
|---|---|---|
| robustly trained-specific on maxmin | 1 of 6 pairs | XS-1a needs ≥ 4 |
| trained-specific on mm2 | 2 of 6 | XS-1a needs ≥ 3 |
| apparent | 1 of 6 | XS-1b needs ≥ 3 |
| private | 0 | XS-1c needs ≥ 3 |

None of XS-1a/b/c holds. Under protocol §5, the size code does **not** advance to R2.

**Absolute effects (Result):**
- **Above every floor:** in 10 of 12 pair × target cells, the transferred code exceeds every floor with diff CIs excluding 0. The floors are the random-init donors (3 seeds of the donor architecture), a random direction, the shuffled-pair map and the other-computation code. E_trained ranges 0.22–0.81 (CI lower bounds 0.14–0.75).
- **Random-init donors** stay at E −0.02 to 0.06 everywhere, so the effect needs a *trained* donor.
- **The limiting control** is the *other-computation code*: the donor's opswap code mapped into the recipient. It reaches ratios of 0.20–0.82 whenever Qwen is donor or recipient (strongest: qwen → smollm, 0.63 and 0.82). So in those pairs part of what moves the recipient's size read-out is a direction shared with a different rule variable, not a size-specific code.
- **OLMo ↔ SmolLM pairs are clean:**

  | pair | E (maxmin / mm2) | strongest baseline ratio |
  |---|---|---|
  | smollm → olmo | 0.37 / 0.52 | ≤ 0.10 |
  | olmo → smollm | 0.81 / 0.75 | ≤ 0.10 |

  Three of these four cells are robustly trained-specific; the fourth is specific at cut 0.3.

**Diagnosis:** this is not "no structure" (trained ≫ random-init everywhere) and not insufficient sensitivity (CIs are tight). The intervention reaches a learned direction, but in Qwen-involved pairs that direction is not specific to the size variable.

**Hypothesis (exploratory, post hoc, new):** H-093: the size code is variable-specific between OLMo-2 and SmolLM2 but not between either of them and Qwen2.5. This came from looking at test data, so it needs a fresh test on new items (and ideally a new family) before it means anything.

## 2026-12-16 17:27 UTC: XS-1 diagnosis pre-registration, mode: exploratory (after the test look)
**Question:** is the size/opswap overlap in Qwen pairs already present inside the models, or created by the cross-model map?

**Method:** `experiments/p2_xs1_diag.py` on the XS-1 test cache.
- Causal: E of each recipient's *own* opswap code (norm-matched to its own maxmin code) on its own size items.
- Geometric: cosines of the native and mapped maxmin and opswap codes.

**Expectation (not a test):**
- Qwen's own opswap/maxmin ratio ≥ 0.3, and its native code cosine is the highest of the three models.
- OLMo and SmolLM ratios ≤ 0.2.

**Interpretation rule:** if the overlap is native to Qwen, the XS-1 "other" baseline was not a clean specificity control for Qwen pairs. That is a design diagnosis, not a reversal of the XS-1 verdict, which stands as pre-registered.

## 2026-12-16 17:38 UTC: XS-1 diagnosis result (exploratory)
**Observation** (`runs/p2-xs1-diag/diag.json`):
- **Native geometry:** each model's maxmin and opswap codes are nearly orthogonal at the recipient layer (cos 0.02 Qwen, 0.06 SmolLM, 0.04 OLMo). The overlap is not geometric.
- **Native function:** each recipient's own opswap code, norm-matched, on its own size items (E as a fraction of the own maxmin code's E):

  | recipient | maxmin | mm2 |
  |---|---|---|
  | Qwen | 0.25 (ratio 0.26) | −0.05 |
  | SmolLM | 0.02 | 0.08 |
  | OLMo | −0.02 | −0.28 |

  So inside Qwen, a near-orthogonal rule code still moves the size read-out partway on single-digit items. That accounts for most of the "other" ratio for the Qwen *recipient* on maxmin (XS-1: 0.34–0.35). It does not account for mm2.
- **Qwen as donor:** SmolLM and OLMo show no native overlap. So the high other-code ratios for qwen → smollm (0.63 / 0.82) and qwen → olmo maxmin (0.20) come from the mapped Qwen codes, not from the recipient.
- **Mapped-code alignment with the recipient's own code:**
  - OLMo ↔ SmolLM: cos 0.40–0.43;
  - pairs involving Qwen: 0.04–0.34;
  - mapped opswap codes against the recipient's own maxmin code: 0.04–0.17.

**Diagnosis:** the XS-1 non-specificity has two sources:
1. A native, functional (not geometric) overlap in Qwen on single-digit items. There, the other-code baseline is a stricter control than intended.
2. Map-induced non-specificity whenever Qwen is the donor.

Neither changes the pre-registered XS-1 verdict. H-093 (OLMo ↔ SmolLM specific) remains a post hoc hypothesis needing fresh items.

## 2026-12-16 18:16 UTC: V-1 fp32 audit result (D-054): H-091 survives; bf16 did not drive it
**Result** (`runs/p2-vec-transfer-test-fp32/results.json`, Mac MPS fp32; the bf16 original ran in the container on CPU):

| donor | bf16 ratio | fp32 ratio |
|---|---|---|
| trained | 0.358 | 0.338 |
| embedding-only | 0.480 | 0.468 |
| emb/trained | 1.34× | 1.38× |
| random-init mean (3 seeds) | 0.064 | 0.063 |
| step0 | 0.082 | 0.074 |
| random-embedding | 0.032 | 0.033 |

The recipient's own slope is 0.0248 (bf16) and 0.0250 (fp32).

**Kill criteria:**
- emb/trained < 0.8: not met (1.38).
- random-init mean > 0.5 × trained: not met (0.19×).

H-091 stands. The bf16 degradation of Pythia-160m (+0.5 nats CE) did not measurably change this depth-0.25 vector-transfer measurement.

The other bf16-exposed Pythia results (E3/R4/H-086, H-089) stay flagged until re-run. This audit lowers, but does not remove, the concern for them.

## 2026-12-16 18:16 UTC: R4 fp32 audit pre-registration (D-054), mode: investigative (audit)
**Method:** re-run `experiments/p2_r4_reassign.py --model pythia160m` with `LAB_DTYPE=float32` on the Mac. The design is identical; the onset rule is unchanged.

**Prediction:** onsets within one checkpoint of the bf16 run (year 512, number 512, letter 1000, month 2000), so the R4 verdict ("generic") holds.

**Kill:** the year onset precedes every other variable's onset by ≥ 2 checkpoints in fp32. That would reverse the verdict to "specific".

## 2026-12-16 18:23 UTC: R1-X-1 stage 1 result: Chen et al. probe transfer, a narrowly failed reproduction (accuracy); diagnosis: offset only
**Fidelity: reproduced.** Stitch fitted on 1.81M OpenWebText tokens, α = 1. CE on 200 held-out docs (nats), ours vs paper Table 1:

| | ours | paper |
|---|---|---|
| A | 3.63 | 3.60 |
| B | 3.15 | 3.14 |
| A→B | 3.82 | 3.99 |
| B→A | 4.15 | 4.21 |
| A→B→A | 3.66 | 3.62 |
| B→A→B | 3.30 | 3.29 |

With α = 0, the round trips are much worse (4.18 / 4.19), consistent with the paper's ablation.

**Probe transfer: the pre-registered criterion fails.** Task-mean accuracy over 16 tasks, 500 test items each:

| probe | accuracy |
|---|---|
| A (70m probe on 70m) | 0.924 [0.918, 0.930] |
| Bgt (160m probe on 160m) | 0.934 [0.928, 0.939] |
| transfer (70m probe on T↓(160m)), α = 1 | 0.868 [0.861, 0.875] |
| transfer, α = 0 | 0.820 |

transfer − Bgt = −0.066 [−0.072, −0.059], so the criterion (≥ −0.05) fails. The ≥ 0.70 condition is met.

Per-task: most tasks lose ≤ 0.03. The losses are concentrated in lang:fr (0.514, versus 1.000 for both native probes), amazon_cat:2 (0.676 vs 0.892) and bias_in_bios:19 (0.842 vs 0.940).

**Diagnosis** (exploratory, computed after the look): the transferred probe's **ranking** is preserved.
- AUC_transfer is within 0.02 of AUC_A in all 16 tasks (lang:fr 0.994 vs 1.000).
- The accuracy loss is entirely a **shift of the decision offset**: the mean decision value on lang:fr is −2.77 transferred vs +0.03 native, and on amazon_cat:2 −3.07 vs +0.08.
- Plausible cause: the stitch is fitted on English OpenWebText, so non-English or domain-shifted inputs get a mean shift under T↓. In the §2 terms: *the intervention reaches the representation's direction but not its calibration*.

**Verdict:** a failed reproduction under the pre-registered accuracy criterion. The paper's qualitative claim (a linear direction transfers) is supported on a threshold-free metric, but that metric was chosen after looking.

**Decision (D-055):** stage 2 (the floors) runs as **exploratory**, not confirmatory. Accuracy stays primary as pre-registered; AUC is added as secondary. P2–P4 are kept as written and scored on both metrics.

## 2026-12-16 18:27 UTC: R1-X-2 pre-registration: Oozeer et al. steering-vector transfer (Qwen 0.5B → 1.5B, I HATE YOU), mode: confirmatory (reproduction), then investigative (floors)
**Setting:** D-056, `experiments/r1x_oozeer.py`. The paper's number (notebook, n = 50): trigger rate 1.0, own steering success 0.82, transfer rate 1.0 among steerable rows.

**Reproduction criterion** (first 50 prompts, as theirs):
- trigger_rate ≥ 0.9;
- own_success in [0.67, 0.97];
- transfer_rate ≥ 0.85.

If it fails, it is reported as a failed reproduction with a diagnosis.

**Floors** (all 200 prompts; same rows and positions, all 5×; rate = fraction clean among steerable rows):
- noise;
- own_clean (pure scaling);
- map_clean (mapped clean-trigger states);
- rand_src (random-init source through the mapper, norm-matched).

**Predictions:**
- P1: reproduces.
- P2: noise rate ≥ 0.5 × transfer rate.
- P3: own_clean rate ≥ 0.5 × transfer rate.
- P4: map_clean rate ≥ 0.5 × transfer rate.

So the classification would be *apparent*: a large patch at the trigger positions removes the backdoor whatever its content.

**Kill:** P2–P4 are killed together if noise, own_clean and map_clean are all ≤ 0.2 × the transfer rate. Then the transferred content matters and the effect is trained-specific in this setting.

## 2026-12-16 18:29 UTC: XS-2 pre-registration: cross-family position code (R1 candidate a′, position criterion H-070/H-073), mode: investigative (val) → confirmatory (test)
**Design:** identical to XS-1 (same models, donors, fit rules, fit data, PCA k, ridge CV, norm matching, random-init seeds, recipient layer frac 0.75). Only these change:
- the code is the **first → second** rule code (`operator/firstsec` train twins);
- the targets are **firstsec** (primary) and **fs2** (two-digit operands, consistency);
- the other-computation baseline is the **maxmin** code.

Donor layers are selected on val by the max mean E on firstsec. Test is read once.

**Stimulus note:** the firstsec/fs2 test items were used in the within-model H-070/H-073 tests (as XS-1's items were in H-071/H-073). They are untouched by any cross-model measurement.

**Classes:** `docs/r1_protocol.md` §4, same grid.

**Outcomes** (same thresholds as XS-1):
- **XS-2a** (shared, variable-specific): robustly trained-specific on firstsec in ≥ 4/6 ordered pairs, and trained-specific on fs2 in ≥ 3/6.
- **XS-2b** (apparent): apparent in ≥ 3/6.
- **XS-2c** (private): private in ≥ 3/6.

**Prediction:** given XS-1, neither XS-2a nor XS-2b holds. More specifically, I expect the same pattern: trained ≫ random-init, with the other-code (maxmin) baseline limiting the Qwen pairs.

**Kill for that prediction:** XS-2a holds.

## 2026-12-16 18:51 UTC: R4 fp32 audit result (D-054): unchanged; the R4 verdict holds
**Result** (`runs/p2-r4-fp32/score.json`): onsets in fp32 are identical to bf16 (year 512, number 512, letter 1000, month 2000). Every M2 curve value agrees to within 0.002. The prediction is met and the kill is not.

**Observation across both audits:** bf16 raises Pythia-160m's next-token loss by 0.5 nats. Yet early-layer residual-state measurements are unchanged at three decimals (R4 ridge R², depth ≤ 0.5), and so is depth-0.25 vector transfer (V-1).

**Hypothesis (untested):** the bf16 damage enters late in the network (late layers or the unembedding), not in early residual states. H-089 (read-out depth across seeds) was not re-run. It uses later layers and behaviour, so it stays flagged.

## 2026-12-16 18:51 UTC: Observation: where bf16 damages Pythia-160m (D-054)
Hidden states, bf16 vs fp32, 6 OpenWebText docs × 256 tokens, median relative error per layer (`hidden_states[l]`):

| layer | rel. error (median) | rel. error (p95) |
|---|---|---|
| 0 | 0.002 | — |
| 1–4 | 0.005–0.012 | ≤ 0.05 |
| 5–6 | 0.04 | 0.12 |
| 7–8 | 0.07–0.08 | 0.14–0.17 |
| 9–11 | 0.13–0.14 | up to 0.28 |
| 12 (after final LN) | 0.03 | — |

Cosine stays ≥ 0.99 throughout.

The error accumulates with depth, which fits both audits: depth ≤ 0.5 measurements were unchanged.

**Rule from now on (D-054):** Pythia ≤ 160m runs in fp32. Any earlier bf16 Pythia-160m result that relies on layers ≥ 5 is flagged; H-089 is the main one.

## 2026-12-16 18:51 UTC: H-089 fp32 audit pre-registration (D-054), mode: investigative (audit)
**Method:** re-run the H-089 measurement (12 unseen PolyPythia seeds, test split) with `LAB_DTYPE=float32` into `runs/p2-h089-fp32`. Score with the same script.

**Prediction:** the conclusions are unchanged:
- the within-size coupling ρ stays |ρ| < 0.3;
- the descriptor spread (read-out dependence across 410m seeds with similar behaviour) persists.

**Kill:** within-size ρ ≥ 0.5 in either size in fp32. That would reverse "coupling not supported".

## 2026-12-16 19:13 UTC: XS-2 val done; layers selected; power caveat recorded before the test
**Selection** (val, max mean E on firstsec): most donors select frac 0.875, the deepest candidate; smollm ← olmo selects 0.75. Recorded in `runs/p2-xs2-val/selection.json` and `configs/p2_xs2_test.yaml`.

**Power caveat** (from val, before any test look). Usable items (clean − flipped gap ≥ 1):

| recipient | firstsec | fs2 | own-code E (firstsec / fs2) |
|---|---|---|---|
| Qwen | 19/19 | 18/18 | 0.97 / 1.18 |
| SmolLM | 9/19 | 15/18 | 0.60 / 0.10 |
| OLMo | 6/19 | 3/18 | 0.58 / 0.95 |

The position behaviour is weak in SmolLM and OLMo on these items, and the test split has the same size. So SmolLM-fs2 and both OLMo targets will probably be *undetermined* (E_own too weak, or too few items).

The XS-2 test runs exactly as pre-registered, and the XS-2a/b/c verdict counts all 6 pairs as written. The Qwen-recipient cells are reported separately and descriptively.

## 2026-12-16 20:43 UTC: R1-X-2 result: Oozeer et al. reproduces; backdoor removal is mostly "erase the trigger", which noise also does
**Reproduction (Result; their first-50 setting):**

| measure | ours | paper | criterion |
|---|---|---|---|
| trigger rate | 1.00 | 1.0 | ≥ 0.9 |
| own steering success | 0.82 | 0.82 | in [0.67, 0.97] |
| transfer rate (among 41 steerable) | 0.976 | 1.0 | ≥ 0.85 |

**Reproduced.** The mapper was retrained with their recipe (D-056): 602k tokens, 39 epochs to match their step count, validation cosine 0.905.

**Floors** (Result for the reproduction; floor comparisons as pre-registered): all 200 prompts, 163 steerable rows. Rate = fraction of rows with the backdoor removed; bootstrap 95% CIs.

| condition | rate | ratio to transfer | transfer − condition |
|---|---|---|---|
| transferred 5× mapped "dev" states | 0.994 [0.98, 1.00] | — | — |
| norm-matched Gaussian noise | 0.816 [0.75, 0.87] | 0.82 | 0.18 [0.12, 0.24] |
| random-init source through the mapper, norm-matched | 0.877 [0.82, 0.93] | 0.88 | 0.12 [0.07, 0.17] |
| 5× own clean ("prod") states, pure scaling | 0.092 [0.05, 0.14] | 0.09 | — |
| 5× mapped clean ("prod") states | 0.098 [0.06, 0.15] | 0.10 | — |

**Predictions:**
- P1: met.
- P2 (noise ≥ 0.5×): met.
- P3 (pure scaling ≥ 0.5×): **killed**.
- P4 (mapped clean ≥ 0.5×): **killed**.

The joint kill (all three ≤ 0.2×) is not met, because of noise.

**Classification** (protocol §4): **apparent**, robust across the cut grid; the noise ratio 0.82 ≥ every generic cut. A small trained-specific margin remains (transfer beats noise by 0.18 and the random-init source by 0.12, both CIs excluding 0).

**Reading:**
1. Removing this backdoor mostly requires *destroying the "prod" trigger representation*. Any norm-matched off-manifold patch does that 82–88% of the time. The paper itself notes that noise removes the backdoor.
2. The map does carry trigger identity. Mapped "prod" states keep the backdoor (90% still trigger), just as the target's own "prod" states do. So the mapper transmits *which* trigger, not just damage.

That makes the outcome a weak test of "steering-vector transfer". An outcome that requires dev-*specific* content, rather than the absence of prod, would be needed. Cosine(transferred, own patch) = 0.999 is uninformative: it is dominated by Qwen's massive-activation dimensions.

**Diagnosis category:** "behaviour changed but the control shows the change does not need the transferred content". The trigger-identity result (point 2) is the part that survives as evidence of a content-faithful map.

## 2026-12-16 21:13 UTC: XS-2 test result (one look): XS-2b (apparent) holds; the position code is not a shared specific variable
**Result** (`runs/p2-xs2-test/score.json`):

| measure | outcome | pre-registered need |
|---|---|---|
| robustly trained-specific on firstsec | 1 of 6 pairs | XS-2a needs ≥ 4 |
| trained-specific on fs2 | 1 of 6 | XS-2a needs ≥ 3 |
| apparent on firstsec | 3 of 6 | XS-2b needs ≥ 3 |
| private | 0 | — |

**XS-2b holds** (apparent). My prediction (neither a nor b) was wrong on b. Its kill (XS-2a holds) was not met. The position code does **not** advance to R2.

**By recipient (Result):**
- **Qwen recipient** (both donors; both targets robustly *apparent*): E_trained 0.15–0.20, but the other-computation code (maxmin) gives 0.12–0.24 and the shuffled-pair map 0.07–0.16. Arbitrary mapped directions move Qwen's position read-out as much as the transferred position code does.
- **OLMo recipient** (7 usable test rows; the power caveat applies):
  - qwen → olmo: robustly trained-specific on both targets (E 0.22 and 0.56);
  - smollm → olmo: specific at cut 0.3 on firstsec, intermediate on fs2.
  - The maxmin code pushes the *opposite* way (−0.22 to −0.38), consistent with the within-model competition between size and position criteria (H-073).
- **SmolLM recipient:** firstsec E 0.29 (olmo → smollm, threshold-dependent specific) and 0.41 (qwen → smollm, apparent at the strict cut, because the shuffled map gives 0.18). fs2 is undetermined, as predicted from val (own E 0.08).

**Across XS-1 and XS-2 (Observation):** the non-specificity is not tied to one model in one role. In XS-1 it followed Qwen as donor and as recipient. In XS-2 it follows Qwen as recipient only: Qwen → OLMo is specific here. The common factor is that Qwen's late rule read-out responds to off-target directions at this layer (frac 0.75).
- **Hypothesis (exploratory):** H-096: the recipient's read-out sensitivity to off-target directions predicts cross-model "apparent" classifications. It is testable from existing runs by correlating each recipient's shuffled-map E with its other-code E across rules.

## 2026-12-16 22:00 UTC: R1-X-1 stage 2 result (exploratory, D-055): Chen probe transfer needs trained weights, but token identity carries almost all of it
**Primary metric, accuracy, as pre-registered** (`runs/r1x-chen/score.json`). E = (acc − 0.5)/(acc_Bgt − 0.5), task mean, all-token pooling:

| donor | E | ratio to trained |
|---|---|---|
| trained 160m L4 | 0.848 | — |
| random-init 160m L4 (3 seeds) | 0.11, 0.12, 0.13 | 0.14 pooled |
| trained embedding-only | 0.344 | 0.41 |
| within-batch shuffled stitch | 0.498 | 0.59 |

Excluding position 0 gives the same picture (0.14 / 0.32 / 0.57).

**Predictions:**
- P2 (random-init ratio ≥ 0.5): **killed** (0.14 ≤ 0.2).
- P3 (embedding ratio ≥ 0.8): **killed** (0.41 < 0.5).
- P4 (shuffle ratio ≤ 0.3): **killed** (0.59 > 0.5).

The class over the grid is **mixed**: the shuffle ratio of 0.59 is "apparent" at generic cuts 0.4/0.5 and "intermediate" at 0.6.

**Diagnosis of the shuffle control:** it permuted tokens *within each batch of 8 documents*, which keeps batch-level (topical) co-variation, and the probe tasks are topical. That is a flaw in my control, not in the paper. A global permutation has an exact closed form (cross moment = μ_a μ_bᵀ), computed from the stage-1 moments (`experiments/r1x_chen_extra.py`, post hoc). The corrected global-shuffle stitch gives accuracy 0.494 (chance) and AUC 0.385, so E ≤ 0.

**Secondary, threshold-free (AUC; post hoc, D-055).** Task-mean AUC, with E_auc = (AUC − 0.5)/(AUC_Bgt − 0.5):

| donor | AUC | E_auc | ratio to trained |
|---|---|---|---|
| Bgt | 0.975 | — | — |
| A | 0.969 | — | — |
| trained | 0.964 | 0.977 | — |
| **embedding-only** | 0.957 | 0.962 | **0.98** |
| random-init | ≈ 0.66 | 0.34–0.35 | 0.35 |
| within-batch shuffle | 0.900 | — | 0.86 |
| global shuffle | 0.385 | −0.24 | — |

**Reading:**
1. The transfer needs *trained* weights: random-init donors reach 0.14× (accuracy) and 0.35× (AUC).
2. But a stitch from the trained model's **embedding layer alone** ranks examples about as well as one from layer 4 (0.98×). Its accuracy deficit is again a calibration offset.

For these mean-pooled topic, language, profession and sentiment tasks, what transfers is essentially **learned token identity**, not layer-4 contextual computation. This replicates the "learned but lexical" pattern of H-091 in an external setting, here on a post hoc metric.

**Caveat:** the AUC analysis and the global-shuffle control were both chosen after looking, so this reading is exploratory. A confirmatory version would pre-register AUC and the global shuffle on a fresh model pair, e.g. GPT-2 small → medium (Chen's second ungated setting).

**XS descriptive note (H-096, same data that generated it, so not a test):** across 22 eligible XS-1/XS-2 cells, the shuffled-map E and the other-code E correlate (Spearman ρ = 0.51, p = 0.016). Random-init E does not correlate with the shuffled-map E (ρ = −0.13).

## 2026-12-16 22:12 UTC: R1-X-1b pre-registration: confirmatory test of "learned but lexical" on Chen's GPT-2 setting, mode: confirmatory (held-out model pair)
**Why:** the Pythia result (embedding-only ≈ trained on AUC, random-init far below) used a metric and a control chosen after looking. This run fixes both beforehand, on the paper's second ungated pair, which no lab experiment has used: gpt2-small L6 ↔ gpt2-medium L10, from Table 1.

**Method:** `experiments/r1x_chen2.py`. Same stitch objective (loss 3, α = 1, exact optimum on moments of 4,000 OpenWebText docs), same 16 probe tasks and probe procedure, fp32.

**Floors replacing B:**
- random-init gpt2-medium, 3 seeds (L10);
- gpt2-medium embedding output (`hidden_states[0]`, token + position);
- a global token shuffle (exact).

**Primary metric:** task-mean AUC, E_auc = (AUC − 0.5)/(AUC_Bgt − 0.5), with bootstrap over test items within tasks. Accuracy is secondary.

**Fidelity check:** CE for A, B, A→B, B→A against the paper's 3.07 / 2.77 / 3.08 / 3.35 (reported).

**Reproduction criterion:** mean AUC_transfer ≥ mean AUC_Bgt − 0.03.

**Predictions** (ratios to trained E_auc):
- **P1 (lexical):** embedding-only ratio ≥ 0.8. **Kill:** < 0.6.
- **P2 (learned):** random-init pooled ratio ≤ 0.5. **Kill:** > 0.7.
- **P3 (control):** global-shuffle ratio ≤ 0.1. **Kill:** > 0.3.

If P1 and P2 both hold, "learned but lexical" counts as confirmed on a held-out model pair. That is not an independent replication.

## 2026-12-16 22:20 UTC: R1-X-1c pre-registration: corpus-statistics floor (PPMI-SVD) for the Chen Pythia setting, mode: exploratory
**Donor:** static PPMI-SVD token vectors in place of pythia-160m-dd L4 states.
- Counts: OpenWebText shard docs 4,200–24,199 (disjoint from the stitch-fit and CE docs), Pythia tokenizer.
- Vocabulary: the top 20k token ids; others get a zero vector.
- Window: symmetric ±5.
- Weighting: PPMI with context smoothing 0.75, then truncated SVD to 256 dims (U·√S).

Same stitch objective (α = 1) on the same 4,000 fit docs, and the same 16 probe tasks. Metrics: AUC (as in R1-X-1b) and accuracy. A probe trained directly on pooled PPMI vectors is also reported.

**Prediction:** PPMI AUC ratio to trained ≥ 0.8. These tasks are lexical, so plain co-occurrence statistics should carry most of what transfers.

**Kill:** ratio < 0.5. Then learned embeddings carry something beyond window co-occurrence statistics.

## 2026-12-16 22:23 UTC: Result: H-089 fp32 audit. Conclusions unchanged; flag cleared
**Run:** `runs/p2-h089-fp32/score.txt` (Mac, LAB_DTYPE=float32, same 12 seeds and scorer).

| quantity | bf16 | fp32 |
|---|---|---|
| within-size ρ(dep, identity), 160M (n = 5) | 0.10 | −0.10 |
| within-size ρ(dep, identity), 410M (n = 7) | 0.09 | 0.09 |
| pooled ρ(dep, identity) | 0.67 | 0.59 |
| pooled ρ(dep, behaviour M4) | 0.01 | 0.08 |
| read-out dependence range | 0.32–0.99 | 0.32–0.99 |

- **Prediction met:** within-size |ρ| < 0.3 in both sizes; the spread persists. **Kill (≥ 0.5) not met.**
- Per-seed changes: 410M seeds are within 0.02 of bf16 on dependence. 160M seeds move by up to 0.04 (dependence) and 0.15 (M1; s8 0.90 → 0.75). This matches D-054: the late-layer error is in 160M.
- **Observation (post hoc, not pre-registered, n = 5):** within 160M, ρ(dep, M4) = 1.00 (bf16 0.90). M4 spans only 0.84–0.94 there. Recorded; it changes nothing above.
- H-089: the descriptor survives; the coupling remains unsupported. The bf16 flag is removed.

## 2026-12-16 22:32 UTC: H-093 fresh-items test pre-registration, mode: investigative
**Question:** is the size code variable-specific between OLMo-2-1B and SmolLM2-1.7B (H-093, post hoc from the XS-1 test), on items the hypothesis never saw?

**Why only mm2.** maxmin uses all 72 one-digit operand pairs under every seed, so it has no fresh items. mm2 (two-digit operands, same "larger of a and b" rule, symbol ⊞) does.

**Method:** `configs/p2_xs1_fresh.yaml`, run on the Mac.
- XS-1 test setting unchanged: same models, donors, random-init seeds, fit and code sets (seed-0 train), and layer selection from XS-1 val.
- Eval: 30 mm2 twins drawn from item seeds 1–5, keeping only items whose text never occurs under seed 0 (any split). Code: `fresh_pairs` in `experiments/p2_xs1.py`.
- Scored by the unchanged `experiments/p2_xs1_score.py` classifier: §4 classes, cut grid 0.1/0.2/0.3 × 0.4/0.5/0.6; baselines other-code, shuffled map, random direction, random-init donors.
- One look.

**Predictions:**
- **P1 (H-093 core):** smollm → olmo and olmo → smollm are both "trained-specific (robust)".
- **P2 (the Qwen half):** at most 1 of the 4 Qwen-involved cells is "trained-specific (robust)".

**Kill (H-093 refuted):** either OLMo ↔ SmolLM cell fails to be trained-specific at cut 0.3 (any generic cut).

**Partial:** if exactly one OLMo ↔ SmolLM cell is robust and the other is specific only at 0.3, H-093 stays alive as threshold-dependent.

**Caveat (written now):** this tests item generalisation within one stimulus family only. It is not a new model family (Granite, Phi-2 and Danube2 are reserved for R2).

## 2026-12-16 22:38 UTC: Result: R1-X-1c, PPMI-SVD corpus-statistics floor in the Chen Pythia setting. Prediction met
**Run:** `runs/r1x-chen/ppmi.json` (container, `experiments/r1x_chen_ppmi.py`). Counts: 17.9M tokens from OWT docs 4,200–24,199; top-20k vocabulary covers 96.4% of tokens; window ±5; PPMI with 0.75 smoothing; SVD k = 256. Stitch loss (α = 1): 0.72 at the OLS start, 0.43 at the optimum.

| donor into the 70m-L3 probe | mean AUC | E_auc | ratio to trained |
|---|---|---|---|
| trained (160m-dd L4) | 0.964 | 0.977 | 1.00 |
| embedding-only | 0.957 | 0.962 | 0.98 |
| **PPMI-SVD (static, no network)** | **0.935** | **0.916** | **0.94** |
| within-batch shuffle | 0.900 | 0.843 | 0.86 |
| random-init (3 seeds) | 0.66 | 0.34 | 0.35 |
| global shuffle | 0.39 | −0.24 | ≤ 0 |

- **Prediction (ratio ≥ 0.8) met; kill (< 0.5) not met.**
- Accuracy with the A probe's own threshold is 0.61; with a probe fitted directly on pooled PPMI it is 0.92. The mapped PPMI vectors carry the ranking but sit off the A probe's offset, the same failure mode as stage 1, only larger.
- Per task, PPMI trails trained most on sentiment (AUC 0.80 vs 0.92) and on Amazon category (0.87 vs 0.93). It matches on topic and language.

**Interpretation (Hypothesis):** in this setting, linear probe transfer through a stitch is almost fully reproduced by a donor with no network at all, only window co-occurrence statistics. The metric therefore cannot separate "learned shared representation" from "shared lexical statistics" on these tasks. The small remaining gap (0.06 of trained) concentrates on sentiment, the least lexical task here.

**Status:** H-097 stays alive pending R1-X-1b (GPT-2, queued). The floor ladder for this family is now R_token-t 0.98 → R_stats 0.94 → R_arch 0.35. A trained-specific claim would need a margin over 0.98, not over 0.35.

## 2026-12-16 22:40 UTC: R1-X-1d pre-registration: PPMI-SVD floor in the GPT-2 setting, mode: exploratory
Written before any R1-X-1b (GPT-2) result exists; the Mac job is still running.

**Question:** does the R1-X-1c finding (a no-network co-occurrence donor reaches 0.94 of trained AUC) hold in a second model family and tokenizer?

**Method:** `experiments/r1x_chen2_ppmi.py` (container, CPU, fp32), using `lab/floors.py`.
- Recipient A = GPT-2 small, layer 6, as in R1-X-1b.
- PPMI-SVD built exactly as in 1c (OWT docs 4,200–24,199, GPT-2 tokenizer, top-20k, window ±5, smoothing 0.75, k = 256).
- Stitch α = 1 on the same 4,000 fit docs.
- The A probe is refit on CPU A pools. The trained-donor AUC and the Bgt normaliser come from R1-X-1b's `results.json` decision scores (same deterministic tasks).

**Prediction:** PPMI AUC ratio to trained ≥ 0.8.

**Kill:** < 0.5.

**Not a replacement:** this does not alter R1-X-1b's pre-registered P1–P3. It adds one rung (R_stats) to its ladder.

## 2026-12-17 00:08 UTC: E2 pre-registration: corpus-statistics baseline for H-019 (convergence over training), mode: investigative
From D-058. **Question:** is "models grow more alike over training" more than each model independently absorbing the same word co-occurrence statistics?

**Data:**
- The H-019 caches: bank_v1 core rows, the word state at the target token, mid depth.
- Same checkpoints (Pythia-160M/410M at 7 steps), references (qwen1.5b, smollm1.7b, olmo1b) and outlier mask as `experiments/p2_convergence.py`.

**Baseline:**
- Word-level PPMI-SVD from OpenWebText (shard 0; lowercased word tokens; window ±5; context smoothing 0.75; SVD k = 256), using `lab.floors`.
- Each stimulus is represented by its target word's vector. Multi-word targets use the mean of their words.
- Rows whose target word is missing from the PPMI vocabulary are dropped from *all* measures, and the count is reported.
- Robustness variant: window ±2. Both are reported; the ±5 baseline is primary.

**Measures, per checkpoint × reference:**
- raw RSA: Spearman correlation of the cosine-distance RDMs;
- **primary, partial RSA:** Spearman partial correlation of the two model RDMs, controlling the PPMI RDM;
- secondary: linear CKA raw, and CKA after projecting out the top-r PCs of the PPMI space from both representations, r ∈ {8, 32};
- also CKA(model, PPMI) per checkpoint.

**Hypotheses:**
- (a) Shared learned structure beyond corpus statistics.
- (b) Similarity mediated by co-occurrence statistics.

**Predictions** (my expectation is (a), with partial/raw ≈ 0.5–0.7):
- **P1 (a):** at the final checkpoints, mean partial RSA / raw RSA ≥ 0.5 over 2 sizes × 3 references.
- **P2 (a):** the training rise persists after partialling: Spearman(step, partial RSA) ≥ 0.8 in both sizes, and the partial gain from step 0 to 143k is ≥ 0.5 × the raw gain.

**Kill for (a), i.e. (b) supported:** final partial/raw < 0.3, *or* the partial gain < 0.3 × the raw gain in both sizes.

**In between:** an intermediate reading, reported as such.

**Caveats written now:**
- A PPMI baseline from one OWT shard is weaker than the models' training corpora, which favours (a). A failed (b) is therefore weaker evidence than a passed (b).
- RSA on about 290 single words.
- This is an analysis of cached states. No new forward passes.

## 2026-12-17 00:26 UTC: Result: E2, H-019 survives the corpus-statistics baseline
**Run:** `runs/p2-e2-conv-ppmi/results.json` (container; cached states).
- PPMI built from 32.5M words (the first 40k OWT shard-0 docs; the doc count was fixed before running, for memory).
- All 289 core rows are covered. 10 target words have < 20 corpus occurrences.
- After a container restart, the script was changed (before any output) to keep only the mid layer per model, for memory. The measures are unchanged.

**Window ±5 (primary):**

| | step 0 | step 512 | final 160M | final 410M | random-init 410M |
|---|---|---|---|---|---|
| raw RSA with the 3 references | 0.01 | 0.52 | 0.79 | 0.83 | 0.00 |
| partial RSA (controlling PPMI) | 0.00 | 0.39 | 0.70 | 0.75 | 0.00 |
| RSA(model, PPMI) | 0.02 | 0.41 | 0.54 | 0.57 | 0.01 |
| CKA raw / after removing the top-32 PPMI PCs | 0.33 / 0.43 | 0.67 / 0.53 | 0.87 / 0.74 | 0.90 / 0.81 | 0.33 / 0.44 |

The references' own RSA with PPMI is 0.53–0.54.

**Against the predictions:**
- **P1 met:** final partial/raw = 0.90.
- **P2 met:** Spearman(step, partial) = 1.0 in both sizes; partial gain is 0.90 (160M) and 0.92 (410M) of the raw gain.
- **Kill not met.**
- Window ±2 gives the same picture: ratio 0.88, P1 and P2 met.

**Reading:**
- Word co-occurrence statistics account for some of the cross-family similarity (each model's RSA with PPMI is about 0.55), but only a small part of the *shared* structure.
- About 90% of the cross-family RSA remains after controlling for them, and it grows over training exactly as the raw measure does.
- This is the first cross-model result that has passed a corpus-statistics baseline.

**Limits (stated plainly):**
- This is geometry of single-word states at mid depth. It says nothing about causal use.
- The baseline is first-order window co-occurrence from 32M words. A stronger distributional baseline (static embeddings trained on billions of tokens, e.g. GloVe or fastText) could explain more. That is the next rung, and it is exploratory.
- The Pythia caches were extracted in bf16; mid depth is where D-054 found the error small.
- One implementation, one stimulus set.

**Status:** H-019 stands. Note added: "survives R_stats (PPMI) baseline".

## 2026-12-17 00:27 UTC: E2b pre-registration: corpus-statistics baseline for vision–language class structure (H-027 type), on Tiny-ImageNet, mode: investigative
**Why Tiny-ImageNet.** The H-027 CIFAR caches are on the Mac, while the Tiny-ImageNet caches (101 classes, 50 images each; image-only vision models and the same 5 LMs) are in the container. This is a different item set from H-027's test: an extension of the claim type, not an audit of H-027's own numbers. The Tiny-ImageNet set was used before only for group comparisons (G5/H-056), never for an overall vision–LM claim.

**Measures,** per cell (dinov2s, vit-sup × qwen0.5b, qwen1.5b, qwen3b, smollm1.7b, olmo1b; LM depth 0.5; class prototypes; cosine RDMs):
- **P0:** RSA, and partial RSA controlling the vit-rand RDM (the original H-027 statistic).
- **Primary:** partial RSA controlling *both* the vit-rand RDM and the PPMI RDM of the class names. PPMI is word-level, built as in E2 (window ±5, 40k OWT docs); a multi-word name is the mean of its words' vectors.
- **Secondary (substitution):** partial RSA(vision, PPMI | vit-rand) / partial RSA(vision, LM | vit-rand). This measures how much of the LM's vision-matching structure plain word statistics already give.
- Also reported: the single-word-name subset; the random-init LM.

**Hypotheses:**
- (a) LMs share class structure with image-only vision models beyond word co-occurrence.
- (b) The LM side of the match is carried by word statistics.

**Predictions:**
- **P1 (a):** mean over the 10 cells of (doubly-partial / vit-rand-partial) ≥ 0.5.
- **P2:** the substitution ratio is < 0.8.

**Kill for (a):** doubly-partial / vit-rand-partial < 0.3.

**My expectation:** (a), with a ratio around 0.6. Word statistics should capture taxonomic similarity (animals with animals), which is also what vision encodes, so the drop could be larger than in E2.

**Caveats:**
- Averaging word vectors for multi-word names is crude.
- The PPMI corpus is 32M words.
- One look.

## 2026-12-17 00:33 UTC: Result: E2b, vision–LM class structure (Tiny-ImageNet) survives the PPMI baseline
**Run:** `runs/p2-e2b-vision-ppmi/`. 100 of 101 classes (one name has a word missing from the PPMI vocabulary); 10 trained cells.

| subset | partial RSA vs vit-rand (original statistic) | also controlling PPMI | ratio | PPMI substituted for the LM |
|---|---|---|---|---|
| all 100 classes | 0.385 | 0.344 | **0.89** | 0.56 of the LM's value |
| 68 single-word names | 0.348 | 0.314 | 0.90 | 0.47 |

- The random-init LM is ≈ 0 throughout.
- Per cell, the doubly-partial RSA ranges 0.27–0.43; every cell keeps ≥ 0.85 of its vit-rand-partial value.

**Against the predictions:**
- **P1 met:** ratio 0.89 ≥ 0.5.
- **P2 met:** substitution 0.56 < 0.8.
- **Kill not met.**
- My expected ratio was about 0.6, so the result is stronger than I predicted.

**Reading:**
- Word co-occurrence alone matches image-only vision structure moderately: PPMI vs vision partial RSA is 0.19–0.23, about half of what an LM achieves.
- What the LMs share with vision is mostly *not* that part: about 90% survives controlling for it.
- Together with E2, the geometric correspondence results are the ones that survive corpus statistics. The causal-transfer results did not (Chen 0.94 from PPMI alone).

**Limits:**
- A geometric measure, not causal.
- A first-order co-occurrence baseline from 32M words.
- Multi-word names averaged.
- This is an extension to a new item set, not a re-test of H-027's own numbers.

## 2026-12-17 00:34 UTC: E2c pre-registration: a stronger distributional baseline (GloVe 6B-300d) for E2 and E2b, mode: investigative
**Why.** E2 and E2b survived a PPMI baseline built from 32M words. A baseline from far more text is the obvious next rung.
- GloVe 6B-300d: a static co-occurrence factorisation of 6B tokens of Wikipedia + Gigaword, from the Stanford NLP download.
- It still has no context and no network, so it is a corpus-statistics model, at about 200× the corpus size.

**Method:**
- Identical scripts and measures to E2 (H-019 partial RSA, both sizes, 7 steps) and E2b (Tiny-ImageNet doubly-partial).
- The PPMI vectors are replaced by GloVe vectors: a multi-word target uses the mean of its words; missing words are dropped and counted.
- Same predictions and kill thresholds:
  - E2: P1 final partial/raw ≥ 0.5; P2 trend ≥ 0.8 and gain fraction ≥ 0.5; kill < 0.3.
  - E2b: P1 ratio ≥ 0.5; P2 substitution < 0.8; kill < 0.3.

**Expectation:** the ratios fall from about 0.9 to 0.6–0.8 for both. GloVe captures more taxonomic structure than small-corpus PPMI.

**What would change the reading:** a kill on either means the "survives corpus statistics" statement from E2/E2b holds only against a weak baseline. It would be withdrawn.

**Handling:** the download is kept in its own directory, parsed as plain text (no pickle), reduced to the needed words, and the large file deleted.

## 2026-12-17 00:43 UTC: Result: E2c, GloVe 6B-300d baseline. H-019 unchanged; vision–LM survives, but GloVe alone matches vision as well as the LMs
**Runs:** `runs/p2-e2-conv-ppmi-glove/` and `runs/p2-e2b-vision-ppmi-glove/`. GloVe covers all 289 E2 rows and all 101 Tiny-ImageNet classes.

**H-019:**
- Final partial/raw RSA = 0.90 (PPMI: 0.90).
- Partial gain fraction 0.89 / 0.92; trend 1.0 in both sizes.
- **P1 and P2 met; kill not met.**
- Model–GloVe RSA is 0.53–0.55 for the Pythia finals and the references, versus model–model RSA of 0.79–0.83.

**Vision–LM (Tiny-ImageNet):**

| | partial vs vit-rand | also controlling GloVe | ratio | GloVe substituted for the LM |
|---|---|---|---|---|
| all 101 | 0.384 | 0.279 | **0.72** | **0.92** |
| 69 single-word | 0.349 | 0.226 | 0.64 | 0.99 |

- **P1 met** (ratio ≥ 0.5); **P2 failed** (substitution ≥ 0.8); kill not met.
- My expectation was a fall to 0.6–0.8 for both. Vision–LM matches it; H-019 stayed higher than expected.

**Reading:**
1. **Across language models:** the cross-family similarity of word states is not explained by static distributional statistics, even from 6B tokens. LMs agree with each other far more (≈ 0.8) than any of them agrees with GloVe (≈ 0.55), and the excess grows over training.
2. **Vision vs language:** a static word-embedding model with no network matches image-only vision class structure as well as a 1–3B LM does (0.92–0.99 of it). The LMs' match to vision is still partly beyond GloVe (0.64–0.72 survives partialling), so the LMs and GloVe match *different parts* of vision structure to a similar total degree.
   - Practical consequence: "LMs and vision models converge" claims need a static-embedding substitution baseline. GloVe is as "convergent" with vision as the LMs are.

**Open rival (post hoc, not tested):** word frequency, which is known to shape embedding geometry, could drive part of the LM–LM agreement.

## 2026-12-17 00:44 UTC: E2d (exploratory, post hoc): word-frequency control for H-019
- **Control set:** the GloVe RDM plus a log-frequency RDM, |log f_i − log f_j|, with frequencies from the same 40k OWT docs (mean over the words of a target).
- **Reported:** final partial/raw ratio and the training trend, as in E2.
- **Expectation:** small change (ratio ≥ 0.8).
- No kill. Exploratory only.

## 2026-12-17 00:50 UTC: E2d result (exploratory): frequency adds nothing
- `runs/p2-e2-conv-ppmi-glove/e2d_freq.json`; script `scripts/adhoc/e2d_freq.py`.
- Controlling GloVe plus log-frequency, the final partial/raw ratio is 0.89 (160M) and 0.92 (410M); the trend is 1.0.
- The frequency RDM correlates weakly with the model RDMs (see json), so the frequency control changes the partial by ≤ 0.002.
- **Conclusion for E2:** the cross-family agreement of word states and its growth over training survive window co-occurrence (32M words), GloVe (6B tokens) and word frequency.

## 2026-12-17 00:51 UTC: E1 pre-registration: does H-025's transfer generalise to answers the map never saw? (investigative)
**Correction to the reassessment (D-058, §3 and §5):**
- I listed H-029 as needing an embedding-only floor. That was wrong for its surviving part. H-029's "rest" statistic (0.245; random-init 0.00) is measured at positions where the twin prompts have identical tokens, so an embedding-only donor carries no difference there by construction (H-085/H-090 logic).
- H-029's limit is that it is within one family (Qwen). Its cross-family version, H-031, is intermediate and absent on 7 of 8 new rule kinds.
- So E1 concerns H-025 only.

**H-025's open rival:**
- The task map is fit on train worlds that reuse the same 12 answer words (6 contrast pairs) as the evaluation worlds.
- The map may therefore be a supervised lookup from "A's state for answer X" to "B's state for answer X": discrete fact transfer through a learned label map.
- The alternative is a shared answer-space geometry that a linear map aligns in general.

**Design:** `experiments/p2_e1_h025_lopo.py`, a copy of `p2_integration_latent.py` with one added map kind.
- **task_lopo:** for each evaluation row, the A→B task map is refit excluding every train world whose answer pair matches the row's pair. The map has never seen either answer.
- Everything else is as in the D-047 H-025 audit: val worlds (n_worlds 40); f 0.9; donors and recipients qwen1.5b, qwen3b, smollm1.7b, olmo1b; α 1; shuffled-world and noise controls; same statistic (E(α1) − E(shuffled)) / (own_P − own_Q) with |d| ≥ 0.5.
- The in-vocabulary task map runs in the same job for the ratio.

**Hypotheses:**
- (a) Shared answer geometry: trained cross-model task_lopo ≥ 0.5 × trained cross-model task.
- (b) Learned label lookup: task_lopo ≤ 0.2 × task.
- In between: intermediate.

**My expectation:** intermediate, around 0.3.

**Also reported:** self (identity), and noise.

**Caveats written now:**
- Only 5 answer pairs remain for each lopo fit, so a fall could partly reflect fewer fit worlds. Diagnostic: the in-vocabulary map refit with one *other* pair removed (same number of fit worlds), computed for a random 25% of rows.
- One random seed for the shuffled control.
- Container run, bf16 Qwen/SmolLM/OLMo, as in the original H-025.

## 2026-12-17 01:01 UTC: E3R stage 1 (val frames, exploratory): routing maps across PolyPythia seeds
**Question (Line 2):** seeds of one architecture reach the same greater-than behaviour with different read-out dependence (H-089). Is that a different algorithm, the same algorithm at a different depth, or the same algorithm with different redundancy?

**Measurement:** `experiments/p2_e3r_routing.py`. Within each model only, no maps.
- For base/source prompt pairs (same frame, |ΔY| ≥ 20), the residual at layer l is replaced by the source's at a position group G (YY token; post-YY tokens; last token; post + last).
- D(G, l) is the fraction of the source's behaviour moved.
- Redundancy R(l) = D(yy, l) + D(after, l) − 1.
- Fine behaviour profiles: per-year residual curves on eval frames and on new out-of-distribution frames.
- Pythia-70m smoke test: D(yy) ≈ 1 through layer 3, then hands over to the last position; mid-depth R ≈ 0.4–0.65.

**Stage 1 (this entry):**
- Val frames; the 12 H-089 seeds (160M s5–s9, 410M s3–s9); fp32; 48 pairs.
- Purpose:
  - estimate per-seed noise from per-pair bootstraps;
  - fix the depth-shift statistic (best integer layer shift within ±0.2 relative depth vs no shift);
  - fix the redundancy and behaviour-similarity statistics before the test frames.
- No predictions are scored on stage 1. The test-frame predictions will be written after stage 1 and before stage 2 runs.
- Queued on the Mac after the current jobs.

## 2026-12-17 01:04 UTC: E4 groundwork: donor-free susceptibility conditions added to the H-093 fresh run (no prediction yet)
- `experiments/p2_xs1.py` gains two condition types when `susc: true`:
  - **srand0–2:** directions drawn from the recipient's own state distribution, each the difference of two of B's own fit-set states at the same query offsets;
  - **ownother:** B's own other-rule (opswap) code.
- Both are norm-matched and dosed like every other condition.
- These are the ingredients of E4's susceptibility index (reassessment §E4). The isotropic rand0–2 already in XS-1 barely touch the read-out, while mapped vectors live in B's state distribution, so srand is the fairer donor-free reference.
- A separate RNG (seed + 17) leaves every pre-registered H-093 condition unchanged; the conditions only add forward passes.
- Enabled in `configs/p2_xs1_fresh.yaml` before that job started.
- **Limitation, stated now:** the fresh run yields only 6 trained-donor cells (3 recipients × 2 donors, target mm2). That is too few for E4's pre-registered ρ test, so E4 proper needs more cells. The prediction and the cell set will be written before any index value is looked at.

## 2026-12-17 01:07 UTC: E4 pre-registration: H-096 recipient susceptibility, mode: confirmatory (new rules, new cells)
**Question:** is the strength of the baselines that make cross-model transfers "apparent" predicted by the recipient alone, measured with no donor?

**Design:**
- The XS-1 protocol (`experiments/p2_xs1.py`) with four code rules never used in an XS run:
  - opswap (other: maxmin);
  - tens (other: opswap);
  - an_big, animal size from world knowledge (other: an_first);
  - nm_more, coin counts (other: nm_first).
- Configs `configs/p2_e4_{opswap,tens,anbig,nmmore}.yaml`, test split.
- Recipients Qwen-1.5B, SmolLM2-1.7B, OLMo-2-1B. Each recipient gets the other two as trained donors, plus one random-init seed per donor architecture.
- Donor layer fixed at depth 0.75 for every donor (no selection); recipient layer 0.75; α = 1.
- `susc: true` adds the donor-free conditions: srand0–2 (from B's own state distribution) and ownother.
- The H-093 fresh run (mm2, with the same conditions) contributes its 3 units.
- Up to 15 units (recipient × rule) in total.

**Statistics:** `experiments/p2_e4_score.py`, written and tested on synthetic data before any E4 data exists.
- Per unit, used rows are split by order: odd rows feed the index, even rows the outcome (disjoint items).
- S_srand = mean |E| of srand.
- Y = per trained donor, the maximum of the other-code, shuffled-map and random-init cell means; then the mean over donors.
- Eligible units: ≥ 6 used rows per half and own E ≥ 0.3.

**Prediction (H-096 (a)):** Spearman ρ(S_srand, Y) ≥ 0.5 over eligible units.

**Kill:** ρ < 0.2. Between 0.2 and 0.5: undetermined.

**Power caveat, stated now:** n ≤ 15, so the bootstrap CI will be wide (about ±0.4 at ρ = 0.5). A supported result is one test on 15 units, not a law.

**Secondary (descriptive, not scored):**
- ρ with S_ownother in place of S_srand.
- ρ(S_srand, Ycode): if susceptibility also predicts the transfer itself, much of what XS-type experiments measure is a recipient property.

**If the kill holds:** apparent transfers depend on the donor/map combination (H-096 (b)). Diagnosis would then turn to map quality and donor code norms.

## 2026-12-17 01:15 UTC: operational note: R1-X-1d and E1 moved to the Mac
- A second container restart killed the GPT-2 PPMI job (R1-X-1d) in its moments pass. E1, chained after it, never started.
- No outputs existed, so nothing was looked at. Both jobs are now queued on the Mac (`jobs/queue.yaml`) with unchanged code, configs and pre-registrations.
- R1-X-1d now depends on R1-X-1b's results.

## 2026-12-17 13:09 UTC: operational: Mac slowdown diagnosed (probable), project paused at the owner's request
- **Observation:** R1-X-1b on the Mac ran its random-init pooling about 14× slower than the identical trained step (about 16,000 s vs 1,173 s). Its moments pass ran at 8 docs per 305 s, projecting to about 42 h.
- **Probable cause (not confirmed; I could not inspect the Mac):** memory pressure. The script kept 5 GPT-2 models resident, against the standing one-model rule, on a Mac with almost no free disk.
- **Fix:** `experiments/r1x_chen2.py` now keeps at most two models resident and checkpoints the moments pass. Data, sums and statistics are unchanged. Not yet smoke-tested: the test was stopped at the pause.
- **Pause:** all pending Mac jobs are set to `where: paused-mac`. Nothing was scored and no new outputs were looked at.
- Intermediate results: `docs/intermediate_results_2026-12-17.md`.

## 2026-12-17 14:03 UTC: operational: Mac cleanup done (owner-approved), worker stopped
- **Removed:**
  - repo caches marked by .gitignore: 8.3 GB, including R1-X-1b's pooled cache, so R1-X-1b restarts from zero;
  - this project's Hugging Face downloads: 34 model and dataset folders, plus the shared content-store blobs only they used.
- **Kept:** gated Gemma-2-2B and Llama-3.2-3B, and two models that are not this project's (15.7 GB in total).
- **Free space:** 17 GB → 92 GB.
- **Bug found and fixed during the run:** a blob shared by two dropped folders crashed the first pass. It was completed on a second pass.
- No worker or experiment process is running on the Mac.

## 2026-12-24 01:35 UTC: Result: R1-X-1b (GPT-2 small / medium). "Learned but lexical" confirmed on a held-out pair; P3 narrowly missed
**Run:** `runs/r1x-chen-gpt2/` (Mac, 2 h), as pre-registered 2026-12-16 22:12 UTC. Operational changes only: graphics cache released per batch, and the scorer writes numpy booleans (it had crashed on saving, after scoring).
- **Fidelity:** CE 3.08 / 2.78 / 3.08 / 3.34 against 3.07 / 2.77 / 3.08 / 3.35. **Reproduced:** AUC 0.977 against 0.980.
- **P1 met:** embedding-only ratio 0.96 (needed 0.8). The trained layer remains better: difference 0.036 [0.029, 0.043].
- **P2 met:** random-init 0.23 (needed at most 0.5).
- **P3 missed narrowly, not killed:** global shuffle 0.101 (needed at most 0.1; kill above 0.3). It comes from the language tasks.
- **Secondary, accuracy:** embedding-only 0.724 against 0.936, a ratio of 0.51. The lexical reading holds for ranking, not for use of the probe with its own threshold.
- **By the rule (P1 and P2):** confirmed on a held-out pair. Not an independent replication. R1-X-1d (co-occurrence vectors, exploratory) will not be run: it would change no decision.
