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
