# Cross-Model Representation Lab — Report

*Milestone: M1 complete (2026-12-12 12:00 UTC). B5 complete. B1 done (negative); B2 done (text voting wins); B3 done (subject state carries identity, not in-context facts); B4 done (text ≫ latent); M1-X running. M1-X on hold for your review. B6 needs cloud budget.*

Labels: **Result** = pre-registered and run once on test. **Observation** = measured but not pre-registered, or val only. **Hypothesis** = explanation not yet tested.
CIs are 95% bootstraps clustered by subject unless stated. Details are in FINDINGS.md (dated, never edited) and DECISIONS.md.

---

## 1. What is established

### M1 — Plato's Key reproduces at 1–3B scale (Result)

**Setup:**
- Models: Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-0425-1B, Qwen2.5-3B, giving 12 ordered pairs.
- Data: CounterFact true facts (13 relations with all-model recall).
- Method: the donor's subject last-token state is mapped by rotation + scale and patched into the recipient at prefill.
- Layers were chosen on val; test ran once, with 446–496 swaps per pair.

| donor→recipient | transfer [CI] | self-swap [CI] | ratio [CI] | best control |
|---|---|---|---|---|
| olmo1b→qwen1.5b | 0.507 [0.461, 0.553] | 0.496 [0.449, 0.542] | 1.02 [0.94, 1.11] | 0.033 |
| olmo1b→qwen3b | 0.475 [0.429, 0.522] | 0.518 [0.472, 0.564] | 0.92 [0.84, 1.00] | 0.054 |
| olmo1b→smollm1.7b | 0.535 [0.490, 0.580] | 0.524 [0.478, 0.569] | 1.02 [0.94, 1.11] | 0.034 |
| qwen1.5b→olmo1b | 0.473 [0.427, 0.521] | 0.491 [0.444, 0.537] | 0.96 [0.90, 1.04] | 0.027 |
| qwen1.5b→qwen3b | 0.518 [0.475, 0.563] | 0.583 [0.540, 0.626] | 0.89 [0.83, 0.96] | 0.052 |
| qwen1.5b→smollm1.7b | 0.528 [0.482, 0.573] | 0.591 [0.546, 0.635] | 0.89 [0.83, 0.96] | 0.032 |
| qwen3b→olmo1b | 0.529 [0.481, 0.577] | 0.478 [0.430, 0.524] | 1.11 [1.02, 1.21] | 0.049 |
| qwen3b→qwen1.5b | 0.472 [0.428, 0.516] | 0.514 [0.471, 0.558] | 0.92 [0.85, 1.00] | 0.038 |
| qwen3b→smollm1.7b | 0.510 [0.463, 0.555] | 0.536 [0.490, 0.580] | 0.95 [0.87, 1.04] | 0.026 |
| smollm1.7b→olmo1b | 0.573 [0.529, 0.618] | 0.480 [0.433, 0.526] | 1.19 [1.09, 1.31] | 0.025 |
| smollm1.7b→qwen1.5b | 0.468 [0.423, 0.514] | 0.498 [0.453, 0.542] | 0.94 [0.85, 1.04] | 0.032 |
| smollm1.7b→qwen3b | 0.518 [0.472, 0.565] | 0.564 [0.519, 0.609] | 0.92 [0.85, 1.00] | 0.024 |

**Summary against the paper:**

| | this lab (median of 12) | paper |
|---|---|---|
| transfer | 0.514 | 0.41 |
| self-swap | 0.516 | 0.55 |
| transfer / self-swap | 0.95 (range 0.89–1.19) | 0.73 (0.60–0.93) |
| best control per pair | ≤ 0.054 (median 0.033) | ≤ 0.022 |
| majority-answer chance | 0.14–0.18 | — |
| PCA-256 fraction of full transfer | 1.00 | 0.74 |
| chain (A→C→B) / direct | 0.97 (min 0.89) | 0.99 |
| transfer at mKNN-chosen layers | 0.24 (0.47 of val-chosen) | 0.045 |

**What the controls mean:**
- The controls are random rotation, shuffled-pair fit, unmapped, mean key, and no patch (0.000).
- Every control is 2.5–7× below the majority-answer baseline. That baseline always answers the relation's most frequent answer.
- Transfer exceeds the best control in 12/12 pairs. The CI lower bounds of the difference are 0.38–0.50.

**Verdict:** the effect reproduces. Our ratio and PCA retention are higher than the paper's, and our controls are slightly higher.

**Pre-registered predictions:** 6 hit, 4 missed, 1 partly hit.

| # | prediction | test outcome | verdict |
|---|---|---|---|
| 1 | Recall 25–45% | 0.29–0.34 | hit |
| 2 | Median self-swap 40–65% | 0.516 | hit |
| 3a | Median ratio 0.55–0.90 | 0.95 | miss (higher) |
| 3b | Transfer above every control in every pair | 12/12 | hit |
| 4a | Best control ≤ 5% in every pair | 0.052 and 0.054 in 2 pairs | miss (narrowly) |
| 4b | mean_key is the highest control | 1/12 pairs | miss |
| 5 | Recipient depth 15–45% | 10/12 pairs | partial |
| 6 | Within-family pairs not better | 0.90 vs 0.96 | hit |
| 7 | PCA256 keeps 55–90% | 1.00 | miss (higher) |
| 8 | Chains ≥ 0.85 | 0.97 | hit |
| 9 | mKNN layers ≤ 50% | median 0.47 | hit on the median only (5/12 pairs above 0.5) |

**Observation:**
- Transfer beats self-swap in 4 pairs. All four use deep donor layers into shallow recipient layers (OLMo recipient at layers 5–7).
- Val ratios (median 0.98) closely track test ratios (0.95), so the val layer choice did not overfit badly.

**Hypothesis (gaps vs paper):**
- In small, shallow models the recipient layer chosen for transfer receives a state with little left to reconcile. That would give a higher ratio and a low-dimensional signal: 64 PCs already keep 0.76 of transfer, 128 keep 0.89.
- Higher controls follow from frequent answers in the swap targets.
- Neither is tested.

### B5 — Portable draft heads, Qwen2.5-1.5B ↔ 3B (Result)

**Result:**
- A linear next-token head trained on one model's layer can be used by its sibling after a Procrustes rotation. It keeps **0.93–0.95** of the sibling's own head's agreement, at every depth and in both directions.
- At 0.75 depth the own head reaches 0.40 / 0.44 and the portable head 0.37 / 0.41.
- Random rotation scores 0.03–0.04, below unigram (0.077). The full small model as drafter scores 0.72.
- Prediction misses: shallow heads were better than predicted, and ridge maps were not better than Procrustes.
- Caveats:
  - Token-level CIs are too narrow.
  - This was tested within one family only.
  - As a drafter the head is weak, so any speed-up rests on cost per draft, not on acceptance.

### Engineering (Observation)
- Runs are now restart-safe: per-batch checkpoints, atomic writes, and an idempotent queue (D-015). A container restart costs at most one batch.
- An SVD non-convergence on one control crashed the sweep. A LAPACK fallback fixes it, and a unit test covers it (D-016).

---

## 2. What failed or had to be fixed
All failures are logged in FINDINGS.md.

**M1:**
- v1: template ambiguity picked the wrong relations.
- v2: attention-sink outlier keys (norm about 12,000) broke Procrustes.
- v3: an `<|endoftext|>` prefix broke Qwen2.5-3B.
- Each was found by controls or sanity checks and fixed at the cause (D-011, D-012b).

**B5 smoke run:**
- The same sink-token problem appeared.
- A too-small ridge alpha made own-model heads worse than unigram (D-014).

**B1 (val):**
- The pre-registered Procrustes "shared/specific" split explains about 0 variance (R² −0.13 to 0.13).
- A ridge decomposition was added before test. The Procrustes version is still reported.

**B2 (val):**
- The pre-registered "controls < 0.05" criterion is wrong for that design: the recipient's own prompt still names the subject, so controls reach 0.10–0.14.
- The effect is now reported as donor minus best control.

**Lost time:** one container restart (sweep resumed from cache) and the SVD crash (about 2 h).

---

## 3. What is uncertain
- **Whether our higher ratio is a scale effect or a method difference.** We used one template per relation, all-model recall filtering, and prefix-match scoring. The paper's exact layer-selection protocol may differ. The test that would settle it is the same pipeline on a 7B pair (cloud).
- **Knowledge vs identity:** does a transferred state carry the donor's *retrieved fact*, or only *which subject* it is?
  - Val debug, one pair: on facts only the donor knows, deep-layer transfer is 0.30 vs 0.14 for self-swap. That hints at knowledge.
  - It is one pair, on val. This is M1-X, on hold, see §4.
- Similarity ≠ function: none of the above shows the recipient *uses* the donor's knowledge in reasoning. It only shows the recipient's next tokens.

---

## 4. What's next

| item | status | ETA |
|---|---|---|
| **M1-X** knowledge vs identity | **On hold.** Plan for your review: `docs/m1x_plan.md` (6 options, runtime 2.5–8 h) | after your reply |
| **B1** shared/specific → error probes | **done, negative (Result):** the B-specific remainder predicts B's errors *worse* than the shared part in 12/12 pairs (median ΔAUROC −0.08, CI < 0 in 9/12), no better than the relation prior. B's last-token state is the best error probe (AUROC 0.76–0.82). | done 12:21 |
| **B2** pool vs voting | **done (Result):** text majority vote of 4 models 0.46 beats pooled-state patching (0.40–0.43) and the best single model (0.42); text disagreement detects errors better (AUROC 0.67–0.71 vs 0.58–0.62). Pooled states repair 0.26–0.39 of donor-known misses (+0.18–0.29 over control) but no better than the best single donor. | done 13:19 |
| **B3** in-context knowledge transfer | **done (Result):** an in-context fact does not travel on the subject state: counterfactual/invented transfer 0.00–0.08 (median 0.015 above the no-context baseline), even within one model (≤ 0.04). Small leak only with OLMo as donor (deepest donor layer) — a phase-2 lead. | done 14:01 |
| **B4** latent vs text | **done (Result):** a 1-token text hint (≈ 33 bits) fixes 0.74–0.85 of recipient misses; latent messages at the same bits are at control level (0.12–0.20), and even the full state gives only 0.30–0.45. Wrong hints are copied 33–62% of the time, and override known facts up to 47%. | done 14:32 |
| **B6** consensus-space LET | **needs cloud budget**; see `docs/b6_proposal.md` | — |

**B6 cost estimate:**
- Full run: about 430 H100-hours, ≈ **$1,200–2,100** on-demand. That is a 400M student on 10B tokens, 4 arms × 2 seeds.
- A 100M / 2B-token pilot: ≈ 25 H100-hours, ≈ **$70–120**.
- Nothing is spent without your approval.

**Mapping to the four goals:**
- Model-to-model communication (goal 3): M1 shows that a ~128-dim rotated state carries a subject between unrelated 1–3B models nearly as well as the model's own state. B4 will say whether that beats plain text, and val suggests it does not.
- Faster inference (goal 2): B5 shows draft heads are portable within a family at about 6% loss.
- Reliability (goal 4): B1 and B2 are next.
- Faster training (goal 1): only B6, which needs cloud.
