# Preliminary results and plans: next phase, first round

*2026-12-15, ~01:15 UTC. Covers work done after your "Strategic adjustments" message (D-041).*

**Labels used:**
- **Result**: a pre-registered criterion was scored.
- **Observation**: seen, not pre-registered.
- **Hypothesis**: a proposed reading.

Every confirmation here is "confirmed on held-out" (one look) and **not** an independent replication. All models are ≤ 3B parameters.

Full entries are in `FINDINGS.md` (14–15 Dec); the plan is in `docs/next_phase_picture.md`.

---

## 0. Your adjustments: what was done with them (D-041)

| # | adjustment | status |
|---|---|---|
| 1 | Provisional headline with exact counts | Done. `next_phase_picture.md` now says only that related functions sit in different component/depth arrangements *in the cells tested*. SC-2: 5/8 eligible cells by the pre-registered text (6/8 by the scorer; discrepancy flagged), 2 of 3 eligible families. SC-3: Qwen only, after two post-look amendments. Function equivalence is not yet shown. |
| 2 | Geometry recalibration first (Gröger et al.) | **Done** (§1). |
| 3 | Rule-content factorial before any atlas | **Under way** (§2). |
| 4 | Competence-controlled necessity + sufficiency | Built into the plan. RF-1 already shows why it matters: competence decided what could be tested. |
| 5 | Decomposition as a pilot | In the plan (step 4); not started. |
| 6 | COM-1 against Ramesh & Li | **Run** (§3); OLMo is still finishing. |
| 7 | Optional error probing (Sun et al.) | In the plan (step 6). Note: SM-1 (Phase 2) already separated observer / interpreter / self-monitor on one task. |
| 8 | Revised reorganisation criteria | Done. Functional, representational and causal novelty are reported separately. Out-of-span is a sufficient sign, not a necessary condition. Persistence is split into parameter change, external memory and retained state. |

Not started, as asked: large-scale training, crosscoder/USAE, 7–8B scaling.

---

## 1. Geometry recalibration (GC-1 / GC-1b): which vision–language claims survive

**Method:**
- Permutation null-calibration (Gröger et al., ICML 2026): calibrated score, right-tail p, Holm correction.
- Layer-max with the same permutations applied at every layer.
- Global (CKA), local (mutual-kNN, k = 1/3/5/10) and non-bijective (many images → one word) measures.
- Same-modality ceilings (LM↔LM, vision↔vision).
- Pre-registered survival rules.
- This is an **audit** of test data already seen once, so it can downgrade a claim but not upgrade one.

| claim | verdict | key numbers |
|---|---|---|
| **H-027**: image-only vision models share object-class geometry with LMs | **Survives** on every measure | Holm 10/10 cells on RSA, partial RSA, CKA, mKNN, many-to-one; both splits |
| **H-028**: flags share little; CLIP recovers more | **Survives** | flags 0.08 vs objects 0.38 (calibrated); CLIP 0.17–0.20 vs image-only 0.06 |
| **H-056** (refuted): convention vs nature | **Refutation stands** | Local measures show no group difference, consistent with the "spread" explanation |
| **H-033**: spatial relation kinds shared vision ↔ LM | **Does not survive → downgraded to *alive*** | Holm 1/16 (confirm), 7/16 (explore). But every cell beats the null uncorrected (p 0.002–0.026), and calibrated effect 0.42–0.46 ≫ floors (≤ 0.08) |

**Observations:**
- **Raw CKA was the inflated metric.** With 40 items, random pairings already reach CKA ≈ 0.6. Calibrated, the effect is still significant.
- **Size relative to ceiling.** Cross-modal agreement is about **half** the agreement between two LMs, or between two vision models, on the same items (0.41–0.57 for objects, 0.44 for relations).
- **Unlike Gröger et al.,** global agreement did *not* collapse relative to local here (likely because of small n and the ceiling normalisation).
- **H-033 diagnosis:** insufficient sensitivity, not absence of structure.
  - With only 8 relations, many relabellings preserve the layout structure, so the null's 95th percentile is ≈ 0.72, not 0.5.
  - The original "chance 0.5" was the wrong reference.
  - A design with ≥ 16 relation kinds would settle it.

---

## 2. Rule-content factorial (RF-1, RF-1b, H-069, H-070): what does the rule code track?

The method follows Todd et al.: a code averaged over contexts is transplanted into rules that differ in one factor at a time.

| factor | test | outcome |
|---|---|---|
| **Output space vs function** | "first → second" code into max/min rules (same output set: one of the operands) | **H-070 confirmed on held-out items:** 3/3 eligible models, 2 families; OLMo ineligible. The first/second code acts by **operand position** (moves max→min where a > b, away from min where a < b; differences 0.71–0.84). The max/min code acts by **size** in first/second rules. |
| **Procedure vs function** | max/min worded as a procedure ("a + b minus the smaller of a and b", "a + b − min(a, b)", "a if a > b, else b", "b if a < b, else a") | **Inconclusive (competence).** Small models can't follow procedures whose concept or comparison word is reversed; only Qwen-3B passes one. |
| **Asymmetry** (Qwen, 3 cells) | max/min code → procedural rule 0.98–2.7; procedural code → max/min 0.03–0.20 | **H-069 ("private components") refuted** (1/3 cells). A dose-response test showed the procedural rule is just far more *sensitive* to the shared direction: its code acts mostly along the max/min direction, which is small in norm but enough for a sensitive target. |
| **Interpretation** | Observation | Every model follows "first/second" better when a < b. SmolLM and OLMo partly read it as "smaller/larger", a misreading. |

**Reading (hypothesis).** The codes are **function-specific, not output-space codes**: two near-orthogonal codes carry different selection functions, and both act through a shared "which operand is emitted" stage. Whether they track *function* or *procedure* is still open.

**Method lesson for the causal comparison** (your point 4): single-dose transfer ratios confound "same direction" with "target sensitivity". Matched-function comparisons need dose-response curves.

---

## 3. COM-2: latent channel in Ramesh & Li's form

**Design:**
- The sender's sentence-final state is written into the receiver at its **last token** (their design) or at its context's **sentence end** (role-matched).
- Combination: **replacement** or **mean**.
- Depth: 0.25, 0.5 or 0.75.
- Senders: **self**, **same family** (Qwen-0.5B → 1.5B) and **cross family**, via ridge maps.
- Controls: wrong-attribute state, norm-matched noise, and text channels.

| receiver | one word of text | best latent (own state) | best cross-model | noise |
|---|---|---|---|---|
| Qwen-1.5B | 0.98 | **0.11** | ≤ 0.08 | ≤ 0 |
| SmolLM-1.7B | 1.01 | **0.12** | ≤ 0.12 | ≤ 0 |
| OLMo-1B | 1.02 | **≤ 0** | ≤ 0 | ≤ 0 |

(Info scale: 0 = no information, 1 = as good as the full sentence in text.)

**Preliminary reading.** Writing where Ramesh & Li write does not rescue the latent channel on this task. Even the receiver's *own* state carries almost nothing, and replacement vs mean makes no difference. So COM-1's null was **not** just a position effect.

**Caveats:**
- **Task.** Ours is a single discrete attribute read from one state; Ramesh & Li use reasoning tasks with larger models.
- **Their exact layer pairing.** Sender layer k → receiver layer j ≠ k was run once as COM-2b (2026-12-15): negative (best self info 0.11 / 0.05 vs 0.25 needed; OLMo stopped once the verdict was fixed). This line of work has stopped.
- Not a refutation of their claim, only a negative result for this task and these models.

---

## 4. Hypothesis board changes

- **New:** H-069 (refuted, same night), H-070 (confirmed on held-out).
- **Downgraded:** H-033, from confirmed on held-out to alive.
- **Unchanged after audit:** H-027 and H-028 (confirmed on held-out); H-056 (refuted).

---

## 5. Plans (revised order, D-041)

1. **Geometry recalibration**: done. The open follow-up is a relations design with ≥ 16 kinds (H-033).
2. **Rule-content factorial**: continue.
   - (a) Finish procedure vs function with procedural wordings that small models *can* compute (competence screen first, without reversing the concept word in a way they fail on), or use Qwen-3B plus larger ungated Qwen sizes.
   - (b) Dose-response curves for every cross-transfer.
3. **Competence-controlled causal comparison**: only on function pairs shown equivalent in 2. Necessity + sufficiency, with dose curves.
4. **Shared/specific decomposition pilot**: reliability and held-out relevance of residuals on 3–4 LMs from cache.
5. ~~COM-2 completion~~ done: OLMo row filled; COM-2b cross-depth negative; question closed.
6. *Optional:* supervised error probing (Sun et al.), building on SM-1.
7. Seeds over training (PolyPythia).
8. Reorganisation (design review first; may need GPU, which is on the ask-list; nothing requested).

**Ask-list:** unchanged. Nothing needs money or your accounts right now.
