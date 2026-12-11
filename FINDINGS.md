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
