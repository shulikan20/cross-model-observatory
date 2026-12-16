# Intermediate results: R1, 16 December 2026 (late evening UTC)

This is a snapshot, not a final report. The FINDINGS.md entries named below hold the details, the predictions written in advance and the run folders.

Labels:
- **Result:** pre-registered.
- **Exploratory:** run after a look at the data, or without a preset prediction.
- **Post hoc:** an idea that came from looking at the data. It still needs a fresh test.

## The main pattern

Both published cross-model transfer claims tested so far reproduce in their own terms, and both largely disappear under proper baselines.
- At this level, what models share looks like word identity and word statistics.
- It does not look like a deeper learned structure.
- Our own cross-family rule-code transfers mostly fail the specificity test too.

## 1. Chen et al. (2506.06609): probe transfer between Pythia-70m-dd (layer 3) and Pythia-160m-dd (layer 4)

**Reproduction.**
- The stitch's language-model loss matches the paper's Table 1.
- Transfer accuracy is 0.868, against 0.934 for the 160m model's own probe. That misses the preset margin (within 0.05) by 0.016, so the verdict stays "failed reproduction, narrowly".
- Diagnosis: a pure threshold shift. AUC is within 0.02 on every task.

**Baselines.** Exploratory; the PPMI row was pre-registered. Each number is the share of the trained effect, by AUC.

| donor in place of the trained 160m | AUC share |
|---|---|
| trained 160m layer 4 | 1.00 |
| the 160m's embedding layer only | 0.98 |
| **static PPMI-SVD word vectors, no network** (new) | **0.94** |
| within-batch shuffle (leaky control) | 0.86 |
| random-init 160m (3 seeds) | 0.35 |
| global shuffle | ≤ 0 |

**Reading.**
- On these 16 tasks (topic, profession, product category, sentiment, language), probe transfer cannot tell a shared learned representation from shared word statistics.
- PPMI trails trained mostly on sentiment (AUC 0.80 vs 0.92).
- Decision D-057: any pooled-state transfer claim must now report this corpus-statistics baseline.

## 2. Oozeer et al. (2503.04429): backdoor steering transfer, Qwen2.5 0.5B → 1.5B

**Reproduction.** Trigger rate 1.00, own steering 0.82, transfer 0.976 (paper: 1.0 / 0.82 / 1.0).

**Baselines** (rate of backdoor removed, 163 steerable rows):

| condition | removal rate |
|---|---|
| transfer | 0.99 |
| norm-matched noise | 0.82 |
| random-init source | 0.88 |
| pure 5× scaling of the clean trigger | 0.09 |
| mapped clean trigger | 0.10 |

**Class:** apparent. H-094 is refuted as a specificity claim. The map does carry which trigger was present, which is a real positive.

## 3. Our own codes across families (OLMo-2-1B, SmolLM2-1.7B, Qwen2.5-1.5B)

**XS-1, size code (Result):** H-092 is refuted.
- Robustly specific in 1/6 cells.
- The trained model beats the random-init floor almost everywhere, but a different rule's code moves the read-out too.

**XS-2, position code (Result):** H-095 is refuted; 3/6 cells are "apparent".

**Common cause:** Qwen's read-out responds to almost any mapped direction (diagnosis run).

**Post hoc, H-093:** OLMo ↔ SmolLM size transfer looks specific (3 of 4 cells). A fresh-items test is queued.

## 4. bf16 precision audits (D-054)

- bf16 damages small Pythia models, but only in deep layers (per-layer error ≤ 1.2% early, 13–14% in layers 9–11).
- All three affected results were re-run in fp32:
  - **V-1:** survives.
  - **R4:** identical.
  - **H-089:** unchanged. Within-size ρ is −0.10 and 0.09 (kill line 0.5); the read-out spread is 0.32–0.99.
- H-089 therefore stands: "same behaviour, different internal route across training seeds".

## Pending

- **R1-X-1b:** Chen et al. on GPT-2 small → medium (confirmatory; running on the Mac).
- **R1-X-1d:** the PPMI baseline for GPT-2 (running in the container). Prediction: share ≥ 0.8.
- **H-093:** fresh-items test (queued on the Mac).

If GPT-2 shows the same picture, the lexical explanation becomes the default for pooled transfer claims.
