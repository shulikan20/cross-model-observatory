# Milestone 1: Plato's Key replication plan (small scale)

Status: **draft for review. No experiment code is written yet.**
Date: 2026-12-11

Every statement is labelled **[Obs]** (Observation: what the source says, or what I measured), **[Hyp]** (Hypothesis) or **[Dec]** (a design decision proposed here and open to change).

---

## 1. What the source gives us

Source: Cheng, Liu, Yau, Ré, "Plato's Key", Hazy Research blog, 2026-11-25. https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key

- **[Obs] No code or data release.** The page links no GitHub repository and no dataset. The only contact given is the first author's email. A web search found no release either. The search did turn up one independent CPU-scale re-run (dev.to, "Two LLMs Can Trade a Fact With One Rotation…"). It used CounterFact and models from 360M to 1.5B. It is not peer-reviewed, but it reports two pitfalls that I adopt as safeguards (§4.3).
- The post is a blog summary. Several details needed for an exact replication are **not stated**. Those are marked "not stated" below, and §5 gives my choice for each.

### 1.1 Their procedure

| Item | What the post says |
|---|---|
| Models | 12 **base** LLMs, 8 families, 1.5B–27B (Llama-3.1-8B, Llama-3.2-3B, Mistral-7B, Falcon3-7B, Gemma-2-9B/27B, Qwen2.5-1.5B/7B/14B, DeepSeek-7B, GLM-4-9B, Granite-3.1-2B). 20 donor→recipient pairs. |
| Data | 8,800 facts (subject, answer) under 16 relations, "such as capitals and authors". Dataset name, source and relation list: **not stated**. |
| Fact filter | Per pair, only facts **both** models recall on their own. How "recall" is decided: **not stated**. |
| Split | **By subject** into train / val / test. Ratios: **not stated**. The map is fit on "< 5,000" training facts. |
| Prompt | Example: "The capital of Germany is" → "Berlin". Other templates: **not stated**. |
| Token | Hidden state at the **last subject token**, called the "key". |
| Layers | A donor layer ℓA and a recipient layer ℓB are chosen per pair to **maximise validation transfer accuracy**. Grid: **not stated**. Transfer peaks at **22–38 % of depth**. mKNN similarity peaks within the first 5 % of depth, and choosing layers by mKNN gives only 4.5 % transfer. |
| Map | ẑ_B = μ_B + s·R(z_A − μ_A). R is the orthogonal Procrustes solution on centred keys (R = UVᵀ from the SVD of Z̃_B Z̃_Aᵀ; semi-orthogonal when widths differ). s is one global scale that matches the overall spread, i.e. a ratio of Frobenius norms of the centred matrices. A least-squares scale "never significantly improves" results. |
| Patch | Replace **one** hidden state: the recipient's key at "Germany", layer ℓB, with the mapped donor key for "France". Everything else is left alone. |
| Self-swap | The recipient's **own** key for "France" at layer ℓB, put in place of its key for "Germany". |
| Score | "Transfer accuracy" = % of swaps after which the recipient **generates the donor's answer**. Matching rule (exact string, first token, decoding length): **not stated**. |
| Controls | Random rotation and shuffled rotation (fit on shuffled pairs), out of 11 controls in total. Exact definitions: **not stated**. |

### 1.2 Their numbers (the targets)

| Quantity | Reported |
|---|---|
| Rotated transfer, median over 20 pairs | **41 %** (range 34–46 %) |
| Self-swap, median | **55 %** (range 44–65 %) |
| Transfer / self-swap | median **73 %** (range 60–93 %). Cross-family 75 %, within-family 69 %. |
| Best control per pair | **0.6–2.2 %** |
| PCA truncation (fraction of full-rotation accuracy kept) | 16 PCs 4 %, 64 PCs 35 %, 256 PCs **74 %**, 1,024 PCs 90 % |
| Chained maps A→B→C vs direct | median **99 %** (40/47 ≥ 95 %, none < 92 %) |
| Dark memories | 267 of 1,463 recovered (**18 %**). Controls ≤ 1.1 %. |
| Wasserstein Procrustes (unpaired fit) | 87 % of rotation accuracy |

- **[Obs] Their smallest pairs** are Qwen2.5-1.5B as recipient from 7B/14B (self-swap 63 %, transfer 39/38 %) and Qwen2.5-1.5B → 7B (65/43). No published pair matches any pair we can run, so **we compare against the distribution (median, range, ratio), not pair by pair.**

---

## 2. Dataset

**[Dec] Use CounterFact** (Meng et al. 2022, ROME), `true` facts only. The counterfactual targets are ignored.

- **[Obs]** Downloaded from `rome.baulab.info/data/dsets/counterfact.json`: 21,919 records and 34 Wikidata relations. Each record has a subject, one prompt template that ends right before the answer, and `target_true`.
- Why CounterFact rather than Hernandez et al. 2024:
  - It has 500–950 facts per relation, against tens per relation in Hernandez. The paper needs ~550 facts per relation (8,800 / 16).
  - Its prompts already end at the answer slot.
  - The independent re-run used it, which gives a second reference point.
  - Hernandez can be added later as a robustness check.
- **[Obs] Answer diversity varies a lot**, and this matters for controls. With few distinct answers, a broken key that falls back on a common answer matches the donor's answer by chance. The dev.to re-run got controls of 6–9 % for this reason. Examples: P30 continent has 5 distinct answers and 74 % "Antarctica". P103 native language has 64 % "French". P136 genre has 60 % "jazz".
- **[Dec] Relation selection rule**, applied before any transfer is measured:
  1. Drop relations whose most common answer covers > 35 % of facts, or that have < 15 distinct answers.
  2. Of the rest, keep the 16 with the most facts that **all three models recall** (pilot recall pass only).

  Likely candidates: P17 country, P27 citizenship, P495 country of origin, P19 birthplace, P20 death place, P937 work location, P740 formation location, P159 HQ, P36 capital, P176 manufacturer, P178 developer, P127 owned by, P364 original language, P1412 languages spoken, P37 official language, P106 occupation, P101 field, P449 network.
- **[Dec] Leak filter** (from the dev.to pitfall). Drop any fact whose answer string appears in the subject or prompt, e.g. "Ferrari F40 → Ferrari", "Apple A5 → Apple", "iPad". Recall of those is copying, not lookup.
- **[Dec] Deduplicate** by (relation, subject). Make the split **by subject string** across all relations, so no subject's key appears in both train and test. Ratio 60 / 20 / 20 train / val / test, seed fixed in config.
- Dataset version: the file's SHA-256 is recorded in `config.yaml`. The processed fact table is saved as `data/facts_v1.jsonl`, with its own hash.

---

## 3. Models

**[Dec]** All are base models and ungated. One model is loaded at a time, in bf16, on MPS.

| Model | Revision (HF sha) | Params | Layers | d_model | Weights bf16 | Role |
|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B | `8faed761d45a263340a0528343f099c05c9a4323` | 1.54 B | 28 | 1536 | ~3.1 GB | Also in the paper's pool, which gives an anchor |
| HuggingFaceTB/SmolLM2-1.7B | `effd688a12921b4cc83e3312b6feb579f70f9c71` | 1.71 B | 24 | 2048 | ~3.4 GB | Different family and data |
| allenai/OLMo-2-0425-1B | `a1847dff35000b4271fa70afc5db10fd29fedbdf` | 1.48 B | 16 | 2048 | ~3.0 GB (stored fp32, cast to bf16 at load) | Open data and checkpoints, for later milestones |

- **Memory, per loaded model:** weights ~3–3.5 GB. Forward activations for a batch of 64 prompts of ≤ 32 tokens stay well under 1 GB. Peak is ≈ 5 GB, so 18 GB unified memory leaves a lot of headroom.
- **Activation cache** (fp16, every layer incl. embeddings, last-subject-token only, ~9k facts):
  - Qwen: 29 × 1536 × 2 B × 9k ≈ 0.8 GB
  - SmolLM2: 25 × 2048 × 2 B × 9k ≈ 0.9 GB
  - OLMo-2: 17 × 2048 × 2 B × 9k ≈ 0.6 GB
  - Total ≈ 2.3 GB on disk. Alignment fitting loads two layers at a time.
- **Pairs:** 3 models give **6 ordered pairs** (both directions). Chains: 6 ordered triples.
- **[Obs] Size caveat.** OLMo-2-1B is below the ~1.7B threshold Agarwal 2026 reports for steering transfer. The dev.to re-run nevertheless found rotation transfer at 360M (68–93 % of self-swap). **[Hyp]** Our ratios will sit in or slightly below the published 60–93 % range, and absolute accuracies will be lower, because small models recall fewer facts and self-swap may differ.
- Optional upgrades, if you want them and have gated access approved:
  - Llama-3.2-3B (3.2 B, ~6.4 GB bf16). It is in the paper's pool.
  - Gemma-2-2B (2.6 B, ~5.2 GB).
  - Qwen2.5-3B (ungated, 36 layers, d = 2048, ~6.2 GB) as a within-family partner.

  All fit with one model loaded at a time. Qwen2.5-7B (~15 GB bf16) does **not** fit comfortably and is excluded.

---

## 4. Procedure, as I will implement it

### 4.1 Recall filter (per model)
- **[Dec]** Greedy-decode up to 8 new tokens after the CounterFact prompt.
- A fact is **recalled** if the normalised continuation (strip leading whitespace, case-fold, strip a leading "the ") starts with the normalised answer, matched at a word boundary.
- The same rule scores swaps, so "recall" and "transfer" mean the same thing.
- I also log the first-answer-token log-prob as a secondary, threshold-free metric.

### 4.2 Extraction
- For each fact, find the last subject token by aligning tokenizer offsets to the subject's character span. Each tokenizer is handled separately, and a unit test checks this.
- Cache `hidden_states[ℓ][last_subj_pos]` for all ℓ (index 0 = embeddings) as `.safetensors`, together with the token index, tokenizer, model revision and fact ids.
- Every later step reads from this cache. Patching needs only the recipient loaded.

### 4.3 Swap construction
- Each test fact S (prompt "…Germany…", recipient) is paired with a source fact S′ of the **same relation** with a **different answer**, which both models recall. Pairing is a seeded random derangement within the relation.
- The **same (S, S′) list** is used for every condition, so conditions are paired and CIs can be paired too.
- Leak and prompt-copy safeguard: S′'s answer must not appear in S's prompt.

### 4.4 Map fitting (per pair, per (ℓA, ℓB))
- Use train facts that both models recall, with all relations pooled into **one global map**, as in the paper.
- μ_A, μ_B are train means. Then compute R by SVD (semi-orthogonal when widths differ, e.g. 1536 ↔ 2048) and s = ‖Z̃_B‖_F / ‖Z̃_A‖_F.
- **[Obs]** The post's rendering of s is garbled. The ratio above is the one that "matches the recipient's spread". A least-squares-scale variant is reported as a secondary check.
- Computed in float64 with numpy. Fitting is cheap.

### 4.5 Patching
- A forward hook on decoder block ℓB (or the embedding output when ℓB = 0) overwrites the residual stream at position `last_subj_pos` with the given vector. It does so **only during the prompt (prefill) pass**.
- Generation then continues from the patched KV cache. This matches "swap a single hidden state".
- The hook runs in bf16. The vector is cast from float64 at the last step.

### 4.6 Conditions (identical swap list)
| Condition | Vector placed at (S, ℓB) |
|---|---|
| **no-patch** | nothing. Gives the rate at which the recipient already says S′'s answer (≈ 0 by construction). |
| **self-swap** | recipient's own key for S′ at ℓB |
| **transfer** | μ_B + s·R(z_A(S′) − μ_A) |
| ctrl: **random rotation** | same formula, R = random (semi-)orthogonal (Haar, seeded) |
| ctrl: **shuffled fit** | Procrustes fit on train pairs with the donor rows permuted |
| ctrl: **unmapped donor** | μ_B + s·(z_A(S′) − μ_A), padded or truncated to d_B when widths differ (identity map) |
| ctrl: **mean key** | μ_B (removes subject identity, tests the answer-prior fallback) |

All the "ctrl" rows should be ≈ chance. **Stop criterion (from the brief):** if any control on the held-out set exceeds ~5 %, or self-swap is not clearly above every control, I stop and debug before reporting.

### 4.7 Layer selection
- **[Dec]** Coarse grid every 2 layers for Qwen (28 layers) and SmolLM2 (24), and every layer for OLMo-2 (16), on both axes.
- Score with validation swaps, capped at ~300 per pair for speed, then refine ±2 around the best cell.
- ℓA and ℓB are chosen **only on validation transfer**. Self-swap and controls are reported at that same ℓB.
- I also report each model's best self-swap layer separately.
- The full val grid (transfer and self-swap heatmaps) is saved, so the 22–38 % depth peak can be checked directly.
- Secondary: layers picked by max **mKNN** on train keys, to test the "mKNN picks wrong layers" claim. This is cheap and reuses the cache.

### 4.8 Reporting (held-out test only)
- Per ordered pair and per relation: self-swap, transfer, transfer / self-swap, each control, and n.
- 95 % CIs from a bootstrap over test **subjects** (10k resamples). The ratio uses a paired bootstrap.
- Pairs are compared with the published median and range in one table, together with the dev.to small-model numbers.
- Plots:
  - val heatmaps over (ℓA, ℓB)
  - bar chart of per-pair self-swap, transfer and controls
  - per-relation breakdown

### 4.9 Cheap extras, run only if the core passes and you approve
Each of these reuses the cache and needs a few more patching runs.
- PCA truncation curve (16…1024 PCs) → compare with 74 % @ 256.
- Chained maps over the 6 triples → compare with 99 %.

Dark memories (§1.2) needs extra prompts (paraphrase, 3-shot, 50-candidate ranking). It is held for later.

---

## 5. Deviations and their expected effect

| Deviation | Why | Expected effect |
|---|---|---|
| Models 1.5–1.7B (one below 1.7B), not 1.5–27B | 18 GB unified memory | Fewer recalled facts, so smaller test n and wider CIs. Ratio possibly lower **[Hyp]**. |
| CounterFact instead of their (unreleased) 16-relation set | No release | Different relation mix. Absolute rates are not directly comparable. The ratio is the primary comparison. |
| Recall and score rule: word-boundary prefix match, ≤ 8 greedy tokens | Not stated in post | Could shift absolute rates a few points. Applied identically to every condition. |
| Split 60/20/20 by subject | Ratio not stated | n per split depends on joint recall. Expected ≥ 400 test swaps per pair. **[Hyp]** |
| Coarse layer grid + refine | Compute budget on a laptop | Could miss the true optimum by ±1 layer. The refine step mitigates this. |
| bf16 on MPS | Hardware | Small numerical noise. Map fitting is float64. |
| 4 named controls instead of 11 | Only 2 are named in the post | Covers the published ones, plus unmapped-donor and mean-key. |
| No-patch row and leak filter added | Pitfalls found by the dev.to re-run | Stricter than the post. Controls should be lower. |

## 6. Compute estimate (M3 Pro, MPS)

**[Hyp]** These are rough estimates and will be refined after the first timing run.

- Recall + extraction: 3 models × ~13k CounterFact prompts in the candidate relations, batched. About 5–10 min per model.
- Layer sweep, per ordered pair:
  - ~12 × 12 cells × 300 val swaps ≈ 45k short greedy generations
  - For the sweep only, score by **first answer token** (single forward pass) and confirm with full generation at the chosen cell. ≈ 15–30 min per pair.
- Test runs: 6 pairs × 7 conditions × ~500 swaps. Minutes.
- **Whole milestone ≈ 3–5 h wall-clock, local only. No cloud.**

## 7. Dependencies

`torch`, `transformers`, `safetensors`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`, `pytest`. Nothing heavier. No TransformerLens: the hooks are trivial with plain `transformers`.

## 8. Code layout for M1 (only what M1 needs)

```
lab/models.py   load(name, revision, dtype, device), n_layers, block accessor, subject-token locator
lab/data/counterfact.py   download + hash, relation filter, leak filter, subject split
lab/extract.py  recall pass + key cache (.safetensors)
lab/align.py    procrustes_scale fit/apply, random_orthogonal, shuffled fit
lab/patch.py    single-position residual overwrite hook, batched greedy scoring
lab/metrics.py  match rule, subject bootstrap, paired ratio CI, mKNN
experiments/m1_platos_key.py   python -m experiments.m1_platos_key --config configs/m1.yaml
runs/<date>_m1-platos-key/     config.yaml, results.json, plots/, git_commit.txt, pip_freeze.txt
FINDINGS.md
```

## 9. Questions for you

1. Are the models OK (Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-0425-1B)? Do you have, or want to request, gated access to Llama-3.2-3B / Gemma-2-2B? Llama-3.2-3B would give a model that is also in the paper's pool. Alternatively, add Qwen2.5-3B (ungated).
2. Is CounterFact with the relation-selection and leak filters OK as the dataset?
3. Should the PCA-truncation and chaining extras (§4.9) be part of M1, or wait?
