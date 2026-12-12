# Cross-Model Representation Lab — Report

*Rewritten 2026-12-12 17:45 UTC. Phase 1 is closed. Phase 2 (structure, rules, formation) is under way.*

- **Live progress:** the dashboard "Cross-model lab: phase 2 progress" (claude.ai artifact).
- **Details:** FINDINGS.md (dated notebook, never edited), DECISIONS.md, hypotheses.json.
- **Previous version:** the full M1 per-pair table is in FINDINGS 2026-12-12 11:00 and in git history.

**Labels used below:**
- **Result:** pre-registered and run once on held-out test material.
- **Observation:** measured but not pre-registered, or on val/train only.
- **Hypothesis:** an explanation not yet tested.

"Confirmed on held-out" means a prediction written in advance held on unseen test items with the same models. It does **not** mean independently replicated.

---

## In plain words

1. **A subject's internal state can be moved between unrelated small models** (Plato's Key, replicated). Rotate Qwen's internal "this is about Paris" state into SmolLM's coordinates, and SmolLM answers questions about Paris about as well as with its own state (51% vs 52%; controls ≤ 5%).
2. **The transplanted state carries knowledge, not just identity.** On facts the receiving model doesn't know at all, the donor's state raises recall from 8% to 30%.
3. **"Another model's state beats your own" was mostly about depth, not about the other model.** A deep state of the *same* model does as well or better. In 1 of the 4 cases the donor still keeps a small edge.
4. **Why transfer works although the models look unalike.** Recall uses about 128 of ~2,000 directions: the ones where states vary most. There the two models line up well. Everywhere else they don't, and that hides the match in overall similarity scores.
5. **For passing information between models, plain text still wins.**
   - A one-word hint beats a transplanted state carrying the same number of bits.
   - Text voting across 4 models beats merging their states.
   - Facts given in the prompt don't ride on the subject's state at all.
6. **Phase 2, first findings** (exploratory, mostly one model):
   - **Classification rules:** made-up rules given in a prompt are *looked up* at answer time from the label words. They aren't digested into a summary.
   - **Arithmetic rules:** a made-up arithmetic rule *is* partly digested onto the words that follow it.
   - **Transplant:** inside one model, the rule's state can be transplanted to flip the answer.
   - **Formation:** early sign that models attach a rule's property to a nearby entity even when the rule doesn't apply to it.

---

## Hypothesis board (17 hypotheses)

| status | hypotheses |
|---|---|
| **replicated** | H-001: Plato's Key at 1–3B scale |
| **confirmed on held-out** | H-006: portable next-token heads within a family (≥ 0.93 retention) · **H-007: transplanted states carry the donor's knowledge** (new) |
| **supported** | H-005: text voting beats pooled states · **H-008: transfer > self-swap is mostly a depth effect** (new) · H-009: in-context facts are not on the subject token · H-010: text beats latent for discrete facts · **H-011: recall lives in a ~128-dim high-variance subspace** (new) |
| **alive** | H-002: small models make transfer easy (the "why" is untested) |
| **refuted** | H-003: B's unshared remainder carries B's errors · H-004: pooling beats the best single donor |
| **proposed** | H-012–H-016: structure cartography (pre-registered; data being extracted) · H-017: classification rules are looked up, not digested (seen in qwen1.5b; 4 more models running) |

---

## Phase 1 — final results

### M1: Plato's Key reproduces (Result, 12 pairs)
- **Models and setup:** Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B, Qwen2.5-3B; CounterFact facts. Layers chosen on val; test run once.

| | this lab (median of 12) | paper (larger models) |
|---|---|---|
| transfer | 0.514 | 0.41 |
| self-swap | 0.516 | 0.55 |
| transfer / self-swap | 0.95 (range 0.89–1.19) | 0.73 (0.60–0.93) |
| best control per pair | ≤ 0.054 (median 0.033) | ≤ 0.022 |
| majority-answer chance | 0.14–0.18 | — |
| PCA-256 fraction of full transfer | 1.00 | 0.74 |
| chain (A→C→B) / direct | 0.97 | 0.99 |

- Transfer beats every control in 12/12 pairs.
- **Controls:** random rotation, shuffled-pair fit, unmapped state, mean key, no patch.
- **Predictions:** 6 hit, 4 missed, 1 partial.
  - The ratio and the PCA retention came out *higher* than predicted.
  - Two controls landed just above 5%.

### M1-X: knowledge vs identity (Result, 12 pairs; FINDINGS 16:45)

| facts only the donor knows | donor's deep state | recipient's own state |
|---|---|---|
| recipient doesn't know at all (n = 28–107 per pair) | **0.30** | 0.08 |
| recipient half-knows ("dark": ranks the right answer first among 30) | 0.33 | 0.22 |

- **Unknown facts:** the difference is above 0 in 9/12 pairs. The kill criterion wasn't met, so **H-007 is confirmed on held-out**.
  - **Caveat:** the CI is unpaired, because per-item outcomes weren't saved. That makes it conservative. Per-item outputs are now saved in every run.
- **Cross-layer self-swap control:** the recipient's *own* deep state, mapped to the patch layer, scores 0.55 vs 0.53 for its usual state.
  - In the 4 pairs where transfer beat self-swap, this control exceeds transfer in 3 (by 0.05–0.12) and falls 0.04 short in 1.
  - So the advantage is mostly depth, not the donor: **H-008 supported**.
  - Not "confirmed", because the pre-registered "within 0.05 of transfer" held in only 2/4 pairs. The other two missed by *exceeding* transfer.

### R1: why R² ≈ 0 yet transfer works (Result, 4 pairs; FINDINGS 17:30)

| keep only these directions of the state | self-swap | transfer | cross-model R² there |
|---|---|---|---|
| all (~1,500–2,000) | 0.53 | ≈ 0.50 | −0.06 |
| top 128 by variance (PCA) | 0.40 | — | 0.47–0.73 |
| top 128 by answer-gradient | 0.36 | 0.77 of full transfer | 0.20–0.31 |
| 128 random | 0.03 | — | — |

- 3 of 4 predictions met; the kill criterion wasn't met. **H-011 supported.**
- **The failed prediction:** I expected the gradient ("readout") directions to beat the high-variance ones. They don't. Recall simply uses the directions where states vary most.

### B1–B5 (Results)
- **B1 (negative):** the part of B's state that A can't predict does *not* carry B's errors. It predicts them worse than the shared part in 12/12 pairs. B's own last-token state is the best error detector (AUROC 0.76–0.82).
- **B2:** text majority voting across 4 models (0.46) beats pooled-state patching (0.40–0.43) and the best single model (0.42). Text disagreement also flags errors better (AUROC 0.67–0.71 vs 0.58–0.62).
- **B3:** a fact given in the prompt doesn't travel on the subject's state: a median of 0.015 above baseline, ≤ 0.04 even within one model. There is a small leak only with OLMo as donor.
- **B4:** a one-token text hint (≈ 33 bits) fixes 74–85% of the recipient's misses.
  - Latent messages with the same number of bits are at control level (12–20%).
  - Even the full state gives only 30–45%.
  - Wrong hints are copied 33–62% of the time.
- **B5:** a linear next-token head trained on Qwen-1.5B works on Qwen-3B after a rotation. It keeps 0.93–0.95 of the own head's quality.

### What failed in phase 1, and why
- **M1 v1–v3:** three causes, each fixed at the source (D-011, D-012b):
  - ambiguous templates;
  - attention-sink outliers (norm ≈ 12,000) breaking the fit;
  - an `<|endoftext|>` prefix breaking Qwen-3B.
- **B1:** the Procrustes split explains ≈ 0 of the variance, so a ridge decomposition was added before the test run.
- **B2:** the pre-registered "controls < 0.05" was wrong for that design, because the prompt still names the subject.
- **M1-X:** per-item outcomes weren't saved, so the CIs are unpaired (fixed going forward).

---

## Phase 2 — status

### Step 3: rules (intervention, the centre of gravity) — exploratory so far
1. **Which rules do models follow?**
   - The first scoring gave exactly 50%. Diagnosis: a label preference that raw accuracy can't see.
   - Calibrated scoring fixes that. This is a definition change made after seeing results; it is logged, and the work is exploratory from here.
   - With it, all 4 models tested follow made-up classification rules (AUROC 0.74–1.0 in 37/40 cells).
   - The made-up operator is followed reliably by Qwen, weakly by SmolLM and OLMo.
2. **Where is the rule?** Layer × position patching in qwen1.5b. Sham, random-direction and noise controls are all ≤ 0.1.
   - Classification rules sit on the label words until about 75% depth; then the answer position reads them directly.
   - The operator is about half re-encoded onto the following words in early-to-middle layers.
   - The same mapping is now running on 4 more models (Mac).
3. **Transplant within one model** (val).
   - **Operator:** patching the sign plus the following words restores 0.9 of the clean behaviour. Controls are ≤ 0.08.
   - **Classification:** the first attempt reached only 0.12–0.25.
     - Diagnosis: invented labels are several tokens long, and the rule rides on the *first* sub-token, which word-level alignment missed.
     - Single-token labels transplant at about 1.0.
4. **Cross-model rule transplant:** queued on the Mac after the localisation run.

### Step 4: formation — running (cloud)
- **Design:** worlds are built piece by piece in all 6 orders (an entity, its relation, a rule). Mismatch controls carry a rule that doesn't apply to the entity.
- **Smoke test (one model):** the rule's property gets attached to the entity almost as strongly when the rule doesn't apply (+3.0) as when it does (+3.6).
- Expectations F1–F5 are in FINDINGS 17:10.

### Step 2: structure — data extraction next (cloud)
Pre-registered as H-012 to H-016:
- layer agreement vs transfer;
- a translation band;
- word senses;
- nature vs convention;
- relation offsets.

---

## Most surprising so far
- Transfer between *unrelated* models works about as well as a model's own state at this scale (ratio 0.95, vs 0.73 in the paper).
- The relevant subspace is just the high-variance one. No special "readout" directions were needed.
- In-context classification rules aren't compiled anywhere before the answer; the answer reads the label words directly. Arithmetic-style rules are partly compiled.

## What I'd explore next
- **Cross-model rule transplant:** does a rule transfer only through the label words, or also through the positions where the operator gets digested?
- **Formation across models:** is the split between association and application the same in every model?
- **Structure maps:** does geometric similarity predict the transfer grid at all? (H-012)
- **Pythia checkpoints:** when during training does the high-variance subspace that carries recall appear?

## Pending on the ask-list
- **B6 (consensus-space training):** needs a cloud GPU budget, about $70–120 for a pilot (docs/b6_proposal.md). Nothing is spent without your approval.
- Nothing else needs your accounts or money.

## Where to look
- **The dashboard:** progress, the hypothesis board in plain words, dated notes.
- **The lab UI** (`ui/start.sh`):
  - Atlas → `rule_locus`: rule-localisation heatmaps.
  - The Hypotheses and Runs pages link every run with its reproduce command.
