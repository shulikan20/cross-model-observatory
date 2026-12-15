# Intermediate results: 15 December 2026 (after the strategic review)

*Written 2026-12-15, ~22:20 UTC. It covers everything run since the strategic review (D-044). Full entries are in `FINDINGS.md` (dated, never edited), decisions in `DECISIONS.md`, and the hypothesis register in `hypotheses.json`.*

**Labels:**

| label | meaning |
|---|---|
| **Result** | a criterion written down before the run was scored, once |
| **Observation** | seen, but not pre-registered |
| **Hypothesis** | a proposed reading |

**Confirmation terms:**

| term | meaning |
|---|---|
| "Confirmed on held-out" | a prediction held on unseen items (and here, in one unseen model family) |
| "Replicated" | it also held in an independent second setting. **Nothing below is replicated.** |

All models are ≤ 3B parameters, and everything ran on CPU or your Mac.

---

## 1. Summary in plain words

1. **The size (max/min) rule code is not just the word "big" pushed into the model. Confirmed in a held-out model family (H-081).**
   - This was the main untested rival explanation for our largest line of evidence.
   - A code built from the adjective alone fails to reproduce the stated rule's effect on every stimulus set and in every model where it could be read.
2. **The stated max/min code barely acts on "whoever has more coins wins" (H-078): supported, narrowly, in one model.**
   - It acts on candidates that *are* magnitudes (numbers, animals), not on magnitudes stated *about* candidates.
   - This holds for the code direction. A small subspace around it does carry part of the decision.
3. **In tiny trained model organisms, a rule code transfers between models trained on completely different data from the same world, exactly as well as between same-data models (H-082).**
   - This is the first test where shared training data were controlled.
   - It holds for the simple first/second rule. The max/min code could not be read, and the ground truth shows why.
4. **Two lines died:**
   - **The vision–language relational claim (H-033).** The agreement between vision encoders and LMs on spatial relations is picture layout: plain boxes match better than real objects.
   - **The "position rule overrides size rule" reading.** It was an averaging artefact; corrected openly.
5. **One line was not confirmed:** "the position code is a computed criterion". It missed in one model by 0.01, and stays exploratory.

---

## 2. RQ1: is a rule code a computed criterion or an injected concept?

**Design** (`docs/rq1_design.md`):
- Codes come from three sources:
  - S1, the rule stated in words;
  - S2, the rule shown only by examples;
  - S3, a concept word ("big", "first") placed before a neutral rule.
- Each source is tested by **dose** (add the code to the flipped prompt) and **interchange** (replace the code's component in the model's own state).

Verdicts:

| verdict | meaning |
|---|---|
| K | concept injection: S3 reproduces S1 |
| NOT_K | S3 does not reproduce S1 |
| C | computed: S2 reproduces S1, S3 does not |

### 2.1 Size criterion (H-081)

S3/S1 is the concept code's dose effect as a fraction of the stated code's, on a new max/min task. K needs ≥ 0.7; NOT_K needs ≤ 0.5 **and** a concept interchange flip < 0.2.

| run | model | S3/S1 | interchange flip: stated / concept | verdict |
|---|---|---|---|---|
| dev (val) | Qwen-1.5B | −0.16 | 0.90 / 0.36 | UNDECIDED |
| | Qwen-3B | +0.18 | 0.84 / 0.16 | NOT_K |
| | SmolLM-1.7B | −0.04 | 0.69 / 0.08 | NOT_K |
| test, lab stimuli | Qwen-1.5B | −0.06 | 0.88 / 0.33 | UNDECIDED |
| | Qwen-3B | +0.22 | 0.88 / 0.13 | NOT_K |
| | SmolLM-1.7B | −0.01 | 0.66 / 0.05 | NOT_K |
| test, **independent stimuli** | Qwen-1.5B | +0.10 | 1.08 / 0.05 | NOT_K |
| | Qwen-3B | +0.03 | 0.86 / 0.04 | NOT_K |
| | SmolLM-1.7B | +0.05 | 0.78 / 0.10 | NOT_K |
| test, **held-out family** | **Falcon3-3B**, lab stimuli | +0.39 | 0.57 / 0.08 | NOT_K |
| | **Falcon3-3B**, independent stimuli | +0.17 | 0.63 / 0.08 | NOT_K |

- **No reading anywhere came out K.** Status: **confirmed on a held-out family** (one family).
- **Independent stimuli:** written by a separate agent from a frozen specification, without access to the lab's generators (separate author, same environment).
- **Held-out families:** Pythia-1.4B and OLMo-1B could not be read; they fail even the stated rule on these items. That was a design error: I had chosen them on a pilot of the example rules only.
  - Fix (D-045): screen candidates for competence on the training split first.
  - Falcon3-3B passed. StableLM-2-1.6B and Falcon3-1B failed.
- **Limits:**
  - One target task (max/min over digits or two-digit numbers).
  - The example-only source is impossible for size: no model learns max/min from examples. So "computed" is not shown positively, only "not the concept".
- **Observation:** the concept code is not inert. It pushes a neutral rule toward the larger number at 15–50% of the stated code's push. But it does not carry the criterion.

### 2.2 Stated quantities (H-078)

R is the stated max/min code's effect on "the one with more coins wins", divided by its effect on numbers. Supported if R < 0.25; killed if R ≥ 0.5.

| model / stimuli | R | dose on the coins task | rank-1 / rank-3 interchange on the coins task |
|---|---|---|---|
| Falcon3-3B, lab stimuli | **0.23** | +0.10 [0.01, 0.20] | 0.04 / **0.50** |
| Falcon3-3B, independent stimuli | **0.18** | +0.10 [0.06, 0.15] | 0.05 / 0.24 |

- In every other model the coins task failed competence, so the test could not be read.
- Status: **supported, narrowly, in one model.** The rank-3 column is the caveat: part of the decision runs through the subspace around the code, but not through the code direction itself.

### 2.3 Position criterion (exploratory)

- **Dev verdict:** C in 2 of 3 models, but only after a flagged fix to the scoring script. The S2 gate was failing for a trivial reason: an empty operand order.
- **Test:** C in 1 of 3 (Qwen-1.5B missed the S2/S1 ≥ 0.5 threshold by 0.01). **Not confirmed.**
- **Independent stimuli:** C in 1 of 3. Falcon: C on one target on independent stimuli; not readable on lab stimuli.

### 2.4 Dose vs interchange (H-079, not supported as written)

- The example-only position code moves outputs as strongly as the stated code when added (dose ratio 0.5–1.25).
- When swapped into the model's own state, it barely changes decisions (flip 0.02–0.27 vs 0.51–0.91 for the stated code).
- The interchange half held on every target. The pre-registered rule also required dose parity, which failed by 0.01 in Qwen-1.5B.
- **Lesson kept:** "same effect when added" is not "same variable"; both tests are needed.

---

## 3. Model organisms (ORG-1, ORG-2)

**Setup:**
- Tiny 2-layer transformers learn MAX, MIN, FIRST and SECOND over 16 entities with hidden magnitudes.
- Two groups are trained on **disjoint halves** of the pairs and tested on pairs neither group saw.
- Question (H-080): does a rule code transfer between models trained on different data as well as between models trained on the same data?

### ORG-1: no verdict, two design flaws found

- **Competence:** 3/5 seeds per group (4/5 required).
- **Flaw 1: wrong edit site.** Swapping the *entire* state at the rule token or the prediction position changed nothing in 5/6 competent models.
  - Exploratory follow-up: after layer 1 the rule is held at the **operand positions** as a "this operand is selected" tag.

  | full-state swap at | decisions flipped |
  |---|---|
  | operand slots 2–4 | 0.77–1.00 |
  | rule token | ≈ 0 |
  | prediction position | ≈ 0 |

- **Flaw 2: circular map.** Found before ORG-2. The cross-model map was fit on inputs containing both rules, which reproduces the code difference nearly automatically (cosine 0.99 even from a random network).
  - Fix: fit the map without the contrast under test.

### ORG-2: both flaws fixed, 10 seeds per group

Codes are edited at positions 2–4. Ratio = transfer as a fraction of the model's own code effect, above sham.

| criterion | same-data | disjoint-data | random-network floor | verdict |
|---|---|---|---|---|
| first/second | 0.84 | **0.84** | 0.03 | **supported (H-082)** |
| max/min | — | — | — | unreadable |

- **Result (H-082):** for the first/second rule, a shared world and task are enough for a transferable code; shared data are not needed.
- **Limits:** one world, and the easy criterion (first/second needs no knowledge of magnitudes).
- **Why max/min is unreadable** (ground truth): the max/min variable at the operand positions flips with operand order (cosine between orders 0.11–0.68; first/second: 1.00). An averaged code cancels it.
  - This is exactly the artefact that misled the LLM analysis (section 5), now explained mechanistically.
- **Method checks:**
  - The magnitude probe from embeddings is only partial (R² 0.22–0.67).
  - The dose method works for first/second (code − random ≥ 0.4 in 9/10 models) but not for max/min.

### ORG-3: max/min made readable with per-order codes (added ~23:10 UTC)

- With the size code defined **separately for each operand order**, it becomes a working causal variable:
  - as a dose: 0.39–1.00 vs random ≈ 0;
  - under interchange: flips 0.55–1.00.
- **Transfer between models is weak** (ratio 0.34 same-data, 0.44 disjoint-data, 0.14 random floor).
- **H-083 is PARTIAL:** the "supported" clause missed by 0.002 (0.438 vs 0.440).
- Again, shared data did not help.
- **Picture across the organism experiments:**
  - the rule that needs no world knowledge (first/second) transfers almost fully;
  - the rule built on learned magnitudes (max/min) transfers weakly, with each training run using its own coordinates;
  - training-data overlap never mattered.

---

## 4. Vision ↔ language relations (G3c; H-033 refuted)

The test compared 16 spatial relations ("above", "on", "behind", "bigger than", …) across 4 vision encoders × 4 LMs, using held-out pairs and one look.

| measure | value |
|---|---|
| significant against a label-shuffle null | 16/16 cells |
| significant against a **layout-matched** null | **1/16** cells |
| plain boxes in the same positions vs real objects | 0.83 vs 0.73 (boxes better) |

- **Result:** the agreement comes from picture layout geometry, not from shared relational concepts.
- **H-033 refuted.** Object-level vision → language results (G1, G2) are unaffected.

---

## 5. Corrections made today

1. **Order-averaging artefact (exploratory re-analysis):**
   - The earlier claim "the size code is inert inside first/second rules, so position overrides size" came from averaging over operand order.
   - Split by order, the size code pushes toward the larger operand (+0.22 to +0.57, 3/3 models). The claim is withdrawn.
2. **Strategic review count:** I first wrote that the rule-code line is 60% of confirmed hypotheses. The correct figure is 43%.
3. **RQ1 scoring script:** two post-look fixes, both flagged.
   - An empty operand order failed a gate trivially.
   - Cross-criterion cells were signed by the wrong variable; no verdict used them.

   Everything depending on these is labelled exploratory.
4. **RQ1 summary numbers:** two slips in one sentence, corrected in a separate entry.

---

## 6. What this does to the overall picture

| line of evidence | status now |
|---|---|
| A. rule codes | **Strengthened.** The main rival ("just a concept word") failed in 11 readings, including a held-out family and independent stimuli. Mechanism claims ("hierarchy", "shared late stage") are withdrawn or refuted. What remains: criterion-specific codes that act on magnitude-like candidates. |
| B. language/form | unchanged |
| C. vision → LM | object identity stands; relational organisation refuted |
| D–G (conflict, communication, shared/private facts, affect) | unchanged |
| **new:** model organisms | first evidence where shared data are controlled: shared world → transferable (position) code |

**What would count as significant next:**
- the size code transferring between organisms trained on disjoint data (ORG-3);
- H-081 in a second held-out family;
- an independent replication by someone else, in another environment.

---

## 7. Running or next

1. **ORG-3: done** (see section 3). Next for the organisms: more world seeds (ORG-4), so that H-082 and H-083 rest on more than one world.
2. **H-081 replication** in more families: needs competent ungated models. Falcon3-7B or Qwen-7B-class models are too large for the Mac's 18 GB in bf16 with our hooks; that would need cloud compute (ask-list).
3. **Organisms over several worlds** (world seeds), to make H-082 more than one world.

## Ask-list (nothing pending right now)

Larger models (7B+) or GPU time would allow the replication in more families. I will ask before using any.
