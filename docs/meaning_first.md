# Block M · Meaning-first organisation of cognition (added 2026-12-13, D-033)

**Question.** Can the formation and organisation of meaning be separated from the generation of linguistic sequences, and would a different organisation of components produce different capabilities?

**Scope.** Doer–Narrator is a *starting hypothesis about functional decomposition*, not an architecture to build. Every component below stays a claim to test, keep, modify or drop.

**Scientific openness.** Nothing here assumes that:
- meaning and language are separable;
- a shared latent space exists, or that latent is a better channel;
- a narrator helps;
- a narrator has anything to do with consciousness;
- Transformers are incapable of any of this.

The goal is to find out what is distinguishable and what helps. It is not to make outputs sound more human.

---

## 1. What the lab already says (evidence, not assumptions)

| finding | status | what it bears on |
|---|---|---|
| A translation band exists in every model ≥ 1B: a concept is closer to its translations than to other concepts | H-014 supported | Content partly independent of surface language, *geometrically*. Functional test missing. |
| Image-only vision models share relation *kinds* with LMs, and LMs act on them: word choice follows a relation received only from vision | H-033, H-035 confirmed on held-out | Meaning-like structure formed without language can be read and used by a language model. |
| …but which object is on top is absent from pooled vision vectors | re-analysis 2026-12-13 | Non-linguistic representations can lack structure (role binding) that language makes explicit. |
| Text beats latent for discrete facts; text voting beats pooled states | phase 1, H-005 | Language is a strong channel for discrete content. |
| Latent messages mostly *erase* the receiver's state (0.45 of the shift), with only ~0.12 specific content; text moves B by content (0.45 vs 0.06) | H-023, H-022 | A naive latent channel is worse than text. |
| A latent channel for a missing fact works only at shallow depth, ~0.37 of text; deeper states are merged with the sender's context | H-034 | Latent states are *context-bound*: deep states are not portable "meanings". |
| A structured record carries less than a sentence (0.2–0.76 vs 0.65–1.6) | C1 | Explicit structure is not automatically better than language. |
| Information is lost at the *sender* when it summarises: the relation is omitted in 38–63% of summaries; when present, B uses it fully | C1 | The bottleneck was communication *planning* (what to say), not the channel. |
| Rule components cross models latently if the map targets the right part of the state; which part depends on its footprint | H-037/038 confirmed, H-039 refuted, H-040 running | A latent protocol would need to know which part of a state carries what. |

**Plain reading so far:** for discrete content, the lab has found no case where latent communication beats language. The open cases are content that is hard to put into words (graded, uncertain, distributional) and states that never had to pass through a sentence.

---

## 2. Functions to tell apart (a provisional list, not a pipeline)

| function | operational definition we can test | test |
|---|---|---|
| world/situation representation | content that is invariant across forms of expression and drives answers | M1 |
| operational cognition (doer) | task computation: rule application, recall, inference | existing Blocks A/B |
| language realisation | choice of output language, register, length, format | M2 |
| interpretation of own state (narrator) | a readout of the doer's state that predicts the doer's behaviour (correctness, next answer) better than its text does | M3 |
| communication planning | selecting what to transmit; measured by what the receiver can use | C1 data, M4 |
| intent formation | (conceptual) no operational definition yet; needs one before any test | — |

**Separability criterion: a double dissociation.**
- One intervention changes function X without changing Y, and another changes Y without X.
- Each beyond a norm-matched random direction at the same dose.
- Without that, two functions are treated as entangled.

---

## 3. Initial experiments (cheap, local, chosen to separate explanations)

### M1 · Meaning vs expression (form × content)
- **Stimuli:** ~40 contents (facts and relations from the stimulus bank and formation worlds). Each is written in 6 forms:
  - active sentence;
  - paraphrase;
  - list item;
  - JSON / triple;
  - German or French;
  - embedded in a story.
- **Geometry:** per layer, cross-form content decoding (train on one form, test on another) and content-vs-form variance.
- **Function:** patch the state built from form Y into a prompt written in form X, then ask a question about the content. Cross-form patch vs same-form patch.
- **Separates three outcomes:**
  - (a) a band that is form-invariant in both geometry and function;
  - (b) geometrically invariant but functionally form-specific (similarity ≠ function);
  - (c) no such band.
- **Also asks:** is the C1 "structured record" deficit already in the state, or in the readout?

### M2 · Is language realisation separable from task computation? (double dissociation)
- **Tasks:** answers that don't depend on output language (digits for operator rules and arithmetic; entity names).
- **Style steering:** output language (EN → DE), and terse vs verbose. Contrastive-mean directions with a dose-response, compared with norm-matched random directions and a sham.
- **Content intervention:** the H-037 rule patch, with style measured.
- **Prediction alternatives:**
  - separable (style moves at doses where accuracy holds, and the rule patch leaves style alone);
  - entangled (accuracy drops as soon as style moves);
  - one-way (style is free, content is not).
- **Bears on:** whether a "realiser" needs to be a separate component at all.

### M3 · Is a narrator grounded, and does it add anything the doer doesn't already have?
- **Setup:** the doer (Qwen-1.5B) answers held-out questions (fact recall, operator rules). The narrator predicts (i) whether the doer will be right and (ii) its answer, before the answer is produced.
- **Narrator access conditions:**
  - (a) the question only (narrator's own knowledge: control);
  - (b) the doer's text answer;
  - (c) the doer's internal state, via a probe or a mapped state into a second model;
  - (d) (b) + (c).
- **Baseline that must be beaten:** the doer's own confidence (log-prob margin).
- **Then the causal step:** the narrator's signal decides abstain / re-ask. Measure selective accuracy vs the doer's self-confidence and vs a narrator with no doer access.
- **Separates:**
  - grounded and useful (c, d > a, b and > self-confidence);
  - grounded but redundant (≈ self-confidence);
  - ungrounded commentary (≈ a).

### M4 · Channel comparison by content type (an extension of Block C, not a duplicate)
- **Already known:** for discrete content, text ≥ structured > latent.
- **New:** graded content, i.e. A holds a degree of belief, a similarity, or a distribution over options, and B must act on it.
- **Channels:** A's verbal report, a structured number, a mapped latent state.
- **Matched on:** information available to A. **Measured:** what B recovers, accuracy, size of the message, transfer to new items.
- **Prediction to test:** any latent advantage appears only for graded content. If latent doesn't win there either, the "latent protocol" idea loses its main motivation for these models.
- **Order:** runs after M1–M3, per the "don't rush integration" priority.

### M5 · Does the autoregressive objective shape organisation? (the cheapest contrast)
- **Add masked-LM encoders** (BERT-base, RoBERTa-base; ungated) to existing analyses:
  - the translation band;
  - G3b relation alignment with vision;
  - role-binding decodability.
- **What this gives:** a 2 × 2 of (text vs image) × (autoregressive vs not), plus CLIP as text-supervised vision.
- **Limit:** this compares objectives *and* architectures/data. It can show differences, not establish their cause.

---

## 4. What stays conceptual for now (and why)

- **A full Doer–Narrator system, a trained narrator, a new architecture.** Needs training compute (ask-list) and, before that, M2/M3 results showing which functions are separable and whether a narrator is grounded.
- **Persistent narrative across tasks** (the narrator keeps an evolving account). Design only, until M3 shows a grounded narrator at a single step. It would then reuse the formation/dynamics tooling (Step 4, Block C trajectories).
- **A latent communication protocol.** Not designed until M4 shows a content type where latent beats language. Current evidence says the protocol would also have to handle context-bound deep states (H-034) and footprint-dependent mapping (H-037–H-040).
- **Intent formation and communication planning as components.** They need operational definitions first. C1's sender-side loss is the one measurable handle we have.
- **Any claim about consciousness, inner experience or "understanding":** out of scope.

---

## 5. Hypotheses added (proposed; predictions get dated FINDINGS entries before each run)

- **H-041 (M1):** a layer band exists where content is invariant across forms of expression both geometrically *and* functionally (cross-form patch ≥ 0.8 of same-form).
- **H-042 (M2):** output-language/register steering and task computation are doubly dissociable in 1–3B Transformers.
- **H-043 (M3):** a narrator with access to the doer's internal state predicts the doer's correctness better than the doer's own confidence and better than a narrator reading only text.
- **H-044 (M4):** latent communication beats verbal reports only for graded content, not for discrete facts.

Each can come out negative. A negative result is informative for the Meaning-first question:
- no functional content band → meaning and form are entangled in these models;
- no double dissociation → realisation is not a separable function inside them;
- narrator ≈ self-confidence → separating the narrator adds nothing at this scale;
- no graded-content advantage → language is a sufficient channel between these components.
