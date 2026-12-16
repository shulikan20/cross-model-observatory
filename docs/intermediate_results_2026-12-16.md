# Intermediate results: 16 December 2026 (random-donor audit, new model families)

*Written 2026-12-16, ~08:45 UTC. It covers everything since `docs/intermediate_results_2026-12-15.md`. Full entries are in `FINDINGS.md` (dated, never edited), decisions in `DECISIONS.md` (D-046 to D-048), and the hypothesis register in `lab.db` / the REPORT board.*

**Labels:** **Result** = a criterion written down before the run, scored once. **Observation** = seen, not pre-registered. **Hypothesis** = a proposed reading.
**Confirmation terms:** "confirmed on held-out" = a prediction held on unseen items or models. "Replicated" = it held in an independent second setting. **Nothing below is replicated.**

---

## 1. Summary in plain words

1. **A new control changed how several earlier claims read.**
   - Many earlier claims say "a state from model A, mapped into model B, changes B's behaviour". Until now the controls were random *directions* or shuffled maps.
   - The new control is a map fitted from an **untrained (random-init) network**. If an untrained network gets most of the effect, the effect is not evidence that A and B share learned structure.
   - Every confirmed cross-model claim of this kind has now been audited (D-047, D-048).
2. **The audit outcomes:**

   | claim | untrained vs trained donor | verdict | status |
   |---|---|---|---|
   | H-038: late rule component across families | 0.61 vs 0.99 | generic | → alive |
   | H-024: one-word label rule across models | 0.77 vs 1.03 (test, layer fixed on val) | generic | → alive |
   | H-031: processed operator part across families | 0.05 vs 0.14 (test, layer fixed on val) | intermediate | stays confirmed, floor quoted |
   | H-034: object passed at shallow depth | 0.15 vs 0.38 | intermediate | stands |
   | H-035: image-only vision → LM relation kind | 0.64 vs 0.80 (chance 0.5; 6 seeds) | intermediate | stands, margin quoted |
   | H-025: answer state across families (latent channel) | 0.04 vs 0.44 | donor-specific | stands |
   | H-029: operator state stitched between Qwen models | 0.00 vs 0.34 | donor-specific | stands |

   - Not at risk, by reasoning: H-020 and H-023 claim weak or no transfer; H-057 uses no map between models.
3. **A pattern in the audit (Hypothesis H-085, being tested now).**
   - Untrained networks reach the effect when the patched positions differ in their *tokens* between the two prompts.
   - They fall short when the tokens are identical and the difference exists only after the model has processed the context.
   - A pre-registered test on 8 new rules and 4 new random seeds is running (see section 4).
4. **H-081 (the max/min rule code is not just the word "big") now has evidence from three families.**
   - Confirmed: Falcon3-3B and Gemma-2-2B (both stimulus sets).
   - Llama-3.2-3B:
     - on our own stimuli the test could not be read (the rule moved the target by 0.28, below the 0.30 gate);
     - on the independent stimuli it agrees (NOT_K: contrast code at 0.09 of the rule code).
   - Gated access worked (Gemma, Llama). The readout was fixed for Gemma's logit cap (D-046).
5. **Model organisms (tiny trained transformers):** with 20 untrained networks as the baseline, code transfer between organisms is **not specific**: a random network's map gives about half the effect. H-082 and H-083 are back to alive. One random seed is not a valid baseline (H-084, supported).

## 2. What changed in how I work

- **D-047:** every new cross-model map experiment includes ≥ 3 random-init donors.
- **D-048:** a baseline must use the same selection procedure as the claim it tests. Choose the layer on one split and read the result on another, never the best layer on the scored data. For H-031 this mattered (random donors shrank from 0.08 to 0.05 on test); for H-024 it did not.
- The REPORT hypothesis board is now generated from the registry (`scripts/report_board.py`), so a downgrade can't be missed.

## 3. Results in more detail

**Gemma-2-2B** (gated; second held-out family):
- Readout check passed (worst 0.13 nat).
- Lab test: NOT_K (S3/S1 −0.07).
- Independent stimuli: NOT_K (0.46 vs −0.01).
- → H-081 confirmed in a second held-out family.

**Llama-3.2-3B** (gated; third family):
- Competence screen passes the size rules (20/20).
- Lab test: UNREADABLE (reach 0.28 < 0.30). Not re-run with tuned settings, since that would be tuning after the look.
- Independent stimuli: NOT_K (reach 0.36; S3/S1 0.09).
- The interchange clause of the verdict rule had no qualifying target in Llama or Gemma, so those verdicts rest on the dose ratio. This is stated in FINDINGS.

**H-035, 6 random ViT seeds:**
- Seeds 0.62–0.66, trained 0.79–0.82. The baseline barely varies across seeds.
- A bit under half of the above-chance effect is something any random ViT carries, most likely image layout. The +0.15 margin is the real effect.

**ORG-4 / ORG-5 (organisms):**
- Position code: specific 0/4 worlds.
- Size code: specific 0/4, null 1/4.
- With the dominant directions removed, neither code works even in the organism's own model. Both codes act through 1–3 dominant directions, and a ridge map from any network lands there.

## 4. Running now and the Mac memory problem

- **H-085 test** (pre-registered; one look at test):
  - Passes if the untrained/trained ratio at token-identical positions is ≥ 0.20 lower than at token-differing positions.
  - Killed if it is not lower at all.
  - My expectation: pass 60%.
- **Memory problem, found this morning:**
  - The H-085 job kept every fitted map for all 8 rules × 10 donors × 16 layer pairs, about 40+ GB. That is the 26 GB "Terminal" entry in your dialog.
  - Your disk was also full (289 MB free), so swap could not grow.
  - Fix: the code now frees each rule's maps after that rule. It is checked to give identical results on a small run.
  - I freed 8 GB by deleting my own finished activation cache (`cache/relations_words_v1`).
  - The running job still has to be stopped before the fixed version can run (see the chat).

## 5. Next

1. Re-run H-085 with the memory fix; score it.
2. If H-085 holds: state cross-model claims per token group from now on, and look at what the trained-only part at token-identical positions contains.
3. Then return to the paused lines in D-044 order. RQ1 did not find concept injection, so the stopping rule was not triggered.
