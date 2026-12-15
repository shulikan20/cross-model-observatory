# CC-1: competence-controlled causal comparison of rule codes (design, 2026-12-15)

Priority 2 in D-042. Builds on RF-2 / H-071. This is the design only. Predictions and kill criteria go into a dated FINDINGS pre-registration before the run.

## Questions it separates
Each question below is paired with the explanation it would rule out.

1. **Direction alignment vs functional equivalence.** RF-2 used a single dose (α = 1). A ratio near 1 could mean either:
   - the same direction with the same gain; or
   - a different direction to which the target happens to be sensitive.

   Dose curves separate these. If the source curve is a rescaled copy of the own curve (same shape, shifted along log α), that means a shared direction with a different gain. A different shape or ceiling means a different mechanism.
   - Cosine(source code, own code) is reported next to each curve, but it is not used as evidence of function.
2. **Necessity, not only sufficiency.** Does removing the size code direction break size rules (mm2, an_big) while leaving position rules intact, and the reverse? This is the double-dissociation test. Without it, "distinct criteria" rests on additive steering alone.
3. **The asymmetry.** In RF-2, position codes move size rules, but size codes are inert on position rules. Two readings:
   - **(a) hierarchy:** a position criterion, once set, overrides size;
   - **(b) context-dependence:** the size code acts only where the rule sets up a comparison.

   Test: a *neutral* rule, "In Zeta notation, a ⊛ b means one of a and b.", which leaves the selection slot undetermined.
   - Add the size code (or the position code) and measure the shift in P(larger) − P(smaller), or P(first) − P(second), against sham and random.
   - (a) predicts the size code acts on the neutral rule.
   - (b) predicts it stays inert there too.

## Competence screen (fixed before any intervention)
- A model × rule cell enters only if, on val:
  - ≥ 80% of items have a clean margin Mc − Mf ≥ 1; and
  - for size rules, ≥ 3 used items in each operand order.
- Non-competent cells are reported as "not testable", never as "different representation".
- Neutral rule: no competence needed (there is no correct answer). Baseline P(larger) is reported, and cells with a baseline outside [0.2, 0.8] are flagged.

## Interventions (depth 0.75 plus one shallower layer, 0.5; same qpos positions as RF-2)
- **Sufficiency:** add the code at α ∈ {0, 0.25, 0.5, 1, 2, 4}.
  - Source codes: own, maxmin, firstsec, an_big, mm2.
  - Controls at every α: sham (α = 0, same hook), random direction (norm-matched, 3 seeds), and opswap.
- **Necessity:**
  - Project out the code direction (rank 1) and, separately, the top-3 PCA subspace of the per-item clean − flipped differences. Measure the drop in own clean accuracy and margin.
  - Control: random subspaces of the same rank (5 seeds), plus mean-ablation of the same positions to bound the damage.
- **Readouts:**
  - E as in RF-2.
  - Clean accuracy after ablation.
  - Neutral rule: the larger-vs-smaller and first-vs-second logit difference.

## Analysis
- Fit a 2-parameter saturating curve, E(α) = Emax · α^h / (α^h + α50^h) with h fixed from the own curve, per source × target × model. Bootstrap CIs over items.
- **Shared direction, different gain:** the source curve falls inside the own-curve band after a single α rescaling (one free parameter), with the source Emax CI overlapping the own Emax CI.
- **Different mechanism:** Emax CIs don't overlap, or the rescaled fit is worse than the own curve's by a margin fixed at pre-registration.
- **Double dissociation:** the size-code ablation drops size-rule accuracy by ≥ 0.2 more than random ablation, while position-rule accuracy drops ≤ 0.05 more than random. The reverse holds for the position code.

## Scope and cost
- Models: those competent on ≥ 3 of the target rules in RF-2/H-071 (likely Qwen-1.5B, Qwen-3B, SmolLM; OLMo is probably limited to two-digit rules).
- About 6 α × 5 sources × 6 targets × 24 items × 2 layers ≈ 9k patched forward passes per model, plus ablations, so roughly 1.5–2 h per model on CPU. Can trim to one layer if the 0.5 layer is uninformative on the first model (decided before looking at the 0.75 results).

## What would stop this line
- The source curves are indistinguishable from the own curves everywhere, *and* ablation hurts every rule equally. Then "distinct criteria" is not supported causally, and the RF-2 pattern reflects target sensitivity alone.
