# SS-1: is there a shared downstream selection stage? (design, 2026-12-15)

D-042 asks that "shared output-selection mechanism" not be claimed until it is shown causally. H-071 and CC-1 show two separable criterion codes at depth 0.75, with position overriding size. SS-1 asks whether they converge downstream.

## The two explanations it separates
- **(S) shared stage:** both criteria write into one later representation of *which operand to emit* (operand 1 vs operand 2), which the output reads.
- **(P) parallel routes:** each criterion has its own route to the output. A late "operand 1 vs 2" direction may exist, but it carries only one of them, or neither.

## Design (val, then a test-split confirmation if positive)
1. **Candidate late direction.** At late depths {0.85, 0.95}, at the final position, take the mean state difference between items whose correct answer is operand 1 and items whose answer is operand 2.
   - Pool across rule families (maxmin, mm2, firstsec, fs2, nm_first) and use train items only.
   - Also fit per family; report the cosines between per-family directions as geometry only.
2. **Mediation test.** Patch the size code (into mm2 flipped twins) or the position code (into fs2 flipped twins) at 0.75, as in CC-1, at α = 1. Then, in the same forward pass, project the late direction out at the final position.
   - (S) predicts the late ablation removes most of the effect of *both* codes: E drops by ≥ 0.5 of its patched value, more than random rank-matched late ablation.
   - (P) predicts it removes at most one of them.
3. **Controls:**
   - late ablation alone on clean items (how much does it hurt the base task?);
   - random late directions (5 seeds);
   - the per-family direction from the *other* criterion (a cross-criterion check);
   - a dose on the late direction itself: adding it should move answers toward operand 1 in both rule types if it is shared.
4. **Competence:** the CC-1 screen; only readable targets.

## Kill / read-outs
- (S) is supported only if, in ≥ 2/3 models, the pooled late ablation removes ≥ 50% of both codes' effects beyond random, *and* adding the late direction moves both rule types.
- If the late ablation also wrecks clean performance (E_clean < 0.5), the result is "damage", not mediation, and is not read.
- (P) is supported if one code's effect survives the late ablation (≤ 20% removed) while the other's is removed.

## Cost
Roughly 6 targets × 20 items × (2 depths × [1 + 5 random + 2 directions] + doses), about 3k passes per model; about 15–30 min per model on CPU.
