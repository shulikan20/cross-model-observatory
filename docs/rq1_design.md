# RQ1 design: are in-context rule codes computed criteria, or injected concepts?

*Draft 2026-12-15 (D-044). It becomes binding when copied into a dated FINDINGS pre-registration. Only the train-split competence pilot (`experiments/p2_rq1_pilot.py`) is looked at before then. No effect of any code is measured before the pre-registration.*

## Question

The late (depth 0.75) query-position code from stated max/min twins ("a S b means the larger/smaller of a and b") has a reproducible profile:
- it transfers to two-digit numbers, coin counts and animal sizes;
- it does nothing on ties;
- it acts under a neutral rule;
- it is needed for size rules but not for position rules.

Two accounts both predict that profile:
- **Criterion (C):** the code is a variable the model computes when it applies a comparison rule. It exists without any criterion word in the context.
- **Concept (K):** the code is the ordinary meaning "big/more" that the rule sentence contains. Any context carrying that meaning produces it, and it biases any comparison.

## Code sources

All codes use the same construction as CC-1: the mean clean − flipped difference over train twins at the query positions, depth 0.75. Every code is norm-matched to the target's own code.

| source | twins differ in | criterion word? | comparison rule? |
|---|---|---|---|
| **S1 stated** `maxmin` / `firstsec` | the rule's wording | yes | yes |
| **S2 example** `ex_mm` / `ex_fs` | only the answers of k order-balanced demonstrations (`3 ◇ 7 = 7.` vs `= 3.`) | **no** | yes, induced |
| **S3 concept** `cx_size` / `cx_pos` | one adjective in a preceding descriptive sentence ("The whale was huge/tiny."), followed by a neutral rule | yes (the concept) | **no** |
| **S4 controls** | random (3 seeds); the unrelated `opswap` code; sham (α = 0) | | |

## Targets

The same items and readouts as CC-1/H-071, on the val split (development) and then the test split (one look):

**Size targets** `mm2` (two-digit), `nm_more` (coins), `an_big` (animals): E = (M − Mf)/(Mc − Mf) when the code is added to the flipped twin.

**Position targets** `fs2`, `nm_first`: E for size codes should be ≈ 0, and E for position codes should be positive.

**Ties** `nm_ftie`: the size code should have no effect.

**Neutral rule:** D(α) − D(sham), with D = logp(larger) − logp(smaller).

**Interchange (new, primary causal readout):**
1. Code direction u per source, a unit vector per position, fitted on train.
2. On each held-out target pair, replace the clean twin's projection on u (at the query positions) with the flipped twin's projection.
3. Report the flip fraction: E_x = (Mx − Mc)/(Mf − Mc).
4. Run this for u from S1, S2 and S3 alike, plus a random direction.

This tests whether the variable the model actually carries lies along that direction, without adding anything off-distribution.

**Geometry:** cosines between S1, S2 and S3 per depth (0.5, 0.75, 0.85), against the distribution of cosines between unrelated rule codes.

## Gates (fixed before any effect is measured)

**Competence for S2 as a source:** on the val split, the model must use the example-induced rule in ≥ 80% of pairs, in **both** operand orders separately (larger-first and larger-second), with k fixed from the train pilot.
- A model that fails can still be tested for S1 and S3; its S2 cells are not interpreted.
- Target competence is the H-071/CC-1 screen, unchanged.

## Analysis plan

- Per model × source × target: mean E with a 95% bootstrap CI over items (2000 resamples).
- Each between-source contrast is a paired item-level difference, with its CI.
- **Null claims** use TOST with equivalence margin ±0.15 E (fixed now).
- **Multiplicity:** Holm across the pre-registered contrasts within each model.
- **Replication unit:** the family. Development models: Qwen-1.5B, Qwen-3B, SmolLM-1.7B. Held-out families: whichever of Pythia-1.4B, OLMo-1B and a new family (TinyLlama-1.1B or Phi-1.5, if disk allows) pass competence. They get one look on the test split.

## Predictions (to be fixed in the FINDINGS pre-registration)

**C (computed criterion)**, both must hold:
- S2's size profile matches S1's: the paired difference S2 − S1 is equivalent to 0 on the size targets, or S2 ≥ 0.5·S1.
- S3 is clearly weaker: S3 ≤ 0.5·S1 on ≥ 2 of 3 size targets, and the S3 interchange flip is < 0.2 where S1's is ≥ 0.5.

**K (concept injection)**, either suffices:
- S3 ≥ 0.7·S1 on ≥ 2 of 3 size targets;
- S2 fails to transfer to animals or coins while S1 does.

**Mixed (shared direction):** S2 and S3 both reproduce S1, and cos(S2, S3) is above the unrelated-code null. Then rule codes reuse the concept direction.

**Position analogue:** the same logic with `ex_fs` / `cx_pos` against `firstsec`.

## What each outcome would change

- **C:** the criterion vocabulary stays, and RQ2 (cross-model profile transfer) becomes the next step.
- **K:** per D-044, the criterion vocabulary is retired from REPORT, line-A mechanism work stops, and RQ2 is dropped.
- **Mixed:** the claim becomes "rule application reuses concept directions". RQ2 is run only on S2.
