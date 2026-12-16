# R1 protocol: matched-baseline classification of candidate variables

*Frozen 2026-12-16 (D-052), before any R1 measurement. Changes after this date are appended as dated amendments, and anything measured after an amendment is labelled exploratory for the amended part.*

## 1. Candidate pool (fixed now)

**(a) Historical cross-model claims.** Re-reported under this protocol where they deviate:
- H-024, H-031, H-034, H-035, H-037, H-038 (audited by D-047/D-048);
- H-020, H-023, H-025, H-029 (pending);
- H-001, H-091.

**(a′) Variables with within-model causal use in ≥ 2 families and no cross-model test yet:**
- size criterion (H-071/H-073/H-081): **XS-1**, first;
- position criterion (H-070/H-073);
- rule-identity code across wordings (H-057).

**(b) Open screen.** Each variable must first pass within-model necessity *and* sufficiency in ≥ 2 development families before any cross-model measurement:
1. a computed magnitude (arithmetic result, not a token);
2. operand order / position;
3. negation scope;
4. retrieved-object identity (H-034 style);
5. grammatical number agreement;
6. one invented-rule variable.

The definitions and stimuli for (b) get their own dated pre-registration before they run.

## 2. Fairness protocol (identical for every donor)

| item | rule |
|---|---|
| fit data | the same texts, positions and number of rows for all donors of a recipient; cross-tokenizer matching by item text and equal position count, rows aligned from the end |
| labels | maps are fitted without the target variable's labels (no twins of the target computation in the fit set) |
| dimensionality | PCA of donor states to k (primary k = 256; sensitivity k = 64) before the map |
| regularisation | ridge λ by 5-fold CV on the fit set over {0.001, 0.01, 0.1, 1, 10} (× trace/d), chosen per donor by the same rule |
| normalisation | transferred vectors are norm-matched to the recipient's own vector at the same positions; doses α ∈ {0.5, 1, 2} on test |
| layer selection | recipient layer fixed per experiment; donor layer chosen per donor on val by the primary metric at α = 1 (D-048); test read once |
| seeds | ≥ 3 random-init seeds per baseline architecture |
| information content | donor-side decodability of the variable on held-out items (e.g. AUC of the code projection), reported for every donor |
| outliers | position-0 and outlier-norm states excluded per D-012b/D-014 where relevant (query positions are never position 0) |
| structural zeros | where a baseline is exactly zero by construction (e.g. token-identity donors at positions with identical tokens), report it as a structural zero, not a measured floor |

## 3. Reporting

- **Primary: absolute effects** in task units, e.g. E = (M − Mf)/(Mc − Mf) for twin tasks, with 95% bootstrap CIs over items (10,000 resamples). Random-init baselines are pooled over seeds and architectures with a two-level bootstrap (seeds, then items).
- **Secondary: ratios** (baseline/trained, trained/own), each with a bootstrap CI, never without the absolute effects.
- **Threshold grid:** specific cut ∈ {0.1, 0.2, 0.3}, generic cut ∈ {0.4, 0.5, 0.6}. A classification is *robust* only if it holds at every grid point; otherwise it is *threshold-dependent*.
- **Multiplicity:** Holm across ordered model pairs within an experiment; across experiments, R1 reports all results without selection.

## 4. Classification of a cross-model effect (per ordered pair and target)

| class | criteria |
|---|---|
| **trained-specific** | E_trained CI excludes 0; (E_trained − E_baseline) CI excludes 0 for every applicable baseline (random-init pooled, other-computation code, shuffled map, random direction); baseline/trained ratio ≤ the specific cut |
| **apparent** | baseline/trained ratio ≥ the generic cut for some baseline |
| **private** | the recipient's own vector works (E_own CI lower bound ≥ 0.25) but E_trained CI includes 0 |
| **intermediate / undetermined** | anything else, including E_own too weak to read |

## 5. Advancement to R2 (fixed now)

A variable advances if all of these hold:
- it is **robustly trained-specific** in ≥ 2/3 of the ordered cross-family pairs on its primary task;
- it is trained-specific (any grid point) in ≥ 1/2 of the pairs on a pre-registered consistency task (a different use of the same variable);
- donor-side information is not lower in the trained donor than in the baselines, so that a small baseline effect cannot simply reflect missing information.

At most 3 variables advance, ranked by the lower CI bound of (E_trained − strongest baseline). No R1 item, stimulus or run enters R2.

## 6. External claims (R1-X)

**Selection rule:**
- published 2024–2026 (peer-reviewed or ≥ 1 major revision);
- claims cross-model transfer or shared structure as evidence of shared representation;
- reproducible from code or full details;
- has a setting with ungated models ≤ 3B.

The qualifying list and exclusions are recorded in DECISIONS. If more than 3 qualify, choose 3 by a seeded random draw (seed recorded beforehand).

**Procedure:**
1. Reproduce the authors' setting and number within their uncertainty, with their code where available.
2. Add baselines only after the reproduction succeeds.
3. A failed reproduction is reported as a reproduction result.
