# H-033 redesign (G3c): relational correspondence vs stimulus-induced structure

Status: design, 2026-12-15 (D-042 item 4). Not yet run. Predictions get pre-registered in FINDINGS before the run.

## What we are trying to tell apart
H-033 (vision encoders trained only on images map relation *kinds* onto LM relation-word space) survived in raw form but
not the calibrated rule (GC-1b: Holm 1/16 confirm, 7/16 explore; every cell p ≤ 0.026 uncorrected, s_cal ≈ 0.42–0.46,
fraction of ceiling 0.44). Three readings remain:

1. **Underpowered.** 8 relations → 28 leave-two-out folds and a permutation null over 8! labels; the minimum attainable p
   and the null's spread are large. A real effect of this size cannot pass Holm across 16 cells.
2. **Weaker real effect.** Correspondence exists but is smaller than the raw 0.84 suggested (τ ≈ 0.70–0.76).
3. **Stimulus/null artefact.** The 8 relations come as 4 layout kinds that differ in obvious low-level statistics (gap
   vs contact, vertical vs horizontal offset, scale ratio). Any two systems that encode those statistics, including
   ones with no notion of relation, would align. The current label-permutation null destroys layout too, so it cannot
   separate "shares relational meaning" from "both encode layout statistics".

The redesign targets (3) first, since (1) and (2) only matter if (3) is ruled out.

## Design changes
**A. More relation kinds, with several relations per layout signature.** ≥ 16 relations, chosen so that some
relations share low-level layout but differ in meaning, and some share meaning but differ in layout:

| group | relations | layout signature |
|---|---|---|
| vertical gap | above, below | dy ≠ 0, gap |
| vertical contact | on, under, hanging from (X below Y, touching) | dy ≠ 0, contact |
| horizontal | left of, right of, next to (unordered) | dx ≠ 0 |
| depth | in front of, behind (occlusion) | overlap, z-order |
| containment | inside, outside/beside (jar), partly inside | enclosure |
| size | bigger, smaller, same size | scale ratio |
| distance | near, far (same direction, different gap) | gap magnitude |
| alignment | lined up with, tilted against | orientation |

Matched pairs that differ only in meaning given the layout (e.g. *on* vs *hanging from* have the same contact
geometry mirrored; *behind* vs *in front of* differ only in occlusion order) are the core contrasts.

**B. Independent examples.**
- Each relation is rendered with its own object pairs. No object pair appears under two relations in the fit set, so
  cross-relation similarity cannot come from shared object identity.
- Scenes vary scale, position, background and distractor as in render_v2 (D-029), plus one new factor: icon style
  (Twemoji vs a second open icon set, if a licence-compatible one is found; otherwise silhouettes). This stops a
  single drawing style from carrying the relation.
- At least 8 independent scenes per relation per split.

**C. Balanced object–role combinations.**
- Every object appears equally often as X (figure) and Y (ground), and in equally many relations.
- Natural and artifact objects are balanced within every relation.
- The object split stays three-way (fit / explore / confirm by object).

**D. A null that keeps low-level layout but breaks semantic correspondence.** Two nulls:
1. **Layout-matched label permutation.** Compute a layout-descriptor vector per relation from the renderer's boxes
   (dx, dy, gap, contact, overlap, z-order, scale ratio, enclosure). The null permutes the LM-side relation labels only
   among permutations that keep the relation-by-relation layout-descriptor RDM nearly fixed (Spearman ≥ 0.9 with the
   original). Under this null, layout statistics are preserved and only *which word goes with which layout* is broken.
   With ≥ 16 relations and the matched pairs in A, there are enough such permutations; we will count them before running
   and report the minimum attainable p. If there are fewer than 200, use the second null only.
2. **Box-only control images.** The same scenes with each object replaced by a filled shape of its bounding box (same
   positions, scales, contact and occlusion; no object identity). If vision→LM alignment is as high from box images as
   from object images, the correspondence is carried by layout geometry, not by what the relation means for objects.
   Additionally, partial RSA of vision against LM controlling for the layout-descriptor RDM.

**E. Metrics and calibration** as GC-1 (lab/calib.py): permutation-calibrated scores, k-sweep, same-modality ceilings,
Holm across cells; plus the existing 2v2 leave-two-relations-out transfer.

## What would decide it
- **Genuine relational correspondence:** image-only encoders → LM 2v2 above the layout-matched null (Holm, ≥ half of
  cells), above box-only images by ≥ 0.05, and positive partial RSA after the layout RDM.
- **Stimulus-induced structure:** passes the label-permutation null but not the layout-matched null, or box-only images
  match object images.
- **Underpowered only:** with 16+ relations the ordinary calibrated test passes at Holm while the layout-matched test
  also passes; GC-1b's failure was then mostly power.

## Cost and where it runs
Rendering and vision forward passes: Mac (Twemoji assets and the vision caches live there). LM sentence states: either
machine. Estimated 2–3 h of compute. Runs after RF-2 and the competence-controlled causal comparison (D-042 order).
