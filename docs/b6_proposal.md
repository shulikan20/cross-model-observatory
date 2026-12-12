# B6 proposal — consensus-space LET pretraining (needs cloud GPUs; not run)

Status: **proposal only.** It needs paid cloud compute, which is on the ask-list, so nothing here has been run.

## Question
LET (ICLR 2026, arXiv 2602.05393) speeds up pretraining by adding a loss that aligns a new model's hidden states to those of one smaller pretrained model. It reports up to 1.6× fewer tokens to a target loss.

This proposal asks whether aligning to a **consensus space** shared by several pretrained models speeds up pretraining more than aligning to one of them. The consensus space is the common space that M1's rotation maps put Qwen2.5, SmolLM2 and OLMo-2 into. This bears on goal 1, faster training.

## What our local results imply (hypothesis, to be confirmed by M1 test)
- Subject states of four unrelated 1–3B models map onto each other by a rotation and one scale. The mapped state does about 0.9–1.0 of what the recipient's own state does (M1 val).
- So a shared coordinate system for "which entity is this" exists at mid depth.
- A consensus target averages out each teacher's model-specific variance. Whether that helps a student more than a single teacher is the open question.
- Cautions from our results:
  - The maps explain almost no Euclidean variance (B1 val, R² ≈ 0), so an L2 alignment loss to mapped states may be a poor proxy. Use a cosine or CKA-style loss.
  - Pooling mapped states harmed already-known facts in B2 (val). A consensus target could also blur useful detail.

## Design
- **Student.** A decoder-only model of about 400M parameters in Qwen2.5 style, Qwen2.5 tokenizer, 10B tokens of an open corpus (e.g. FineWeb-Edu sample), sequence length 2,048.
- **Teachers.** Three of Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B, Qwen2.5-3B, run frozen to about 0.6 depth.
  - Their tokenizers differ, so alignment is on word-final token positions matched by character offsets, as M1 aligns subject tokens.
  - A same-tokenizer arm (Qwen2.5-0.5B and 1.5B teachers) avoids the alignment question.
- **Consensus target.** Rotate each teacher's states into a common space by generalised Procrustes on a held-out calibration set, then average them. Fixed for the whole run.
- **Loss.** LM loss plus λ · (1 − cos(W h_student, consensus)) at one student layer (about 0.5 depth), with λ annealed to 0 by 50% of training, as in LET. λ and the layer are chosen on a 100M-parameter pilot.
- **Arms**, 2 seeds each:
  1. baseline (LM loss only);
  2. single-teacher LET (Qwen2.5-1.5B);
  3. consensus LET;
  4. **control:** consensus target built with random rotations in place of Procrustes (same norms, no shared structure).
- **Primary metric.** Tokens to reach the baseline's final validation loss.
- **Secondary metrics.** Downstream zero-shot (HellaSwag, ARC-e, PIQA, LAMBADA), and CounterFact recall on the M1 relations.
- **Pre-registered success.** Consensus LET reaches the target in ≤ 0.85× the tokens of single-teacher LET (both seeds), and the random-rotation control does not beat the baseline.

## Compute and cost estimate
Assumptions:
- H100 80GB, bf16, 40% MFU, so about 4×10¹⁴ FLOP/s effective.
- FLOPs = 6·N·D for training and 2·N·D for teacher forwards.
- Prices: $2.70–4.80 per H100-hour on-demand from common GPU clouds in December 2026 (Runpod, Lambda, Thunder, Spheron). Verify at purchase.

| item | FLOPs | H100-hours |
|---|---|---|
| student training, 400M × 10B tokens | 2.4×10¹⁹ | ≈ 17 |
| 3 teachers to 0.6 depth, mean 1.5B params × 10B tokens | ≈ 5.4×10¹⁹ | ≈ 38 |
| one LET run (student + teachers) | ≈ 7.8×10¹⁹ | ≈ 55 |
| baseline × 2 seeds | | 34 |
| single-teacher LET × 2 (1 teacher) | | ≈ 2 × 30 = 60 |
| consensus LET × 2 | | 110 |
| random-rotation control × 2 | | 110 |
| 100M pilot sweep (λ, layer; about 12 short runs) | | ≈ 30 |
| evaluation, calibration, overhead (≈ 25%) | | ≈ 85 |
| **total** | | **≈ 430 H100-hours** |

**Cost: about $1,200–2,100 on-demand.** Spot capacity could cut this by roughly half. Wall-clock is about 2–3 days on one 8×H100 node.

A cheaper first step is a 100M-parameter / 2B-token version of all four arms, 2 seeds: about 25 H100-hours, ≈ $70–120. It tests the direction of the effect before the full run.

## Not decided here
Which cloud provider and account to use, and the budget. These need the user's approval.
