# Phase 2 execution plan, v2: middle scope, cloud container + Mac (2026-12-12)

This replaces v1 (full scope, single CPU container, estimated 12–15 days).
- **Scope:** the "middle" option the user chose (D-019).
- **Machines:** two, coordinated through git (scripts/worker.py, jobs/queue.yaml).
- **Order:** flexible (CLAUDE.md). This is the current best route.

## Machines and how work is split

| | cloud container | Mac (M3 Pro, 11 cores, 18 GB, MPS) |
|---|---|---|
| speed (1.5B forward) | baseline | **measured 26× faster** (7.6 s vs 199 s on the env-check benchmark; identical greedy outputs) |
| model downloads | fast | slow (about 1–2 MB/s, about 30–50 min per 3 GB model); each model once, prefetched in parallel |
| holds | the phase-1 caches (16 GB) | its own caches |
| gets | jobs that need phase-1 caches (M1-X, R1); cheap cache analyses; extraction for models it already has; UI and docs | long intervention runs (patching maps, steering curves, transplantation, integration rounds) |

- **Sync:** every job claims itself in git, pushes partial results every 20 minutes and pushes its results when done.
- **Resuming:** a job interrupted on one machine resumes on any other from its last checkpoint. This includes a paid GPU later: the same worker, `--name gpu`, picks up the open jobs.
- **Optional speed-up:** a free Hugging Face token on the Mac (`HF_TOKEN`) would lift the download throttle, if that is the bottleneck.

## Scope (middle)

| step | kept | cut / deferred |
|---|---|---|
| 0 phase-1 close-out | all | — |
| 1 infrastructure | stimulus bank v1 (done), registry and board (done), worker (done), similarity library (done), rule tasks (done), UI v1 | UMAP views (later) |
| 2 structure | layer×layer maps (CKA, RSA, mKNN, Procrustes R² + one functional measure); objects vs relations; GCPA shared dims; language and sense band | SVCCA-only analyses; stability beyond 4 paraphrases |
| 3 intervention | full: rule localisation maps, steering/ablation dose-response, transplantation within model → family → cross-family, text vs structured channels | model stitching (only if results call for it) |
| 4 formation + dynamics | incremental entity → relation → rule in 3 orders (not 6); contradiction / correction / new-rule trajectories; cross-model DTW on 3 models | "reconsider" prompts, all 6 orders |
| 5 integration | hidden-rule worlds; text, structured and latent channels; 2 rounds; emergence criteria; loss measurement | alternating interventions, more than 2 rounds |
| 6 convergence | Pythia 160M / 410M / 1.4B at 6 checkpoints each; scale ladders (Qwen, SmolLM, Pythia) | OLMo checkpoints |
| 7 experience words | kept (cache-only, cheap) | — |
| 8 images | deferred | DINOv2 / ViT / CLIP |

## Timeline (estimates; first revision after the Mac benchmark)

| when (UTC) | cloud | Mac |
|---|---|---|
| Sat 12 Dec, until about 23:00 | B4 → M1-X (+dark split, self-deep control) → R1 readout subspace; bank extraction; REPORT phase-1 final | env check; downloads Qwen 0.5/1.5/3B, SmolLM2; rule-task behaviour check on val |
| Sun 13 | step 2 structure maps on the bank caches; UI v1 (run browser, board, Atlas) | step 3a: rule localisation maps (layer × position, residual / attention / KV), 3 models |
| Mon 14 | step 2 functional checks; step 7; pre-registration of 3b/3c | step 3b: steering and ablation dose-response with all controls; 3c transplantation within model and same family |
| Tue 15 | step 4 formation analysis on cached trajectories | step 3c cross-family transplantation; text vs structured channels |
| Wed 16 | step 6 Pythia checkpoint caches + alignment curves | step 5 integration worlds (2 channels × 2 rounds) |
| Thu 17 | step 4 dynamics, DTW; REPORT rewrite | step 5 latent channel and loss measurement; step 4 interventions |
| Fri 18 | buffer for follow-ups, replication of the strongest result on held-out models; final REPORT | buffer |

**Estimate (revised after the Mac benchmark, 15:35):** the Mac is 26× faster than the cloud CPU, so compute stops being the bottleneck once models are downloaded; design, analysis and debugging time dominate. Revised estimate **about 4–5 days**, finishing around **Wed 16 – Thu 17 Dec** (the table above is the order; the dates compress). v1 was 12–15 days on the cloud alone. Weekly-scale risk:
- slow Mac downloads;
- results that send work in a different direction (that is intended);
- debugging time.

**A cloud GPU** would now save little (perhaps half a day), because the Mac already removes most of the compute wait. My recommendation after the benchmark: no GPU needed for the middle scope. The GPU continues from the same queue, so nothing is redone.

## Reporting
- Hourly progress update.
- REPORT.md rewritten after step 0 (tonight), after steps 2 and 3, and at the end.
- Every result first goes to FINDINGS (with predictions written beforehand) and to the hypothesis board (`hypotheses.json`, UI).
