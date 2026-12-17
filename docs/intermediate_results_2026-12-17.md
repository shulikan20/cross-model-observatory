# Intermediate results, 17 December 2026 (project paused)

Covers what happened after `intermediate_results_2026-12-16_r1.md` and the reassessment (`reassessment_r1_2026-12-16.md`, D-058).
The full record is in `FINDINGS.md` (entries from 2026-12-17 00:08 UTC onward).

## In one paragraph

The one new body of results is the **E2 series**: the cross-family *geometric* agreement between language models survives every corpus-statistics baseline tried, while the cross-model *causal transfer* results did not survive the same kind of baseline (16 December). In the vision–language comparison, a static word-embedding model (GloVe) matches image-only vision structure as well as the language models do. Everything else after midnight is design and pre-registration for E1, E3R and E4, which have not run. The project then lost about 12 hours:
- a container restart killed the running container job;
- the Mac's one running job slowed about 14×;
- I did not check on it.

## 1. New results (E2 series): does corpus statistics explain cross-model agreement?

**Question.** H-019 says that the similarity of word representations across model families (Pythia vs Qwen, SmolLM, OLMo) grows over training. Could that just be word co-occurrence statistics, which every model trained on text inherits?

**Method.** Representational similarity (RSA) between models, before and after statistically removing the similarity each model shares with a baseline that has no neural network:
1. PPMI-SVD vectors built from 32M words of OpenWebText;
2. GloVe 6B-300d (trained on 6 billion tokens);
3. word frequency on top of GloVe.

| measure (Pythia final checkpoints vs 3 other families) | 160M | 410M |
|---|---|---|
| raw cross-family RSA | 0.79 | 0.83 |
| share left after removing PPMI | 0.90 | 0.90 |
| share left after removing GloVe | 0.90 | 0.90 |
| share left after removing GloVe + frequency | 0.89 | 0.92 |
| growth over training survives (rank trend) | yes (1.0) | yes (1.0) |
| each model's RSA with GloVe | ≈ 0.55 | ≈ 0.55 |

**Result.** About 90% of the cross-family agreement remains after all three baselines, and it still grows over training. Language models agree with each other (≈ 0.8) far more than any of them agrees with GloVe (≈ 0.55). The predictions (pre-registered) were met and the kill criteria were not.

**Vision vs language (Tiny-ImageNet, 101 classes, image-only vision models; an extension to a new item set, not a re-test of H-027):**

| | share of the LM–vision match left after removing the baseline | baseline alone, as a share of the LM's match |
|---|---|---|
| PPMI (32M words) | 0.89 | 0.56 |
| GloVe (6B tokens) | 0.72 (0.64 single-word names) | **0.92 (0.99)** |

**Result.** Part of the LM–vision match is beyond GloVe. But GloVe alone, with no network, matches vision structure about as well as a 1–3B language model does. The pre-registered prediction "the baseline cannot substitute for the LM" **failed**.

**What this means.**
- **Observation:** geometry survives statistical baselines; the causal transfers checked so far did not. For example, Chen et al.'s probe transfer is 0.94 explained by PPMI vectors alone.
- **Methods consequence:** claims of the form "language models and vision models converge" need a static-embedding substitution baseline.
- **Limits:** these are geometric measures of single-word states at mid depth. They say nothing about whether the models *use* this structure. One stimulus set, one implementation.

## 2. Designed and pre-registered, not yet run

| | question | status |
|---|---|---|
| **E1** (H-025) | does latent transfer of answers generalise to answer pairs the map never saw (leave-one-pair-out)? | code and pre-registration done; killed twice by container restarts before producing output; queued on the Mac, now paused |
| **E3R** stage 1 | do PolyPythia seeds with the same behaviour route the computation the same way (same algorithm at a different depth, or different redundancy)? | routing script and scorer done, scorer unit-tested; exploratory val stage queued, paused |
| **E4** (H-096) | is the strength of "apparent" transfers predicted by the recipient alone (a donor-free susceptibility index)? | four new code rules, configs, scorer (tested on synthetic data), confirmatory pre-registration (ρ ≥ 0.5 supports; ρ < 0.2 falsifies; n ≤ 15); queued, paused |
| **H-093 fresh** | does the XS-1 size-criterion result hold on items never seen? | queued since 16 December, paused |
| **R1-X-1b / 1d** | Chen et al.'s probe transfer replicated on GPT-2, with a PPMI floor | 1b ran on the Mac about 15 h and is unfinished; 1d is queued, paused |

## 3. What went wrong (diagnosis)

1. **Container restarts** (twice) killed long container jobs. The GPT-2 PPMI job saved nothing along the way, so about 1.5 h each time was lost. Lesson: long jobs must checkpoint, or run on the Mac.
2. **The Mac job R1-X-1b slowed about 14×** after its first hour.
   - Its random-init pooling steps took about 4.5 h each, against 20 min for the identical trained step.
   - Its last pass was projected at about 42 h.
   - Likely cause (not confirmed, since I could not inspect the Mac): memory pressure. The script kept 5 models in memory at once, against the standing "one model at a time" rule, on a Mac with almost no free disk for swap.
   - Fix written: `experiments/r1x_chen2.py` now keeps at most two models resident and checkpoints its slow pass every 25 batches. **Not yet tested:** a container smoke test was stopped at the pause.
3. **I did not monitor** for about 12 hours, so 1 and 2 went unnoticed.

## 4. State at pause

- All Mac jobs in `jobs/queue.yaml` are set to `where: paused-mac`, so the worker starts nothing new.
- R1-X-1b may still be running on the Mac until it is stopped.
- To resume: set them back to `where: mac`, run the R1-X-1b smoke test (`R1X_SMOKE=1 R1X_CKPT=2`), then restart the worker. R1-X-1b reuses its pooled cache **if** that cache was not deleted in the cleanup. If it was deleted, R1-X-1b restarts from zero (about 1–2 h of pooling on a healthy Mac).
- Mac cleanup: `scripts/mac_cleanup.sh` (preview by default, `--yes` to delete). It removes only regenerable project caches and this project's Hugging Face downloads.

## 5. Status of the main hypotheses (unchanged unless stated)

- **H-019** (cross-family word-state agreement grows over training): alive, strengthened. It survives PPMI, GloVe and frequency baselines.
- **Vision–LM class structure:** alive but qualified. Part of it is beyond GloVe, but GloVe alone matches vision equally well.
- **Cross-model causal transfer:** no case survives the full baseline ladder (reassessment, D-058).
- **H-089** (seeds differ in read-out dependence): alive. The fp32 audit cleared the precision flag; E3R is designed to explain it.
- **H-096** (recipient susceptibility): exploratory; the E4 test is pre-registered and not run.
