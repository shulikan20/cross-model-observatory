# Protocol R3: how many exceptions does it take to overturn an easy rule?

*25 December 2026, 06:17 UTC. INVESTIGATIVE. Written before any run of this grid. Uses only seed 90 of `runs/R3_explore` as background.*

**Larger question:** what decides which of two strategies a network learns. Here: an easy rule that is sometimes wrong against a harder rule that is always right.
**Question:** when the data set grows, does the number of *different* exceptions needed to make the model follow the harder rule stay constant, or grow with it?
**Decision this changes:** whether strategy choice is treated as a matter of absolute evidence or of proportion, and whether a second model is tested at all.

## How we got here
The first form of R3 (different examples or training steps?) was answered by the exploratory runs clearly enough, and not surprisingly: with 128 repeated sentences the model fits the exceptions, the loss reaches zero and learning stops. It is not pursued. In the same runs 19 exceptions in 128 sentences and 26 in 512 gave the same average share (0.86 and 0.87). Hence this question.

## Rival predictions
Slope of log(exceptions needed) on log(number of sentences), 128 to 2048:

| account | slope |
|---|---|
| Constant number (Souly et al. 2025, poisoning; also in fine-tuning) | 0 |
| Compression (Marty et al. 2026): exceptions overturn the rule once coding them costs a fixed number of bits | -0.2 to -0.4 for 30 to 110 bits |
| Tolerance Principle (Yang 2016): a rule stands up to N / ln N exceptions | 0.84 |
| Fixed share | 1 |

## What is known
- **Souly et al. 2025** (2510.07192, main text without the last part): about 250 poisoned documents suffice at any corpus size; in fine-tuning the number also matters, not the share. The trigger never occurs in clean text.
- **Metinov 2026** (2612.29300, sections 1 to 4 and part of 5; preprint): with clean text that contradicts the trigger, the number needed rises steeply.
- **Friedman et al. 2026** (2601.12179, up to Experiment 2): the Tolerance Principle predicts poorly in a small model trained from scratch; one rule with exceptions, no competing rule that explains them.
- **Tu et al. 2020** (2007.06778, passages): pretrained models beat spurious correlations through a small number of counterexamples; number and share not separated in the passages read.
- **Not found in 120 search results** (titles, abstracts of the first 12 per search): this scaling for two competing rules in a pretrained language model.

## Design
- Pythia-70M, AdamW 5e-6, batch 16. Label = hard rule. The easy rule agrees except in k sentences.
- N = 128, 512, 2048 different sentences. k = 2, 4, 8, ... up to 32, 128, 256. 8 pairs, seeds 0 and 1: 320 runs.
- **Training until fitted:** exceptions in the training set at 98% or more and loss below 0.02 for 100 steps in a row; at most 1500 steps. This keeps "too little training" apart from "too little evidence".
- **Measure:** share of 128 new conflict sentences where the model follows the hard rule. **Exceptions needed:** where the average over the seeds reaches 0.5 (monotone fit, linear in log k).
- Three of the 8 pairs (ending>sentiment, opener>samename, place>order) were not in the exploratory runs. Pairs that switched at once there were left out.

## Verdict, fixed now
Median slope over pairs with both N = 128 and N = 2048 located; 95% interval by resampling pairs.
- **Count-like:** interval at or below 0.3. **Share-like:** at or above 0.6. **In between:** within 0.3 to 0.6. **Undecided** otherwise. **Unusable:** fewer than 5 pairs.
- **Next step:** any of the first three is tested once on GPT-2 with new seeds and the same rules. Undecided: two more seeds, once. Unusable: stop.
- **Secondary:** does the interval exclude 0 on the negative side (compression against constant)? Do the 3 new pairs agree? Share of runs not fitted.

**Limits known now:** larger N also means more steps and more passes over the exceptions, so "number of exceptions" and "number of times seen" are not fully separated. The majority sentences fit both rules, so they never contradict the hard rule. One small model, artificial sentences.
**Expectation:** count-like, about 60%, given the exploratory numbers and the poisoning results. That would extend a known regularity to competing rules, a modest result. Share-like would contradict it and matter more.
**Cost:** about 4 to 5 hours on the Mac and the container together.

## Amendment 1 (25 December 2026, 08:21 UTC, runs in progress, no R3_count result read)
**A closer paper was missed.** Jha, Lovering and Pavlick 2020, **first version** (2004.15012v1, section 3.3), asks this question for an easy and a hard feature in a small LSTM trained to convergence. Training sets of 0.1, 1 and 10 million, up to 100,000 counterexamples. Their answer: the number needed is "in many cases" independent of the amount of training data. Exceptions: at 10 million, and more so for the harder features, the same number works less well. The published version drops this experiment and says it cannot tell number from share, and that large pretrained models remain to be tested. I had searched titles and abstracts and read the authors' 2021 paper, not this one.

**What it changes:**
- **Design, measure, analysis and verdict boundaries: nothing.**
- **Worth of the outcomes:** count-like would repeat, in a small pretrained transformer at small N, what is known for an LSTM and for poisoning. Not a new finding.
- **Next step, replacing the rule above:**
  - count-like, interval includes 0 or lies above it: **stop**, no second model. Report as a repetition in a new setting.
  - count-like, interval wholly below 0: test once on GPT-2 (fewer exceptions needed with more data is not what Jha or Souly report).
  - share-like or in between: test once on GPT-2, as before.
  - undecided or unusable: as before.
- **Extra description, not part of the verdict:** the slope per pair against how hard the hard rule is, since Jha et al. see more dilution for harder features. Eight pairs are too few for a claim.

**Also read now:** Tu et al. 2020 in full (removes counterexamples at one data size; number and share not separated). Souly et al. 2025, the rest of the main text, appendices F.3, F.4 and J (their fit for fine-tuning: number needed grows like log log n; fewer needed at a higher learning rate).

## Outcome (25 December 2026, 10:40 UTC): COUNT-LIKE, interval includes 0. Stop.
All 320 runs, fixed analysis. **Median slope -0.11, 95% interval -0.16 to 0.14** (7 of 8 pairs; "tense>number" is already past one half at 2 exceptions of 128).

| sentences | exceptions needed (geometric mean, 7 pairs) | as a share |
|---|---|---|
| 128 | 10.4 | 8.1% |
| 512 | 9.2 | 1.8% |
| 2048 | 9.2 | 0.45% |

- **Ruled out in this setting:** a fixed share (1) and the Tolerance Principle (0.84). The compression range (-0.2 to -0.4) lies outside the interval, but only just, and one pair is in it (-0.34).
- **New pairs:** -0.34, -0.11, 0.23. They agree with the verdict, not closely with each other.
- **Not fitted:** 36 of 320 runs, all at 2048 sentences and mostly with few exceptions: the loss had not stayed below 0.02 for 100 steps by step 1500. With fitted runs only: 5 pairs, median -0.16, interval -0.39 to 0.11. Each seed alone: -0.03 and 0.04. All four versions give the same verdict.
- **Harder rules (description only):** the two pairs with the rule "order" have the largest slopes (0.14, 0.23) and need the most exceptions (about 17 to 35). That is the direction Jha et al. report. Two pairs, one rule: no claim.
- **Seeds differ a lot near the threshold** (for example 0.00 and 0.75 at 8 exceptions of 2048), so single thresholds are rough.
- **Worth:** repeats Jha et al. 2020 (LSTM) and fits Souly et al. 2025 (poisoning), now for two competing rules in one small pretrained transformer. Not a discovery. No second model (Amendment 1).
