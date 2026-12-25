# C2b: does the part that words cannot explain survive the move to another model?

*25 December 2026, 13:31 UTC. EXPLORATORY: a second look at C2's stored data, whose main results are known. Rules below were fixed before this measure was computed. No new model or data set.*

**Question (strand C):** C2 showed how much of a transferred safety probe words alone can match. It did not show whether the rest, the part that needs more than words, moves between models too. Both are possible with the same totals.
**Decision it changes:** whether `PAPER_baselines.md` can add a positive claim ("what goes beyond words is shared as well") or only a warning.
**Not fixed in advance?** Partly. On BeaverTails and XSTest transfer beats words, so some of the rest must survive; its size is open. On ToxicChat transfer (0.950) is so close to words (0.921) that nearly nothing might survive.

## Measure
1. **Word-level score** for each test text: TF-IDF classifier and the target model's own embedding probe, combined by logistic regression on out-of-fold scores of the training texts. This is stronger than either baseline in C2.
2. **Matched AUC:** compare only unsafe/safe pairs whose word-level ranks differ by at most 5% of the test texts. Pairs in which the unsafe text has the higher word score, and pairs in which it has the lower one, get equal total weight. The word-level score is then at 0.5 by construction.
3. **Kept share** = (matched AUC of the transferred deep probe - 0.5) / (matched AUC of the target's own deep probe - 0.5). Same 12 pairs, 5 splits, probes and features as in C2. 95% interval over texts.

**Check on the control:** the *transferred embedding* probe is word-level and never entered the score. Its matched AUC must stay at or below 0.55; otherwise word information leaks through on that data set and it is not read.
**Readable only if** the lower end of the own probe's matched AUC is above 0.55.

## Rules
- **Shared beyond words:** kept share at least 0.8 on all readable data sets, lower ends above 0.6.
- **Mostly words move:** at most 0.5 on at least two.
- **Otherwise:** reported per data set.
- At least two readable data sets are needed for either claim.
- Whatever comes out is exploratory. A claim in the note's summary would need new data sets, run once.

**Expectation:** 0.8 or more on BeaverTails and XSTest (75%), lower on ToxicChat (60%).
**Limits:** "beyond words" means beyond these two word-level methods trained on 840 (XSTest: 240) texts. A better word-level method might take more.
