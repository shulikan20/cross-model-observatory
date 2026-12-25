# Protocol C3: does what goes beyond words move between unrelated language models?

*25 December 2026, 13:36 UTC. CONFIRMATORY. Written before any of these data or models were run. One run, then strand C closes.*

**Question:** of a probe's ability that word-level methods cannot explain, how much survives a change of model?
**Why it matters:** papers read successful transfer as shared organisation, and C2 showed that words can be much of it. If the rest moves as well, their conclusion is sounder than their evidence, and there is a simple measure that shows it. If not, C2b was a feature of three safety data sets.
**Decision:** whether `PAPER_baselines.md` states this in its summary.
**Can it fail?** Yes. New model families, older and differently trained; and grammar, where a small averaged signal has to line up between models.

## Fixed before the run
- **Models, none used before in this strand's C2:** Pythia-1.4B, BLOOM-1.7B, Phi-1.5, Granite-3.1-2B (base). Four developers, 12 directed pairs. (Pythia-70M and 160M appeared in earlier tests of this strand; the 1.4B model did not.)
- **Data, none used before:** Aegis 2.0 user prompts, human safety label, 700 per class; SST-2 validation sentences, sentiment, all that balance; CoLA training sentences, grammatical or not, 700 per class.
- **Everything else as in C2 and C2b,** same code: angles to 300 anchors, averaged states, donors, variants, 5 splits, word-level score, 5% matching, 1,000 resamples.

## Rules
- **Readable data set:** transferred embedding probe at most 0.55 matched AUC, and own deep probe with a lower end above 0.55.
- **Confirmed:** at least two readable data sets, and in **every** readable one a kept share of at least 0.8 with its lower end above 0.6.
- **Not confirmed:** any readable data set misses that. Reported per data set, no general claim.
- **Unreadable:** fewer than two readable data sets. No rescue, no replacement data.
- Also reported, without weight in the verdict: the range over the 12 pairs, matching at 2.5%, and the C2 shares (embedding and word counts against deep transfer).

**Expectation:** Aegis 80%, SST-2 80%, CoLA 55% to reach 0.8 if readable (CoLA readable: 75%). Confirmed overall: about 50%.
**Limits:** four small models; averaged states; "beyond words" is relative to two word-level methods. Shared *information* in matching geometry is not shared *processing*.
**Cost:** about an hour and a half on the Mac, 14 GB of downloads, deleted afterwards.

**Outcome (25 December 2026):** not completed. The process ended before any states or scores existed; cause unknown. Not restarted (D-024). No claim may rest on C3.
