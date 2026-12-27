# T1: is a wrong answer in the data, or in the luck of one training run?

*27 December 2026. Exploratory. Guesses written before any score was read.*

**Question.** A model states a false fact. Would the same model, retrained on the same data from another random start, state the same falsehood?

**Why it matters.** "Ask a second model" is a common check against made-up facts. It removes only mistakes that differ between runs. If mistakes sit in the data, retraining, averaging runs or asking a twin cannot find them, and a second opinion must come from other data. It is also the project's first question (what decides which answer is learned) for facts.

**Material.** PolyPythias: ten runs of Pythia at 160M and 410M parameters, same data, different start and order. Our 10,703 facts (18 relations). Other small models, trained on the same or on other data.

**Measure.** Answer = the most likely first token among the answers that occur for that relation. For two runs: how often both are right; given that both are wrong, how often they give the *same* wrong answer. Baseline: the same with subjects shuffled within a relation (agreement by habit, such as always "London").

**Then:** is a wrong answer caught better by a twin (same data, other start) or by an equally good model from other data? Against the model's own confidence.

**Guesses.** Same wrong answer, given both wrong: 45% at 410M, shuffled 12%. Different data: 25%. Twins catch fewer errors than outsiders of equal accuracy: 75%.

**Already known.** Models agree when wrong, more so when large (2506.07962), but how much depends on the baseline (2602.24086). Which *jailbreaks* work depends on the run nearly as much as on the data (0.811 against 0.779; 2610.34074). PolyPythias (2503.09543) looks at average scores. Mixed teams of models beat one model's self-consistency (2510.19507), without separating data from start.

**Stop if** the wrong answers are mostly the relation's habit answer (little above shuffled), or if twins and outsiders do not differ.

## Exploratory log, 27 December
- **Dropped:** first scoring in bfloat16 to the end (many ties), and first pieces of longer answers (" K" for Kiev, Kabul). Both inflated agreement. Now full precision in the last step, and one-token answers only (10,018 facts).
- **Answer key:** language, field, twin city, workplace and owner relations often have several true answers. Dropped for everything below (P37, P1412, P364, P407, P101, P190, P937, P127).
- **Seen at 90M (6 data sets, 3 seeds):** given both wrong, same wrong answer 0.50 for twins, 0.45 for other data, 0.22 shuffled. Confident errors repeat in 79% (twins) and 75% (other data). A second opinion adds about 0.02 AUC to the model's own confidence, whatever its data.
- **What repeats looks like guessing from the name** ("Miami Horror" was formed in Miami; key: Melbourne). Known for BERT (Poerner et al. 2020) and as "heuristic" recall (Saynova et al.).
- **New idea (T1b), before any score:** a tiny model has few facts and can mostly guess. At equal confidence of the large model, agreement of a tiny model should then speak *against* the answer. Guess: 50%.
- **T1b refuted:** at equal confidence, a tiny model's agreement speaks weakly *for* the answer (+1 to +10 points), never against. Only a model at least as large as the first helps.
- **Size:** repeated confident errors rise from 66% (90M) to 77 to 79% (300M) and 83 to 94% (1B). Taken to a confirmatory test, `docs/37_protocol_T2.md`.
